"""Step 4.2: Holdout Blind-Box Evaluation & 3-Arm Ablation Study.

Compares three configurations under identical splits, model, and candidate stream:
  1. Raw Baseline          (original 10 features)
  2. Naive Greedy Agent    (accepts ANY mean CV gain > 0, no statistical gate)
  3. Full Agent (StatGate) (AST sandbox + collinearity + Wilcoxon p<0.05 + win-rate + perm_imp)

Holdout Test Set (holdout_test.csv) is NEVER touched during search and is opened
strictly ONCE at the end with train-only feature fitting on dev.csv.
"""

import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from code_sandbox import execute_feature_code  # noqa: E402
from feature_agent import FeatureMiningAgent, FeatureProposal  # noqa: E402
from model_evaluator import (  # noqa: E402
    LogisticBaselineModel,
    evaluate_cv,
    load_numeric_csv,
    roc_auc_score,
)


TARGET_COL = "SeriousDlqin2yrs"


def evaluate_on_holdout(
    dev_rows: list[dict[str, float | None]],
    holdout_rows: list[dict[str, float | None]],
    feature_cols: list[str],
    target_col: str,
    accepted_features: list[FeatureProposal],
    model_factory: Any = LogisticBaselineModel,
) -> float:
    """Fit accepted features & model strictly on dev_rows, then score holdout_rows once."""
    train_copy = [dict(r) for r in dev_rows]
    test_copy = [dict(r) for r in holdout_rows]
    active_cols = list(feature_cols)

    for feat in accepted_features:
        res = execute_feature_code(feat.python_code, train_copy, test_copy, target_col=target_col)
        if not res.ok:
            raise RuntimeError(f"Feature '{feat.feature_name}' failed on holdout: {res.error}")
        for r, val in zip(train_copy, res.train_values):
            r[feat.feature_name] = val
        for r, val in zip(test_copy, res.val_values):
            r[feat.feature_name] = val
        active_cols.append(feat.feature_name)

    model = model_factory()
    model.fit(train_copy, active_cols, target_col)
    preds = model.predict_proba(test_copy)
    y_test = [int(r[target_col]) for r in test_copy]
    return round(roc_auc_score(y_test, preds), 6)


class AblationCandidateProposer:
    """8-round candidate stream mixing strong domain signals, weak signals, and noise."""

    def propose(self, diagnostics_text: str, memory_text: str, round_id: int) -> FeatureProposal | None:
        candidates = [
            # 1. Strong domain signal: cleaned weighted delinquency
            FeatureProposal(
                feature_name="clean_delinquency_severity",
                hypothesis="清洗 96/98 异常编码并按 1/2/3 加权合成逾期严重度",
                transform_type="row_wise",
                python_code="""
def fit_transform(train_rows, val_rows):
    def _c(v): return 0.0 if (v is None or v >= 90) else float(v)
    def _calc(rs):
        return [
            _c(r["NumberOfTime30-59DaysPastDueNotWorse"])
            + 2.0 * _c(r["NumberOfTime60-89DaysPastDueNotWorse"])
            + 3.0 * _c(r["NumberOfTimes90DaysLate"])
            for r in rs
        ]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # 2. Marginal/noisy candidate: clipped log utilization
            FeatureProposal(
                feature_name="clipped_log_utilization",
                hypothesis="截断 1.5 后做对数压缩缓解额度使用率极值",
                transform_type="row_wise",
                python_code="""
import math
def fit_transform(train_rows, val_rows):
    def _calc(rs):
        return [math.log1p(min(r["RevolvingUtilizationOfUnsecuredLines"] or 0.0, 1.5)) for r in rs]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # 3. Spurious cyclic noise on age
            FeatureProposal(
                feature_name="age_mod_7_noise",
                hypothesis="尝试年龄模 7 周期特征（典型过拟合噪声）",
                transform_type="row_wise",
                python_code="""
def fit_transform(train_rows, val_rows):
    def _calc(rs): return [float(int(r["age"] or 0) % 7) for r in rs]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # 4. Real stateful financial signal: log per-capita income
            FeatureProposal(
                feature_name="log_per_capita_income",
                hypothesis="训练集收入中位数填补缺失后算家庭人均收入对数",
                transform_type="stateful",
                python_code="""
import math, statistics
def fit_transform(train_rows, val_rows):
    valid = [r["MonthlyIncome"] for r in train_rows if r["MonthlyIncome"] is not None]
    med = statistics.median(valid) if valid else 5000.0
    def _calc(rs):
        out = []
        for r in rs:
            inc = med if r["MonthlyIncome"] is None else r["MonthlyIncome"]
            deps = 0.0 if r["NumberOfDependents"] is None else r["NumberOfDependents"]
            out.append(math.log1p(max(0.0, inc) / (deps + 1.0)))
        return out
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # 5. Missing income binary indicator
            FeatureProposal(
                feature_name="is_income_missing",
                hypothesis="月收入缺失指示标记",
                transform_type="row_wise",
                python_code="""
def fit_transform(train_rows, val_rows):
    def _calc(rs): return [1.0 if r["MonthlyIncome"] is None else 0.0 for r in rs]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # 6. Weak linear difference: unsecured lines
            FeatureProposal(
                feature_name="unsecured_credit_lines",
                hypothesis="总信用账户减去房产抵押贷款数",
                transform_type="row_wise",
                python_code="""
def fit_transform(train_rows, val_rows):
    def _calc(rs):
        return [
            max(0.0, (r["NumberOfOpenCreditLinesAndLoans"] or 0.0) - (r["NumberRealEstateLoansOrLines"] or 0.0))
            for r in rs
        ]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # 7. Spurious trigonometric noise
            FeatureProposal(
                feature_name="sin_debt_ratio_noise",
                hypothesis="负债率正弦变换（无金融语义的噪声特征）",
                transform_type="row_wise",
                python_code="""
import math
def fit_transform(train_rows, val_rows):
    def _calc(rs): return [math.sin(r["DebtRatio"] or 0.0) for r in rs]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # 8. Binary over-limit flag (> 1.0 utilization)
            FeatureProposal(
                feature_name="is_over_credit_limit",
                hypothesis="信用额度是否超限透支（>1.0）二值标记",
                transform_type="row_wise",
                python_code="""
def fit_transform(train_rows, val_rows):
    def _calc(rs):
        return [1.0 if (r["RevolvingUtilizationOfUnsecuredLines"] or 0.0) > 1.0 else 0.0 for r in rs]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
        ]
        idx = round_id - 1
        return candidates[idx] if 0 <= idx < len(candidates) else None

    def repair(self, proposal: FeatureProposal, error_stage: str, error_msg: str) -> FeatureProposal:
        return proposal


def run_ablation() -> list[dict[str, Any]]:
    split_dir = ROOT / "data" / "splits" / "give_me_some_credit"
    dev_rows, feat_cols = load_numeric_csv(split_dir / "dev.csv", target_col=TARGET_COL)
    holdout_rows, _ = load_numeric_csv(split_dir / "holdout_test.csv", target_col=TARGET_COL)

    model_factory = lambda: LogisticBaselineModel(epochs=45)  # noqa: E731

    # Arm 1: Raw Baseline
    base_cv = evaluate_cv(dev_rows, feat_cols, TARGET_COL, model_factory=model_factory)
    base_holdout = evaluate_on_holdout(dev_rows, holdout_rows, feat_cols, TARGET_COL, [], model_factory)

    # Arm 2: Naive Greedy Agent (stat gate disabled: accepts any mean_gain > 0)
    greedy_agent = FeatureMiningAgent(
        rows=dev_rows,
        feature_cols=feat_cols,
        target_col=TARGET_COL,
        proposer=AblationCandidateProposer(),
        greedy_mode=True,
        model_factory=model_factory,
        verbose=False,
    )
    greedy_state = greedy_agent.run(max_rounds=8, patience=8)
    greedy_holdout = evaluate_on_holdout(
        dev_rows, holdout_rows, feat_cols, TARGET_COL, greedy_state.accepted_features, model_factory
    )

    # Arm 3: Full Agent (Wilcoxon p<0.05 + win_rate>=70% + min_gain>=0.0005 + perm_imp>0)
    full_agent = FeatureMiningAgent(
        rows=dev_rows,
        feature_cols=feat_cols,
        target_col=TARGET_COL,
        proposer=AblationCandidateProposer(),
        greedy_mode=False,
        model_factory=model_factory,
        verbose=False,
    )
    full_state = full_agent.run(max_rounds=8, patience=8)
    full_holdout = evaluate_on_holdout(
        dev_rows, holdout_rows, feat_cols, TARGET_COL, full_state.accepted_features, model_factory
    )

    results = [
        {
            "arm": "Raw Baseline",
            "added_features": 0,
            "dev_cv_auc": round(base_cv.mean_score, 4),
            "holdout_test_auc": round(base_holdout, 4),
            "cv_test_gap": round(base_cv.mean_score - base_holdout, 4),
            "accepted_names": [],
        },
        {
            "arm": "Naive Greedy Agent (No Stat Gate)",
            "added_features": len(greedy_state.accepted_features),
            "dev_cv_auc": round(greedy_state.current_mean_auc, 4),
            "holdout_test_auc": round(greedy_holdout, 4),
            "cv_test_gap": round(greedy_state.current_mean_auc - greedy_holdout, 4),
            "accepted_names": [f.feature_name for f in greedy_state.accepted_features],
        },
        {
            "arm": "Full Agent (AST + Wilcoxon Stat Gate)",
            "added_features": len(full_state.accepted_features),
            "dev_cv_auc": round(full_state.current_mean_auc, 4),
            "holdout_test_auc": round(full_holdout, 4),
            "cv_test_gap": round(full_state.current_mean_auc - full_holdout, 4),
            "accepted_names": [f.feature_name for f in full_state.accepted_features],
        },
    ]

    out_path = ROOT / "experiments" / "ablation_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    rows_out = run_ablation()
    header = f"{'Method':<38} {'+Feat':>5} {'Dev 15-CV':>10} {'Holdout Test':>13} {'CV-Test Gap':>12}"
    print(header)
    print("-" * len(header))
    for r in rows_out:
        print(
            f"{r['arm']:<38} {r['added_features']:>5} {r['dev_cv_auc']:>10.4f} "
            f"{r['holdout_test_auc']:>13.4f} {r['cv_test_gap']:>+12.4f}"
        )
    print("\nAccepted features per arm:")
    for r in rows_out:
        print(f"  - {r['arm']}: {r['accepted_names']}")
