"""Step 3.3: Error-Driven Diagnostics (OOF Permutation Importance + Hard Samples Profile).

Instead of only telling the LLM "current AUC = 0.74", this module gives the Agent
structured diagnostic evidence computed strictly on Out-of-Fold (OOF) predictions:
  1. Permutation Feature Importance (works on any model; SHAP can plug in alongside)
  2. Hard False Negatives (real defaults that the model missed with low risk score)
  3. Hard False Positives (good customers the model wrongly flagged as high risk)
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import statistics
from typing import Any

from model_evaluator import (
    LogisticBaselineModel,
    load_numeric_csv,
    repeated_stratified_kfold_indices,
    roc_auc_score,
)


@dataclass
class FeatureImportanceItem:
    feature: str
    perm_importance: float


@dataclass
class HardGroupDivergence:
    feature: str
    group_median: float | None
    overall_median: float | None
    group_missing_rate: float
    overall_missing_rate: float
    z_shift: float


@dataclass
class DiagnosticReport:
    oof_auc: float
    n_samples: int
    n_positives: int
    top_importances: list[FeatureImportanceItem] = field(default_factory=list)
    weak_features: list[FeatureImportanceItem] = field(default_factory=list)
    hard_fn_count: int = 0
    hard_fn_avg_prob: float = 0.0
    hard_fn_divergences: list[HardGroupDivergence] = field(default_factory=list)
    hard_fp_count: int = 0
    hard_fp_avg_prob: float = 0.0
    hard_fp_divergences: list[HardGroupDivergence] = field(default_factory=list)


def _col_stats(rows: list[dict[str, float | None]], col: str) -> tuple[float | None, float, float]:
    """Return (median, std, missing_rate) for one numeric column."""
    if not rows:
        return None, 1.0, 1.0
    valid = [
        float(r[col])
        for r in rows
        if r.get(col) is not None and not math.isnan(float(r[col]))
    ]
    missing_rate = 1.0 - (len(valid) / len(rows))
    if not valid:
        return None, 1.0, missing_rate
    med = statistics.median(valid)
    std = statistics.stdev(valid) if len(valid) > 1 else 1.0
    return med, (std if std > 1e-9 else 1.0), missing_rate


def _profile_hard_group(
    hard_rows: list[dict[str, float | None]],
    all_rows: list[dict[str, float | None]],
    feature_cols: list[str],
    top_n: int = 4,
) -> list[HardGroupDivergence]:
    """Rank features where the hard-sample group diverges most from the overall population."""
    items: list[HardGroupDivergence] = []
    for col in feature_cols:
        all_med, all_std, all_miss = _col_stats(all_rows, col)
        grp_med, _, grp_miss = _col_stats(hard_rows, col)

        if all_med is not None and grp_med is not None:
            med_shift = (grp_med - all_med) / all_std
        else:
            med_shift = 0.0
        # Also reward sharp missing-rate difference (e.g. MonthlyIncome missingness)
        miss_shift = (grp_miss - all_miss) * 3.0
        z_shift = med_shift if abs(med_shift) >= abs(miss_shift) else miss_shift

        items.append(
            HardGroupDivergence(
                feature=col,
                group_median=round(grp_med, 4) if grp_med is not None else None,
                overall_median=round(all_med, 4) if all_med is not None else None,
                group_missing_rate=round(grp_miss, 4),
                overall_missing_rate=round(all_miss, 4),
                z_shift=round(z_shift, 3),
            )
        )

    items.sort(key=lambda x: abs(x.z_shift), reverse=True)
    return items[:top_n]


def run_error_diagnostics(
    rows: list[dict[str, float | None]],
    feature_cols: list[str],
    target_col: str,
    *,
    existing_feature_codes: list[tuple[str, str]] | None = None,
    n_splits: int = 5,
    seed: int = 42,
    top_k_hard: int = 25,
    model_factory: Any = LogisticBaselineModel,
) -> DiagnosticReport:
    """Compute OOF predictions, Permutation Importance, and Hard FN/FP profiles on dev rows."""
    from code_sandbox import execute_feature_code

    y = [int(r[target_col]) for r in rows]
    folds = repeated_stratified_kfold_indices(y, n_splits=n_splits, n_repeats=1, seed=seed)

    active_cols = list(feature_cols) + [name for name, _ in (existing_feature_codes or [])]
    oof_probs = [0.0] * len(rows)
    perm_drops: dict[str, list[float]] = {c: [] for c in active_cols}
    rng = random.Random(seed)

    for train_idx, val_idx in folds:
        train_fold = [dict(rows[i]) for i in train_idx]
        val_fold = [dict(rows[i]) for i in val_idx]
        y_val = [y[i] for i in val_idx]

        for fname, fcode in existing_feature_codes or []:
            res = execute_feature_code(fcode, train_fold, val_fold, target_col=target_col)
            if not res.ok:
                raise RuntimeError(f"Accepted feature '{fname}' failed in diagnostics: {res.error}")
            for r, val in zip(train_fold, res.train_values):
                r[fname] = val
            for r, val in zip(val_fold, res.val_values):
                r[fname] = val

        model = model_factory()
        model.fit(train_fold, active_cols, target_col)
        val_preds = model.predict_proba(val_fold)
        base_auc = roc_auc_score(y_val, val_preds)

        for idx, prob in zip(val_idx, val_preds):
            oof_probs[idx] = prob

        # Permutation importance: shuffle one feature at a time on val_fold only
        for col in active_cols:
            col_vals = [r[col] for r in val_fold]
            shuffled = list(col_vals)
            rng.shuffle(shuffled)
            perm_val = [dict(r, **{col: v}) for r, v in zip(val_fold, shuffled)]
            perm_auc = roc_auc_score(y_val, model.predict_proba(perm_val))
            perm_drops[col].append(base_auc - perm_auc)

    oof_auc = roc_auc_score(y, oof_probs)

    imp_items = [
        FeatureImportanceItem(feature=col, perm_importance=round(sum(vals) / len(vals), 5))
        for col, vals in perm_drops.items()
    ]
    imp_items.sort(key=lambda x: x.perm_importance, reverse=True)
    weak_items = [item for item in imp_items if item.perm_importance <= 0.0]

    # Identify worst False Negatives (y=1 with lowest predicted risk)
    pos_pairs = sorted([(oof_probs[i], rows[i]) for i in range(len(rows)) if y[i] == 1], key=lambda p: p[0])
    n_fn = min(top_k_hard, max(5, len(pos_pairs) // 3)) if pos_pairs else 0
    hard_fn_pairs = pos_pairs[:n_fn]
    hard_fn_rows = [r for _, r in hard_fn_pairs]

    # Identify worst False Positives (y=0 with highest predicted risk)
    neg_pairs = sorted(
        [(oof_probs[i], rows[i]) for i in range(len(rows)) if y[i] == 0],
        key=lambda p: p[0],
        reverse=True,
    )
    n_fp = min(top_k_hard, len(neg_pairs))
    hard_fp_pairs = neg_pairs[:n_fp]
    hard_fp_rows = [r for _, r in hard_fp_pairs]

    return DiagnosticReport(
        oof_auc=round(oof_auc, 4),
        n_samples=len(rows),
        n_positives=sum(y),
        top_importances=imp_items[:5],
        weak_features=weak_items,
        hard_fn_count=len(hard_fn_rows),
        hard_fn_avg_prob=round(sum(p for p, _ in hard_fn_pairs) / len(hard_fn_pairs), 4) if hard_fn_pairs else 0.0,
        hard_fn_divergences=_profile_hard_group(hard_fn_rows, rows, feature_cols, top_n=3),
        hard_fp_count=len(hard_fp_rows),
        hard_fp_avg_prob=round(sum(p for p, _ in hard_fp_pairs) / len(hard_fp_pairs), 4) if hard_fp_pairs else 0.0,
        hard_fp_divergences=_profile_hard_group(hard_fp_rows, rows, feature_cols, top_n=3),
    )


def format_diagnostics_for_llm(report: DiagnosticReport) -> str:
    """Render DiagnosticReport into a compact prompt block for the Feature Agent."""
    lines = [
        f"=== Model Error Diagnostics (OOF ROC-AUC = {report.oof_auc:.4f}, n={report.n_samples}) ===",
        "Top Features (Permutation Importance):",
    ]
    for item in report.top_importances:
        lines.append(f"  - {item.feature}: {item.perm_importance:+.5f}")

    if report.weak_features:
        weak_str = ", ".join(f"{w.feature} ({w.perm_importance:+.5f})" for w in report.weak_features)
        lines.append(f"Weak/Noisy Features (<= 0): {weak_str}")

    lines.append(
        f"\nHard False Negatives (missed defaults, n={report.hard_fn_count}, avg_pred={report.hard_fn_avg_prob:.3f}):"
    )
    for d in report.hard_fn_divergences:
        lines.append(
            f"  - {d.feature}: hard_med={d.group_median} vs all_med={d.overall_median} "
            f"(miss {d.group_missing_rate:.0%} vs {d.overall_missing_rate:.0%}, shift={d.z_shift:+.2f})"
        )

    lines.append(
        f"\nHard False Positives (false alarms, n={report.hard_fp_count}, avg_pred={report.hard_fp_avg_prob:.3f}):"
    )
    for d in report.hard_fp_divergences:
        lines.append(
            f"  - {d.feature}: hard_med={d.group_median} vs all_med={d.overall_median} "
            f"(miss {d.group_missing_rate:.0%} vs {d.overall_missing_rate:.0%}, shift={d.z_shift:+.2f})"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    dev_csv = root / "data" / "splits" / "give_me_some_credit" / "dev.csv"
    rows, feat_cols = load_numeric_csv(dev_csv, target_col="SeriousDlqin2yrs")
    report = run_error_diagnostics(rows, feat_cols, target_col="SeriousDlqin2yrs")
    print(format_diagnostics_for_llm(report))
