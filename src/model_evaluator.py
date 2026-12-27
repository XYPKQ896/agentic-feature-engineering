"""Step 3.2: Leakage-Free Repeated Stratified K-Fold Evaluator.

Provides:
  - Exact rank-based ROC-AUC (zero dependencies, matches scikit-learn)
  - Repeated Stratified K-Fold splitter (e.g., 5 folds x 3 repeats = 15 folds)
  - A fast pure-Python pluggable baseline model (train-only imputation/scaling;
    easily swappable with LightGBM once external packages are installed)
  - Fold-isolated candidate feature evaluation wired directly to code_sandbox
"""

import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import statistics
from typing import Any

from code_sandbox import execute_feature_code, run_sandbox_pipeline


def load_numeric_csv(csv_path: Path, target_col: str) -> tuple[list[dict[str, float | None]], list[str]]:
    """Load CSV into list of row dicts ('' -> None) and return (rows, feature_cols)."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {csv_path}")
        feature_cols = [c for c in reader.fieldnames if c != target_col]
        rows: list[dict[str, float | None]] = []
        for raw in reader:
            row: dict[str, float | None] = {}
            for col in reader.fieldnames:
                val = raw[col].strip()
                row[col] = None if val == "" else float(val)
            rows.append(row)
    return rows, feature_cols


def roc_auc_score(y_true: list[int], y_score: list[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank statistic with average-rank ties."""
    n = len(y_true)
    if n != len(y_score) or n == 0:
        raise ValueError("y_true and y_score must be non-empty and equal length")

    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires both positive and negative labels")

    indexed = sorted(enumerate(y_score), key=lambda pair: pair[1])
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if y_true[indexed[k][0]] == 1:
                rank_sum_pos += avg_rank
        i = j + 1

    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u_stat / (n_pos * n_neg)


def repeated_stratified_kfold_indices(
    y: list[int],
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """Generate n_splits * n_repeats stratified (train_idx, val_idx) pairs."""
    pos_indices = [i for i, label in enumerate(y) if label == 1]
    neg_indices = [i for i, label in enumerate(y) if label == 0]

    folds_out: list[tuple[list[int], list[int]]] = []
    for rep in range(n_repeats):
        rng = random.Random(seed + rep)
        pos_shuf = list(pos_indices)
        neg_shuf = list(neg_indices)
        rng.shuffle(pos_shuf)
        rng.shuffle(neg_shuf)

        buckets: list[list[int]] = [[] for _ in range(n_splits)]
        for i, idx in enumerate(pos_shuf):
            buckets[i % n_splits].append(idx)
        for i, idx in enumerate(neg_shuf):
            buckets[i % n_splits].append(idx)

        for fold_id in range(n_splits):
            val_idx = sorted(buckets[fold_id])
            val_set = set(val_idx)
            train_idx = [i for i in range(len(y)) if i not in val_set]
            folds_out.append((train_idx, val_idx))

    return folds_out


class LogisticBaselineModel:
    """Fast pure-Python L2-regularized Logistic Regression (pluggable model interface).

    All preprocessing statistics (imputation medians, means, stds) are fitted
    STRICTLY on train_rows. Swap this class with a LightGBM wrapper once
    external ML libraries are installed.
    """

    def __init__(self, lr: float = 0.25, l2: float = 0.01, epochs: int = 80) -> None:
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.feature_cols: list[str] = []
        self.medians: list[float] = []
        self.means: list[float] = []
        self.stds: list[float] = []
        self.weights: list[float] = []
        self.bias: float = 0.0

    def _extract_matrix(self, rows: list[dict[str, float | None]], fit_stats: bool) -> list[list[float]]:
        n_rows = len(rows)
        n_cols = len(self.feature_cols)

        if fit_stats:
            self.medians = []
            self.means = []
            self.stds = []
            cols_data: list[list[float]] = []

            for col in self.feature_cols:
                valid = [r[col] for r in rows if r.get(col) is not None and not math.isnan(r[col])]
                med = statistics.median(valid) if valid else 0.0
                filled = [med if (r.get(col) is None or math.isnan(r[col])) else float(r[col]) for r in rows]
                mean = sum(filled) / n_rows if n_rows else 0.0
                var = sum((x - mean) ** 2 for x in filled) / n_rows if n_rows else 1.0
                std = math.sqrt(var) if var > 1e-12 else 1.0

                self.medians.append(med)
                self.means.append(mean)
                self.stds.append(std)
                cols_data.append([(x - mean) / std for x in filled])

            return [[cols_data[c][r] for c in range(n_cols)] for r in range(n_rows)]

        matrix: list[list[float]] = []
        for r in rows:
            vec: list[float] = []
            for c, col in enumerate(self.feature_cols):
                v = r.get(col)
                val = self.medians[c] if (v is None or math.isnan(v)) else float(v)
                vec.append((val - self.means[c]) / self.stds[c])
            matrix.append(vec)
        return matrix

    def fit(self, train_rows: list[dict[str, float | None]], feature_cols: list[str], target_col: str) -> None:
        self.feature_cols = list(feature_cols)
        X = self._extract_matrix(train_rows, fit_stats=True)
        y = [int(r[target_col]) for r in train_rows]

        n = len(X)
        d = len(self.feature_cols)
        self.weights = [0.0] * d
        pos_rate = max(1e-6, min(1.0 - 1e-6, sum(y) / n))
        self.bias = math.log(pos_rate / (1.0 - pos_rate))

        # Balance class gradient mildly so rare defaults learn cleanly
        pos_weight = min(10.0, (n - sum(y)) / max(1, sum(y)))

        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for xi, yi in zip(X, y):
                z = self.bias + sum(w * v for w, v in zip(self.weights, xi))
                z = max(-20.0, min(20.0, z))
                pred = 1.0 / (1.0 + math.exp(-z))
                weight = pos_weight if yi == 1 else 1.0
                err = (pred - yi) * weight
                grad_b += err
                for j in range(d):
                    grad_w[j] += err * xi[j]

            inv_n = 1.0 / n
            self.bias -= self.lr * grad_b * inv_n
            for j in range(d):
                self.weights[j] -= self.lr * (grad_w[j] * inv_n + self.l2 * self.weights[j])

    def predict_proba(self, rows: list[dict[str, float | None]]) -> list[float]:
        X = self._extract_matrix(rows, fit_stats=False)
        preds: list[float] = []
        for xi in X:
            z = self.bias + sum(w * v for w, v in zip(self.weights, xi))
            z = max(-20.0, min(20.0, z))
            preds.append(1.0 / (1.0 + math.exp(-z)))
        return preds


@dataclass
class CVResult:
    ok: bool
    fold_scores: list[float] = field(default_factory=list)
    mean_score: float = 0.0
    std_score: float = 0.0
    candidate_perm_importance: float | None = None
    error: str | None = None
    error_stage: str | None = None


def evaluate_cv(
    rows: list[dict[str, float | None]],
    feature_cols: list[str],
    target_col: str,
    *,
    existing_feature_codes: list[tuple[str, str]] | None = None,
    extra_feature_name: str | None = None,
    extra_feature_code: str | None = None,
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
    model_factory: Any = LogisticBaselineModel,
) -> CVResult:
    """Evaluate feature set across Repeated Stratified K-Fold.

    Previously accepted features (existing_feature_codes) and the candidate
    extra_feature_code are executed strictly INSIDE each fold to guarantee
    zero cross-fold leakage.
    """
    y = [int(r[target_col]) for r in rows]
    folds = repeated_stratified_kfold_indices(y, n_splits=n_splits, n_repeats=n_repeats, seed=seed)

    active_cols = list(feature_cols) + [name for name, _ in (existing_feature_codes or [])]
    if extra_feature_code is not None:
        feat_name = extra_feature_name or "__candidate_feature__"
        active_cols.append(feat_name)
    else:
        feat_name = None

    fold_scores: list[float] = []
    perm_drops: list[float] = []
    perm_rng = random.Random(seed)

    for train_idx, val_idx in folds:
        train_fold = [dict(rows[i]) for i in train_idx]
        val_fold = [dict(rows[i]) for i in val_idx]

        # 1. Apply previously accepted features inside this fold (train-only fit)
        for fname, fcode in existing_feature_codes or []:
            acc = execute_feature_code(fcode, train_fold, val_fold, target_col=target_col)
            if not acc.ok:
                return CVResult(ok=False, error=f"Accepted feature '{fname}' failed: {acc.error}", error_stage=acc.stage)
            for r, val in zip(train_fold, acc.train_values):
                r[fname] = val
            for r, val in zip(val_fold, acc.val_values):
                r[fname] = val

        # 2. Validate & apply new candidate feature inside this fold
        if extra_feature_code is not None and feat_name is not None:
            sb = run_sandbox_pipeline(
                code=extra_feature_code,
                train_rows=train_fold,
                val_rows=val_fold,
                target_col=target_col,
            )
            if not sb.ok:
                return CVResult(ok=False, error=sb.error, error_stage=sb.stage)
            for r, val in zip(train_fold, sb.train_values):
                r[feat_name] = val
            for r, val in zip(val_fold, sb.val_values):
                r[feat_name] = val

        model = model_factory()
        model.fit(train_fold, active_cols, target_col)
        preds = model.predict_proba(val_fold)
        y_val = [int(r[target_col]) for r in val_fold]
        fold_auc = roc_auc_score(y_val, preds)
        fold_scores.append(round(fold_auc, 6))

        # 3. Compute validation-fold permutation importance for the candidate feature
        if feat_name is not None:
            col_vals = [r[feat_name] for r in val_fold]
            shuffled = list(col_vals)
            perm_rng.shuffle(shuffled)
            perm_val = [dict(r, **{feat_name: v}) for r, v in zip(val_fold, shuffled)]
            perm_auc = roc_auc_score(y_val, model.predict_proba(perm_val))
            perm_drops.append(fold_auc - perm_auc)

    mean_s = sum(fold_scores) / len(fold_scores)
    std_s = statistics.stdev(fold_scores) if len(fold_scores) > 1 else 0.0
    cand_perm = round(sum(perm_drops) / len(perm_drops), 6) if perm_drops else None
    return CVResult(
        ok=True,
        fold_scores=fold_scores,
        mean_score=round(mean_s, 6),
        std_score=round(std_s, 6),
        candidate_perm_importance=cand_perm,
    )


if __name__ == "__main__":
    from stat_gate import evaluate_stat_gate

    root = Path(__file__).resolve().parents[1]
    dev_csv = root / "data" / "splits" / "give_me_some_credit" / "dev.csv"
    rows, feat_cols = load_numeric_csv(dev_csv, target_col="SeriousDlqin2yrs")

    # 1. Raw Baseline (15 folds)
    base_res = evaluate_cv(rows, feat_cols, target_col="SeriousDlqin2yrs")
    print(f"[Raw Baseline] 15-fold ROC-AUC = {base_res.mean_score:.4f} ± {base_res.std_score:.4f}")

    # 2. Try 1 domain feature: clean 96/98 sentinel codes + weighted delinquency severity score
    candidate_code = """
def fit_transform(train_rows, val_rows):
    def _clean(v):
        if v is None or v >= 90:
            return 0.0
        return float(v)

    def _calc(rs):
        out = []
        for r in rs:
            d30 = _clean(r["NumberOfTime30-59DaysPastDueNotWorse"])
            d60 = _clean(r["NumberOfTime60-89DaysPastDueNotWorse"])
            d90 = _clean(r["NumberOfTimes90DaysLate"])
            out.append(1.0 * d30 + 2.0 * d60 + 3.0 * d90)
        return out

    return _calc(train_rows), _calc(val_rows)
"""
    cand_res = evaluate_cv(
        rows,
        feat_cols,
        target_col="SeriousDlqin2yrs",
        extra_feature_name="clean_delinquency_severity",
        extra_feature_code=candidate_code,
    )
    print(f"[+clean_delinquency_severity] 15-fold ROC-AUC = {cand_res.mean_score:.4f} ± {cand_res.std_score:.4f}")

    gate = evaluate_stat_gate(base_res.fold_scores, cand_res.fold_scores)
    print(
        f"[Stat Gate] accepted={gate.accepted} | mean_gain={gate.mean_gain:+.4f} "
        f"| wins={gate.win_count}/{gate.total_folds} | Wilcoxon p={gate.p_value:.6f}"
    )
