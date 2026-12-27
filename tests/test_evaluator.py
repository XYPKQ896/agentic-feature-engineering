"""Unit tests for Step 3.2 Repeated Stratified K-Fold Evaluator & ROC-AUC."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_evaluator import (  # noqa: E402
    LogisticBaselineModel,
    evaluate_cv,
    repeated_stratified_kfold_indices,
    roc_auc_score,
)


class TestModelEvaluator(unittest.TestCase):
    def test_roc_auc_perfect_random_and_ties(self) -> None:
        self.assertAlmostEqual(roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(roc_auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        # Constant predictions -> AUC must be exactly 0.5
        self.assertAlmostEqual(roc_auc_score([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_repeated_stratified_kfold_counts_and_disjoint(self) -> None:
        y = [1] * 20 + [0] * 80
        folds = repeated_stratified_kfold_indices(y, n_splits=5, n_repeats=3, seed=42)
        self.assertEqual(len(folds), 15)
        for train_idx, val_idx in folds:
            self.assertEqual(len(train_idx), 80)
            self.assertEqual(len(val_idx), 20)
            self.assertTrue(set(train_idx).isdisjoint(set(val_idx)))
            val_pos = sum(y[i] for i in val_idx)
            self.assertEqual(val_pos, 4)

    def test_evaluate_cv_blocks_unsafe_candidate_feature(self) -> None:
        rows = [
            {"SeriousDlqin2yrs": i % 2, "x1": float(i), "x2": float((i * 3) % 7)}
            for i in range(40)
        ]
        bad_code = 'def fit_transform(tr, va):\n    return [r["SeriousDlqin2yrs"] for r in tr], [0.0 for _ in va]'
        res = evaluate_cv(
            rows,
            ["x1", "x2"],
            "SeriousDlqin2yrs",
            extra_feature_name="leaky",
            extra_feature_code=bad_code,
            n_splits=5,
            n_repeats=1,
            model_factory=lambda: LogisticBaselineModel(epochs=15),
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_stage, "ast_check")


if __name__ == "__main__":
    unittest.main()
