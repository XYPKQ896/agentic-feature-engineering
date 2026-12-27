"""Unit tests for Step 3.1 Statistical Acceptance Gate (Wilcoxon + Win-Rate)."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stat_gate import evaluate_stat_gate, wilcoxon_greater_pvalue  # noqa: E402


class TestStatisticalGate(unittest.TestCase):
    def test_consistent_real_improvement_accepted(self) -> None:
        # 15 folds (5-fold x 3 repeats): 13/15 positive, steady +0.002 AUC gain
        base = [0.810 + 0.001 * (i % 5) for i in range(15)]
        deltas = [
            0.0025, 0.0018, 0.0031, -0.0003, 0.0022,
            0.0019, 0.0028, 0.0015, 0.0021, -0.0002,
            0.0030, 0.0024, 0.0017, 0.0020, 0.0016,
        ]
        cand = [b + d for b, d in zip(base, deltas)]

        res = evaluate_stat_gate(base, cand, perm_importance=0.0012)
        self.assertTrue(res.accepted, f"Expected accept, got reasons: {res.reasons}")
        self.assertEqual(res.win_count, 13)
        self.assertLess(res.p_value, 0.001)

    def test_lucky_single_fold_outlier_rejected(self) -> None:
        # Classic overfitting trap: 1 fold jumps +0.050 while 14 folds drop -0.001.
        # Mean gain is +0.0024 (a naive greedy agent would ACCEPT!), but Stat Gate rejects it.
        base = [0.810] * 15
        deltas = [0.050] + [-0.001] * 14
        cand = [b + d for b, d in zip(base, deltas)]

        res = evaluate_stat_gate(base, cand)
        self.assertFalse(res.accepted)
        self.assertGreater(res.mean_gain, 0.002)  # Mean looks great!
        self.assertEqual(res.win_count, 1)
        self.assertGreater(res.p_value, 0.90)
        self.assertTrue(any("Wilcoxon" in r for r in res.reasons))
        self.assertTrue(any("win rate" in r for r in res.reasons))

    def test_tiny_statistically_significant_gain_rejected_by_min_gain(self) -> None:
        # Improves on all 15 folds, but only by +0.0001 (below practical threshold 0.0005)
        base = [0.810] * 15
        cand = [0.8101] * 15

        res = evaluate_stat_gate(base, cand, min_gain=0.0005)
        self.assertFalse(res.accepted)
        self.assertLess(res.p_value, 0.001)
        self.assertTrue(any("Mean gain too small" in r for r in res.reasons))

    def test_regression_lower_is_better_rmse(self) -> None:
        # RMSE drops consistently by ~0.02 across 12/15 folds -> should ACCEPT
        base = [0.150] * 15
        deltas = [-0.02] * 12 + [0.002] * 3
        cand = [b + d for b, d in zip(base, deltas)]

        res = evaluate_stat_gate(base, cand, higher_is_better=False, min_gain=0.005)
        self.assertTrue(res.accepted, f"Unexpected reject: {res.reasons}")
        self.assertEqual(res.win_count, 12)

    def test_non_positive_permutation_importance_rejected(self) -> None:
        base = [0.810] * 15
        cand = [0.813] * 15

        res = evaluate_stat_gate(base, cand, perm_importance=0.0)
        self.assertFalse(res.accepted)
        self.assertTrue(any("permutation importance" in r for r in res.reasons))

    def test_exact_wilcoxon_all_positive_15_folds(self) -> None:
        # With 15 strictly positive distinct diffs, exact one-sided p = 1 / 2^15
        w_plus, p_val = wilcoxon_greater_pvalue([0.001 * (i + 1) for i in range(15)])
        self.assertEqual(w_plus, 120.0)
        self.assertAlmostEqual(p_val, 1.0 / (2**15), places=10)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_stat_gate([0.8] * 15, [0.8] * 10)


if __name__ == "__main__":
    unittest.main()
