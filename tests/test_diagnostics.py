"""Unit tests for Step 3.3 Error-Driven Diagnostics (OOF Permutation Importance + Hard Samples)."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from error_diagnostics import format_diagnostics_for_llm, run_error_diagnostics  # noqa: E402
from model_evaluator import LogisticBaselineModel  # noqa: E402


class TestErrorDiagnostics(unittest.TestCase):
    def test_diagnostics_identifies_signal_feature_and_hard_samples(self) -> None:
        # Synthetic dataset where 'signal' strongly predicts target and 'noise' is irrelevant
        rows = []
        for i in range(100):
            y = 1 if i < 20 else 0
            # Make 3 deliberate hard FN cases (y=1 with low signal)
            if i < 3:
                signal = -2.0
            else:
                signal = 2.0 + (i % 5) * 0.2 if y == 1 else -1.5 + (i % 5) * 0.2
            noise = float((i * 17) % 13)
            rows.append({"SeriousDlqin2yrs": y, "signal": signal, "noise": noise})

        report = run_error_diagnostics(
            rows,
            feature_cols=["signal", "noise"],
            target_col="SeriousDlqin2yrs",
            n_splits=5,
            top_k_hard=5,
            model_factory=lambda: LogisticBaselineModel(epochs=40),
        )
        self.assertGreater(report.oof_auc, 0.70)
        self.assertEqual(report.top_importances[0].feature, "signal")
        self.assertGreater(report.top_importances[0].perm_importance, 0.10)
        self.assertGreater(report.hard_fn_count, 0)
        self.assertGreater(report.hard_fp_count, 0)

        prompt_text = format_diagnostics_for_llm(report)
        self.assertIn("Hard False Negatives", prompt_text)
        self.assertIn("Hard False Positives", prompt_text)


if __name__ == "__main__":
    unittest.main()
