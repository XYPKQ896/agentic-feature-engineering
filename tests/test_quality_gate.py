"""Unit tests for Step 2.3 feature quality & collinearity gate."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from code_sandbox import run_sandbox_pipeline  # noqa: E402


TARGET = "SeriousDlqin2yrs"


def _sample_data():
    train_rows = [
        {"SeriousDlqin2yrs": 0, "MonthlyIncome": 3000.0, "NumberOfDependents": 0.0, "age": 28},
        {"SeriousDlqin2yrs": 1, "MonthlyIncome": 5000.0, "NumberOfDependents": 2.0, "age": 35},
        {"SeriousDlqin2yrs": 0, "MonthlyIncome": 8000.0, "NumberOfDependents": 1.0, "age": 42},
        {"SeriousDlqin2yrs": 0, "MonthlyIncome": 12000.0, "NumberOfDependents": 3.0, "age": 55},
        {"SeriousDlqin2yrs": 1, "MonthlyIncome": 4000.0, "NumberOfDependents": 4.0, "age": 31},
    ]
    val_rows = [
        {"SeriousDlqin2yrs": 0, "MonthlyIncome": 6000.0, "NumberOfDependents": 1.0, "age": 40},
        {"SeriousDlqin2yrs": 1, "MonthlyIncome": 2500.0, "NumberOfDependents": 2.0, "age": 29},
    ]
    return train_rows, val_rows


class TestQualityAndCollinearityGate(unittest.TestCase):
    def test_meaningful_nonlinear_feature_passes(self) -> None:
        code = """
def fit_transform(train_rows, val_rows):
    def _calc(rows):
        return [r["MonthlyIncome"] / (r["NumberOfDependents"] + 1.0) for r in rows]
    return _calc(train_rows), _calc(val_rows)
"""
        train_rows, val_rows = _sample_data()
        res = run_sandbox_pipeline(code, train_rows, val_rows, target_col=TARGET)
        self.assertTrue(res.ok, f"Unexpected failure: {res.error}")
        self.assertEqual(res.stage, "ok")

    def test_rejects_constant_feature(self) -> None:
        code = """
def fit_transform(train_rows, val_rows):
    return [0.0 for _ in train_rows], [0.0 for _ in val_rows]
"""
        train_rows, val_rows = _sample_data()
        res = run_sandbox_pipeline(code, train_rows, val_rows, target_col=TARGET)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "quality")
        self.assertIn("Constant feature", res.error or "")

    def test_rejects_all_null_or_nan_feature(self) -> None:
        code = """
def fit_transform(train_rows, val_rows):
    return [float("nan") for _ in train_rows], [None for _ in val_rows]
"""
        train_rows, val_rows = _sample_data()
        res = run_sandbox_pipeline(code, train_rows, val_rows, target_col=TARGET)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "quality")
        self.assertIn("Too many missing values", res.error or "")

    def test_rejects_inf_values(self) -> None:
        code = """
def fit_transform(train_rows, val_rows):
    return [float("inf") if i == 0 else float(i) for i in range(len(train_rows))], [1.0 for _ in val_rows]
"""
        train_rows, val_rows = _sample_data()
        res = run_sandbox_pipeline(code, train_rows, val_rows, target_col=TARGET)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "quality")
        self.assertIn("Inf", res.error or "")

    def test_rejects_collinear_linear_clone(self) -> None:
        # Pure linear scaling of MonthlyIncome has |r| = 1.0 -> redundant!
        code = """
def fit_transform(train_rows, val_rows):
    return [r["MonthlyIncome"] * 12.0 + 100.0 for r in train_rows], [r["MonthlyIncome"] * 12.0 + 100.0 for r in val_rows]
"""
        train_rows, val_rows = _sample_data()
        res = run_sandbox_pipeline(code, train_rows, val_rows, target_col=TARGET)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "quality")
        self.assertIn("Redundant with existing feature 'MonthlyIncome'", res.error or "")


if __name__ == "__main__":
    unittest.main()
