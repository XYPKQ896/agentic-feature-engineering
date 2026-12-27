"""Unit tests for Step 2.2 restricted sandbox execution & runtime anti-leakage."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from code_sandbox import execute_feature_code  # noqa: E402


TARGET = "SeriousDlqin2yrs"


def _sample_splits():
    train_rows = [
        {"SeriousDlqin2yrs": 0, "MonthlyIncome": 4000.0, "NumberOfDependents": 1.0, "age": 40},
        {"SeriousDlqin2yrs": 1, "MonthlyIncome": 6000.0, "NumberOfDependents": 2.0, "age": 35},
        {"SeriousDlqin2yrs": 0, "MonthlyIncome": None, "NumberOfDependents": 0.0, "age": 50},
    ]
    val_rows = [
        {"SeriousDlqin2yrs": 1, "MonthlyIncome": None, "NumberOfDependents": 1.0, "age": 45},
        {"SeriousDlqin2yrs": 0, "MonthlyIncome": 10000.0, "NumberOfDependents": 3.0, "age": 60},
    ]
    return train_rows, val_rows


class TestSandboxExecution(unittest.TestCase):
    def test_stateful_fit_transform_uses_train_stats_only(self) -> None:
        code = """
import statistics

def fit_transform(train_rows, val_rows):
    valid_incomes = [r["MonthlyIncome"] for r in train_rows if r["MonthlyIncome"] is not None]
    train_median = statistics.median(valid_incomes)  # (4000 + 6000) / 2 = 5000

    def _apply(rows):
        out = []
        for r in rows:
            inc = r["MonthlyIncome"] if r["MonthlyIncome"] is not None else train_median
            deps = r["NumberOfDependents"] or 0.0
            out.append(inc / (deps + 1.0))
        return out

    return _apply(train_rows), _apply(val_rows)
"""
        train_rows, val_rows = _sample_splits()
        res = execute_feature_code(code, train_rows, val_rows, target_col=TARGET)
        self.assertTrue(res.ok, f"Unexpected failure: {res.error}")
        self.assertEqual(res.train_values, [2000.0, 2000.0, 5000.0])
        # val[0] had missing income -> filled with train_median=5000, divided by (1+1)=2 -> 2500.0
        self.assertEqual(res.val_values, [2500.0, 2500.0])

    def test_runtime_blocks_string_concat_target_bypass(self) -> None:
        # Sneaky code splits the target column name to evade static AST string matching
        code = """
def fit_transform(train_rows, val_rows):
    sneaky_col = "Serious" + "Dlqin2yrs"
    return [r[sneaky_col] for r in train_rows], [r[sneaky_col] for r in val_rows]
"""
        train_rows, val_rows = _sample_splits()
        res = execute_feature_code(code, train_rows, val_rows, target_col=TARGET)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "runtime")
        self.assertIn("KeyError", res.error or "")

    def test_timeout_stops_infinite_loop(self) -> None:
        code = """
def fit_transform(train_rows, val_rows):
    while True:
        pass
"""
        train_rows, val_rows = _sample_splits()
        res = execute_feature_code(code, train_rows, val_rows, target_col=TARGET, timeout_sec=0.2)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "runtime")
        self.assertIn("TimeoutError", res.error or "")

    def test_input_rows_cannot_be_mutated(self) -> None:
        code = """
def fit_transform(train_rows, val_rows):
    train_rows[0]["age"] = 999
    return [r["age"] for r in train_rows], [r["age"] for r in val_rows]
"""
        train_rows, val_rows = _sample_splits()
        res = execute_feature_code(code, train_rows, val_rows, target_col=TARGET)
        self.assertTrue(res.ok)
        self.assertEqual(train_rows[0]["age"], 40)

    def test_rejects_wrong_output_length(self) -> None:
        code = """
def fit_transform(train_rows, val_rows):
    return [1.0], [1.0]
"""
        train_rows, val_rows = _sample_splits()
        res = execute_feature_code(code, train_rows, val_rows, target_col=TARGET)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "contract")
        self.assertIn("length mismatch", res.error or "")


if __name__ == "__main__":
    unittest.main()
