"""Unit tests for Step 2.1 AST static safety & leakage checker."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from code_sandbox import check_code_safety  # noqa: E402


TARGET = "SeriousDlqin2yrs"


class TestAstSafetyChecker(unittest.TestCase):
    def test_valid_feature_code_passes(self) -> None:
        code = """
import math

def compute_feature(row):
    # Safe comment mentioning SeriousDlqin2yrs should NOT trigger false alarm
    income = row["MonthlyIncome"] or 0.0
    deps = row["NumberOfDependents"] or 0.0
    return math.log1p(income / (deps + 1.0))
"""
        res = check_code_safety(code, TARGET)
        self.assertTrue(res.passed, f"Unexpected violations: {res.violations}")

    def test_blocks_os_import(self) -> None:
        code = "import os\nos.system('rm -rf /')"
        res = check_code_safety(code, TARGET)
        self.assertFalse(res.passed)
        self.assertTrue(any("Forbidden import" in v for v in res.violations))

    def test_blocks_subprocess_import_from(self) -> None:
        code = "from subprocess import check_output\ncheck_output(['ls'])"
        res = check_code_safety(code, TARGET)
        self.assertFalse(res.passed)
        self.assertTrue(any("Forbidden import-from" in v for v in res.violations))

    def test_blocks_target_string_leakage(self) -> None:
        code = 'def feat(row):\n    return row["SeriousDlqin2yrs"] * 10'
        res = check_code_safety(code, TARGET)
        self.assertFalse(res.passed)
        self.assertTrue(any("Target leakage" in v for v in res.violations))

    def test_blocks_target_attribute_leakage(self) -> None:
        code = "def feat(df):\n    return df.SeriousDlqin2yrs + 1"
        res = check_code_safety(code, TARGET)
        self.assertFalse(res.passed)
        self.assertTrue(any("Target leakage" in v for v in res.violations))

    def test_blocks_open_and_eval(self) -> None:
        code = "data = open('/etc/passwd').read()\neval('1+1')"
        res = check_code_safety(code, TARGET)
        self.assertFalse(res.passed)
        self.assertEqual(len(res.violations), 2)

    def test_blocks_dunder_sandbox_escape(self) -> None:
        code = "x = ().__class__.__bases__[0].__subclasses__()"
        res = check_code_safety(code, TARGET)
        self.assertFalse(res.passed)
        self.assertTrue(any("dunder" in v for v in res.violations))

    def test_reports_syntax_error_cleanly(self) -> None:
        code = "def broken(row)\n    return 1"
        res = check_code_safety(code, TARGET)
        self.assertFalse(res.passed)
        self.assertTrue(any("SyntaxError" in v for v in res.violations))


if __name__ == "__main__":
    unittest.main()
