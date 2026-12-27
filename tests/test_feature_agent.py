"""Unit tests for Step 4.1 6-Node Feature Mining Agent (self-repair, memory, convergence)."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feature_agent import (  # noqa: E402
    FeatureMiningAgent,
    FeatureProposal,
    format_memory_for_llm,
)
from model_evaluator import LogisticBaselineModel  # noqa: E402


class _TestProposer:
    def __init__(self) -> None:
        self.repaired_calls = 0

    def propose(self, diagnostics_text: str, memory_text: str, round_id: int) -> FeatureProposal | None:
        if round_id == 1:
            # Starts with syntax error -> should trigger repair() and then pass!
            return FeatureProposal(
                feature_name="clean_signal",
                hypothesis="Clean outlier spike >= 90 to recover true linear signal",
                transform_type="row_wise",
                python_code="def fit_transform(tr, va)\n    return [], []",  # missing colon
            )
        if round_id == 2:
            # Pure linear duplicate -> blocked by quality gate (no repair retry wasted)
            return FeatureProposal(
                feature_name="dup_x1",
                hypothesis="Linear clone of x1",
                transform_type="row_wise",
                python_code="def fit_transform(tr, va):\n    return [r['x1']*2 for r in tr], [r['x1']*2 for r in va]",
            )
        return None

    def repair(self, proposal: FeatureProposal, error_stage: str, error_msg: str) -> FeatureProposal:
        self.repaired_calls += 1
        fixed = """
def fit_transform(tr, va):
    def _c(rs):
        return [0.0 if r["x1"] >= 90 else r["x1"] for r in rs]
    return _c(tr), _c(va)
"""
        return FeatureProposal(
            feature_name=proposal.feature_name,
            hypothesis=proposal.hypothesis,
            transform_type=proposal.transform_type,
            python_code=fixed,
        )


class TestFeatureMiningAgent(unittest.TestCase):
    def test_self_repair_acceptance_and_quality_rejection(self) -> None:
        # Synthetic dataset where x1 has a huge sentinel spike (99) corrupting raw baseline
        rows = []
        for i in range(120):
            y = 1 if (i % 5 == 0) else 0
            x1 = 99.0 if i % 17 == 0 else (3.0 if y == 1 else 0.0) + (i % 4) * 0.1
            x2 = float((i * 7) % 11)
            rows.append({"SeriousDlqin2yrs": y, "x1": x1, "x2": x2})

        proposer = _TestProposer()
        agent = FeatureMiningAgent(
            rows=rows,
            feature_cols=["x1", "x2"],
            target_col="SeriousDlqin2yrs",
            proposer=proposer,
            n_splits=5,
            n_repeats=2,  # 10 folds for fast unit test
            min_gain=0.01,
            model_factory=lambda: LogisticBaselineModel(epochs=30),
            verbose=False,
        )
        state = agent.run(max_rounds=3, patience=2, max_repairs=2)

        self.assertEqual(proposer.repaired_calls, 1)
        self.assertEqual([f.feature_name for f in state.accepted_features], ["clean_signal"])
        self.assertEqual(len(state.history), 2)
        self.assertEqual(state.history[0].outcome, "accepted")
        self.assertEqual(state.history[0].retries_used, 1)
        self.assertEqual(state.history[1].outcome, "rejected_sandbox")

        mem_str = format_memory_for_llm(state.history)
        self.assertIn("ACCEPTED", mem_str)
        self.assertIn("REJECTED_SANDBOX", mem_str)


if __name__ == "__main__":
    unittest.main()
