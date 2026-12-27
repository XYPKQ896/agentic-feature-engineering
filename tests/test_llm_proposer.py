"""Unit tests for Step 4.3 OpenAI-Compatible LLM Proposer & Cost Telemetry."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feature_agent import FeatureMiningAgent  # noqa: E402
from llm_proposer import (  # noqa: E402
    LLMConfig,
    OpenAICompatibleProposer,
    parse_proposal_json,
)
from model_evaluator import LogisticBaselineModel  # noqa: E402


class TestLLMProposer(unittest.TestCase):
    def test_parse_raw_and_markdown_fenced_json(self) -> None:
        raw = json.dumps({
            "feature_name": "income_per_person",
            "hypothesis": "Per-capita income captures household repayment buffer",
            "transform_type": "row_wise",
            "python_code": "def fit_transform(tr, va):\n    return [1.0]*len(tr), [1.0]*len(va)",
        })
        fenced = f"```json\n{raw}\n```"

        p1 = parse_proposal_json(raw)
        p2 = parse_proposal_json(fenced)
        self.assertEqual(p1.feature_name, "income_per_person")
        self.assertEqual(p1, p2)

    def test_parse_rejects_invalid_schema_or_transform_type(self) -> None:
        bad_type = json.dumps({
            "feature_name": "feat_a",
            "hypothesis": "test",
            "transform_type": "global_cheat",
            "python_code": "def fit_transform(tr, va): return [], []",
        })
        with self.assertRaises(ValueError):
            parse_proposal_json(bad_type)

        bad_name = json.dumps({
            "feature_name": "123 bad name!",
            "hypothesis": "test",
            "transform_type": "row_wise",
            "python_code": "def fit_transform(tr, va): return [], []",
        })
        with self.assertRaises(ValueError):
            parse_proposal_json(bad_name)

    def test_propose_and_repair_payload_and_usage_ledger(self) -> None:
        captured_payloads = []

        def fake_transport(url, headers, payload, timeout):
            captured_payloads.append((url, headers, payload))
            if len(captured_payloads) == 1:
                content = json.dumps({
                    "feature_name": "clean_x1",
                    "hypothesis": "Remove >=90 sentinel values",
                    "transform_type": "row_wise",
                    "python_code": "def fit_transform(tr, va)\n    return [], []",  # syntax error
                })
                return {
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 120},
                }
            content = json.dumps({
                "feature_name": "clean_x1",
                "hypothesis": "Remove >=90 sentinel values",
                "transform_type": "row_wise",
                "python_code": (
                    "def fit_transform(tr, va):\n"
                    "    def _c(rs): return [0.0 if r['x1'] >= 90 else r['x1'] for r in rs]\n"
                    "    return _c(tr), _c(va)"
                ),
            })
            return {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 350, "completion_tokens": 100},
            }

        cfg = LLMConfig(
            base_url="https://api.example.com/v1",
            api_key="sk-test-dummy",
            model="deepseek-chat",
        )
        proposer = OpenAICompatibleProposer(
            config=cfg,
            target_col="SeriousDlqin2yrs",
            dataset_schema_text="x1: past due count (contains 96/98 sentinel)",
            data_profile_text="x1: max=99, p95=3",
            transport=fake_transport,
        )

        # Wire directly into the 6-node FeatureMiningAgent!
        rows = []
        for i in range(120):
            y = 1 if (i % 5 == 0) else 0
            x1 = 99.0 if i % 17 == 0 else (3.0 if y == 1 else 0.0) + (i % 4) * 0.1
            x2 = float((i * 7) % 11)
            rows.append({"SeriousDlqin2yrs": y, "x1": x1, "x2": x2})

        agent = FeatureMiningAgent(
            rows=rows,
            feature_cols=["x1", "x2"],
            target_col="SeriousDlqin2yrs",
            proposer=proposer,
            n_splits=5,
            n_repeats=2,
            min_gain=0.01,
            model_factory=lambda: LogisticBaselineModel(epochs=30),
            verbose=False,
        )
        state = agent.run(max_rounds=1, patience=2, max_repairs=2)

        # Verify Agent accepted the repaired feature
        self.assertEqual([f.feature_name for f in state.accepted_features], ["clean_x1"])
        self.assertEqual(state.history[0].retries_used, 1)

        # Verify HTTP contract, prompt injection, and usage ledger
        self.assertEqual(len(captured_payloads), 2)
        url0, headers0, body0 = captured_payloads[0]
        self.assertEqual(url0, "https://api.example.com/v1/chat/completions")
        self.assertEqual(headers0["Authorization"], "Bearer sk-test-dummy")
        self.assertEqual(body0["response_format"], {"type": "json_object"})
        self.assertIn("Business Schema", body0["messages"][1]["content"])
        self.assertIn("Model Error Diagnostics", body0["messages"][1]["content"])

        _, _, body1 = captured_payloads[1]
        self.assertIn("SyntaxError", body1["messages"][1]["content"])

        summary = proposer.usage.summary()
        self.assertEqual(summary["propose_calls"], 1)
        self.assertEqual(summary["repair_calls"], 1)
        self.assertEqual(summary["prompt_tokens"], 850)
        self.assertEqual(summary["completion_tokens"], 220)
        self.assertGreater(summary["estimated_cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
