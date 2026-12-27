"""Step 4.3: OpenAI-Compatible LLM Proposer (Structured Output + Cost Telemetry).

Implements the `FeatureProposer` protocol using Python's standard library HTTP
client (`urllib.request`), so it works out-of-the-box with DeepSeek, Qwen,
OpenAI, SiliconFlow, Ollama, or any OpenAI-compatible `/chat/completions` API.

Key guarantees:
  1. Enforces strict JSON schema (`feature_name`, `hypothesis`, `transform_type`, `python_code`)
  2. Injects Step 1.1 business schema + Step 1.3 data profile + Step 3.3 diagnostics + Step 4.1 memory
  3. Tracks prompt/completion tokens, latency, repair count, and estimated USD cost
"""

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from feature_agent import FeatureProposal


SYSTEM_PROMPT_TEMPLATE = """You are a senior financial data scientist and feature engineering agent.
Your job is to propose ONE high-signal, leakage-free Python feature per round based on the
dataset business schema, data profile, model error diagnostics, and past experiment memory.

STRICT ENGINEERING RULES:
1. Define exactly ONE function with signature:
       def fit_transform(train_rows, val_rows) -> tuple[list, list]
   where `train_rows` and `val_rows` are lists of dicts mapping feature names to float or None.
2. ANTI-LEAKAGE:
   - NEVER reference or read the target column `{target_col}` in any way.
   - Any cross-row statistic (median, mean, quantile, groupby) MUST be fitted on `train_rows` ONLY
     and then applied to both `train_rows` and `val_rows`.
3. SANDBOX:
   - Allowed imports ONLY: `math`, `statistics`, `numpy`, `pandas`.
   - Never produce `inf`, all-null, constant, or linear clones of existing columns.
   - Guard against `None` values and division by zero cleanly.
4. OUTPUT FORMAT:
   Respond with a SINGLE valid JSON object containing EXACTLY these 4 string keys:
   {{
     "feature_name": "snake_case_identifier",
     "hypothesis": "concise domain rationale tied to the error diagnostics",
     "transform_type": "row_wise" or "stateful",
     "python_code": "complete Python code defining fit_transform(train_rows, val_rows)"
   }}
"""


@dataclass
class LLMConfig:
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    temperature: float = 0.2
    timeout_sec: float = 45.0
    # Default reference pricing (USD per 1M tokens); override for your chosen provider
    input_price_per_1m: float = 0.27
    output_price_per_1m: float = 1.10

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", cls.base_url).rstrip("/"),
            api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
            model=os.environ.get("LLM_MODEL", cls.model),
            temperature=float(os.environ.get("LLM_TEMPERATURE", str(cls.temperature))),
        )


@dataclass
class UsageLedger:
    propose_calls: int = 0
    repair_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_elapsed_sec: float = 0.0
    input_price_per_1m: float = 0.27
    output_price_per_1m: float = 1.10

    @property
    def total_calls(self) -> int:
        return self.propose_calls + self.repair_calls

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_cost = (self.prompt_tokens / 1_000_000.0) * self.input_price_per_1m
        out_cost = (self.completion_tokens / 1_000_000.0) * self.output_price_per_1m
        return round(in_cost + out_cost, 6)

    def summary(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "propose_calls": self.propose_calls,
            "repair_calls": self.repair_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_elapsed_sec": round(self.total_elapsed_sec, 3),
            "estimated_cost_usd": self.estimated_cost_usd,
        }


def parse_proposal_json(raw_text: str) -> FeatureProposal:
    """Extract and validate a structured FeatureProposal from raw LLM output."""
    text = raw_text.strip()
    # Strip optional markdown code fences (```json ... ```)
    fence_match = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not valid JSON: {exc}") from exc

    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")

    required = ("feature_name", "hypothesis", "transform_type", "python_code")
    missing = [k for k in required if not isinstance(obj.get(k), str) or not obj[k].strip()]
    if missing:
        raise ValueError(f"Missing or empty required fields in LLM JSON: {missing}")

    feat_name = obj["feature_name"].strip()
    if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", feat_name):
        raise ValueError(f"Invalid feature_name identifier: '{feat_name}'")

    t_type = obj["transform_type"].strip()
    if t_type not in {"row_wise", "stateful"}:
        raise ValueError(f"transform_type must be 'row_wise' or 'stateful', got '{t_type}'")

    return FeatureProposal(
        feature_name=feat_name,
        hypothesis=obj["hypothesis"].strip(),
        transform_type=t_type,
        python_code=obj["python_code"].strip(),
    )


TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def _default_http_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {exc.code}: {body[:300]}") from exc


class OpenAICompatibleProposer:
    """Production LLM proposer speaking OpenAI `/chat/completions` with cost tracking."""

    def __init__(
        self,
        config: LLMConfig,
        target_col: str,
        dataset_schema_text: str = "",
        data_profile_text: str = "",
        transport: TransportFn | None = None,
    ) -> None:
        self.config = config
        self.target_col = target_col
        self.dataset_schema_text = dataset_schema_text.strip()
        self.data_profile_text = data_profile_text.strip()
        self._transport = transport or _default_http_post
        self.usage = UsageLedger(
            input_price_per_1m=config.input_price_per_1m,
            output_price_per_1m=config.output_price_per_1m,
        )

    def _call_chat(self, user_prompt: str, is_repair: bool) -> FeatureProposal:
        if self._transport is _default_http_post and not self.config.api_key:
            raise ValueError(
                "Missing API key: set LLM_API_KEY (or OPENAI_API_KEY) before calling a live LLM."
            )

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT_TEMPLATE.format(target_col=self.target_col),
                },
                {"role": "user", "content": user_prompt},
            ],
        }

        t0 = time.monotonic()
        resp = self._transport(url, headers, payload, self.config.timeout_sec)
        elapsed = time.monotonic() - t0

        # Record usage telemetry
        if is_repair:
            self.usage.repair_calls += 1
        else:
            self.usage.propose_calls += 1
        self.usage.total_elapsed_sec += elapsed

        usage_obj = resp.get("usage") or {}
        self.usage.prompt_tokens += int(usage_obj.get("prompt_tokens", 0))
        self.usage.completion_tokens += int(usage_obj.get("completion_tokens", 0))

        try:
            content = resp["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Unexpected LLM API response shape: {resp}") from exc

        return parse_proposal_json(content)

    def propose(self, diagnostics_text: str, memory_text: str, round_id: int) -> FeatureProposal | None:
        sections = [f"Round {round_id}: Propose ONE new feature targeting the model's current blind spots."]
        if self.dataset_schema_text:
            sections.append(f"=== Business Schema ===\n{self.dataset_schema_text}")
        if self.data_profile_text:
            sections.append(f"=== Dev Data Profile ===\n{self.data_profile_text}")
        sections.append(diagnostics_text)
        sections.append(memory_text)
        sections.append("Do NOT repeat any previously accepted or rejected feature idea. Return JSON only.")
        return self._call_chat("\n\n".join(sections), is_repair=False)

    def repair(self, proposal: FeatureProposal, error_stage: str, error_msg: str) -> FeatureProposal:
        repair_prompt = (
            f"Your previous feature code for '{proposal.feature_name}' failed sandbox verification.\n"
            f"Failure stage: {error_stage}\n"
            f"Error message: {error_msg}\n\n"
            f"Original hypothesis: {proposal.hypothesis}\n"
            f"Broken code:\n```python\n{proposal.python_code}\n```\n\n"
            f"Fix the bug while keeping the exact same JSON schema and anti-leakage rules. Return JSON only."
        )
        return self._call_chat(repair_prompt, is_repair=True)
