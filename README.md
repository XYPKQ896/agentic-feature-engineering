# Agentic Feature Engineering

An **error-driven, leakage-free, statistically gated automated feature mining Agent** for tabular machine learning.

Instead of letting an LLM generate unchecked Pandas snippets and greedily keeping anything that nudges CV up by `0.0001`, this framework closes a 6-node loop designed around three core challenges: **data leakage prevention**, **validation-set overfitting (p-hacking)**, and **semantic interpretability**.

---

## Architecture (6-Node Closed Loop)

```text
[1. Data Profile & 15-Fold Baseline] ──▶ [2. OOF Error Diagnostics (Hard FN/FP + Perm Imp)]
                                                                │
                                                                ▼
[6. Memory Bank & Convergence] ◀── [5. Wilcoxon Stat Gate] ◀── [4. 3-Layer Sandbox & Fold-Isolated CV]
                                                                ▲               │
                                                                │  (self-repair │ up to 2 retries)
                                                                └─────── [3. Structured LLM Proposer]
```

### Key Guardrails
1. **Strict Holdout Isolation ([`src/data_splitter.py`](src/data_splitter.py), [`src/data_profiler.py`](src/data_profiler.py))**: Stratified 80/20 split locks `holdout_test.csv` away before profiling or searching begins.
2. **3-Layer Defense-in-Depth Sandbox ([`src/code_sandbox.py`](src/code_sandbox.py))**:
   - **Layer 1 (AST Static Check)**: Import whitelist (`math`, `statistics`, `numpy`, `pandas`), blocks dangerous builtins (`eval`, `open`, `exec`), dunder sandbox escapes (`__subclasses__`), and target-column references.
   - **Layer 2 (Runtime Isolation)**: Restricted `__builtins__`, target column physically stripped before execution, deep-copied inputs, `SIGALRM` timeout protection, and mandatory `fit_transform(train_rows, val_rows)` contract executed **inside every CV fold**.
   - **Layer 3 (Quality & Collinearity Gate)**: Rejects `Inf`, `>95%` missing, zero-variance, and highly collinear (`|r| > 0.98`) features using training-fold statistics only.
3. **Error-Driven Feedback ([`src/error_diagnostics.py`](src/error_diagnostics.py))**: Computes Out-of-Fold Permutation Importance and Hard False Negative / Hard False Positive divergence profiles so the proposer targets real model blind spots.
4. **Statistical Acceptance Gate ([`src/stat_gate.py`](src/stat_gate.py))**: Compares 15 paired fold scores (5-fold × 3 repeats) using minimum practical gain (`>= 0.0005`), **exact one-sided paired Wilcoxon signed-rank test (`p < 0.05`)**, fold win-rate (`>= 70%`), and positive Permutation Importance (`> 0`).
5. **OpenAI-Compatible LLM Proposer ([`src/llm_proposer.py`](src/llm_proposer.py))**: Enforces JSON Schema output (`feature_name`, `hypothesis`, `transform_type`, `python_code`), supports self-repair on syntax/runtime errors, and logs token usage, latency, and estimated USD cost.

---

## Verified 3-Arm Ablation Results

Evaluated on the synthetic Give Me Some Credit benchmark (`dev.csv`: 1,600 rows; untouched `holdout_test.csv`: 400 rows) under identical 5-fold × 3-repeat CV and candidate stream (`experiments/run_ablation.py`):

| Method | +Features | Dev 15-Fold CV AUC | Untouched Holdout Test AUC |
| --- | :---: | :---: | :---: |
| Raw Baseline (10 raw features) | 0 | `0.6230` | `0.6332` |
| Naive Greedy Agent (No Stat Gate) | 4 | **`0.7477`** *(highest on CV)* | `0.7708` |
| **Full Agent (AST + Wilcoxon Stat Gate)** | **2** | `0.7456` | **`0.7862`** *(+0.0154 over Greedy)* |

**Takeaway:** The greedy agent accepted 2 extra statistically insignificant features (`clipped_log_utilization`, `unsecured_credit_lines`), inflating Dev CV (`0.7477`) while hurting generalization on the untouched holdout set (`0.7708`). The statistically gated agent kept only 2 high-signal features (`clean_delinquency_severity`, `log_per_capita_income`) and outperformed greedy on Holdout Test by **+1.54% AUC** (+15.30% over raw baseline).

---

## Quick Start (Zero External Dependencies)

The core engine runs out-of-the-box on **Python 3.12+** without installing external packages:

```bash
# 1. Run all 33 unit & integration tests
python3 -m unittest discover -s tests -v

# 2. Generate sample data (or place real Kaggle cs-training.csv at data/raw/cs-training.csv)
python3 scripts/make_sample_data.py
python3 src/data_splitter.py
python3 src/data_profiler.py

# 3. Run the 5-round closed-loop Feature Mining Agent demo
python3 src/feature_agent.py

# 4. Run the 3-arm ablation study & single-shot holdout evaluation
python3 experiments/run_ablation.py
```

### Connecting a Real LLM API (DeepSeek / Qwen / OpenAI / Ollama)

Configure credentials via environment variables (never hardcode keys):

```bash
export LLM_BASE_URL="https://api.deepseek.com/v1"
export LLM_API_KEY="your-api-key"
export LLM_MODEL="deepseek-chat"
```

Then pass `OpenAICompatibleProposer(LLMConfig.from_env(), target_col="SeriousDlqin2yrs", ...)` into `FeatureMiningAgent`.

---

## Repository Layout

```text
agentic-feature-engineering/
├── configs/
│   └── dataset_schemas.yaml      # Business semantics & known domain traps
├── scripts/
│   └── make_sample_data.py       # Synthetic Give Me Some Credit sample generator
├── src/
│   ├── data_splitter.py          # Stratified 80/20 holdout splitter
│   ├── data_profiler.py          # Leakage-free dev-only data profiler
│   ├── code_sandbox.py           # 3-layer AST + restricted runtime + collinearity gate
│   ├── stat_gate.py              # Exact paired Wilcoxon signed-rank & win-rate gate
│   ├── model_evaluator.py        # Repeated Stratified K-Fold + exact ROC-AUC
│   ├── error_diagnostics.py      # OOF Permutation Importance + Hard FN/FP profiler
│   ├── feature_agent.py          # 6-node closed-loop state machine & memory bank
│   └── llm_proposer.py           # OpenAI-compatible JSON proposer & cost ledger
├── experiments/
│   ├── run_ablation.py           # 3-arm ablation & holdout blind-box evaluation
│   ├── agent_demo_trace.json     # 5-round closed-loop trace
│   └── ablation_results.json     # Recorded ablation benchmark metrics
├── tests/                        # 33 unit & end-to-end integration tests
├── requirements.txt
└── README.md
```
