# Agentic Feature Engineering

<p align="center">
  面向表格机器学习的误差驱动、防泄漏、带统计学门控的自动化特征挖掘 Agent<br />
  An error-driven, leakage-free, statistically gated automated feature mining Agent for tabular ML
</p>

<p align="center">
  <a href="#zh">简体中文</a> · <a href="#en">English</a>
</p>

---

<a id="zh"></a>

## 简体中文

这是一个**误差驱动、防数据泄漏、带统计学门控的自动化特征挖掘 Agent**，面向表格机器学习任务。

与“让大模型随便生成几行 Pandas 代码、只要验证集分数涨了 `0.0001` 就保留”的做法不同，本项目围绕三个核心问题构建了 6 节点闭环：**防数据泄漏**、**防验证集过拟合（多重检验 / p-hacking）** 与 **业务语义可解释性**。

### 架构设计（6 节点闭环）

```text
[1. 数据体检与 15 折基线] ──▶ [2. OOF 误差诊断（难例 FN/FP + 置换重要度）]
                                                            │
                                                            ▼
[6. 记忆库更新与收敛判断] ◀── [5. Wilcoxon 统计门控] ◀── [4. 三层防泄漏沙盒 & 折内交叉验证]
                                                            ▲               │
                                                            │  （失败自动修复│ 最多重试 2 次）
                                                            └─────── [3. 结构化 LLM 特征提案器]
```

#### 核心护栏机制
1. **严格 Holdout 隔离（[`src/data_splitter.py`](src/data_splitter.py)、[`src/data_profiler.py`](src/data_profiler.py)）**：在数据体检和特征搜索开始前，先通过分层 80/20 切分锁死 `holdout_test.csv`，全流程绝不触碰。
2. **三层纵深防御沙盒（[`src/code_sandbox.py`](src/code_sandbox.py)）**：
   - **Layer 1（AST 静态审查）**：采用模块白名单（`math`、`statistics`、`numpy`、`pandas`），拦截危险内置函数（`eval`、`open`、`exec`）、魔术属性沙盒逃逸（`__subclasses__`）及目标列引用。
   - **Layer 2（运行时隔离）**：受限 `__builtins__`、执行前物理剥离目标列、输入深拷贝防篡改、`SIGALRM` 超时控制，并强制遵循 `fit_transform(train_rows, val_rows)` 接口在**每一折内部**独立执行。
   - **Layer 3（质量与共线性门控）**：仅基于训练集统计量过滤含 `Inf`、缺失率 `> 95%`、零方差常数以及高度共线性（`|r| > 0.98`）的冗余特征。
3. **误差驱动反馈（[`src/error_diagnostics.py`](src/error_diagnostics.py)）**：基于折外预测（OOF）计算置换特征重要度（Permutation Importance）以及最难漏报样本（Hard FN）/ 最难误报样本（Hard FP）分布偏移画像，引导提案器精准补盲。
4. **统计学准入门控（[`src/stat_gate.py`](src/stat_gate.py)）**：在 15 折配对分数（5 折 × 3 次重复）上同时校验最小增益阈值（`>= 0.0005`）、**精确单侧配对 Wilcoxon 符号秩检验（`p < 0.05`）**、折胜率（`>= 70%`）以及正向置换重要度（`> 0`）。
5. **OpenAI 兼容 LLM 提案器（[`src/llm_proposer.py`](src/llm_proposer.py)）**：强制结构化 JSON 输出（`feature_name`、`hypothesis`、`transform_type`、`python_code`），支持语法/运行时报错自动修复，并记录 Token 用量、耗时与估算美元成本。

### 三线消融实验实测结果

在合成 Give Me Some Credit 基准集（`dev.csv`：1,600 行；独立锁死 `holdout_test.csv`：400 行）上，使用相同的 5 折 × 3 次交叉验证与候选特征流进行对照（[`experiments/run_ablation.py`](experiments/run_ablation.py)）：

| 实验组 | 新增特征数 | Dev 15 折 CV AUC | 独立 Holdout Test AUC |
| --- | :---: | :---: | :---: |
| Raw Baseline（原始 10 特征） | 0 | `0.6230` | `0.6332` |
| Naive Greedy Agent（无统计门控） | 4 | **`0.7477`** *(CV 最高)* | `0.7708` |
| **Full Agent（AST + Wilcoxon 统计门控）** | **2** | `0.7456` | **`0.7862`** *(反超贪心版 +0.0154)* |

**核心结论：** 贪心版额外保留了 2 个统计不显著的特征（`clipped_log_utilization`、`unsecured_credit_lines`），虚高了开发集 CV（`0.7477`），但在独立测试集上回落至 `0.7708`。带统计门控的 Full Agent 仅保留 2 个高信号特征（`clean_delinquency_severity`、`log_per_capita_income`），在 Holdout Test 上较贪心版高出 **+1.54% AUC**（较原始基线提升 **+15.30% AUC**）。

### 快速开始（零外部依赖）

核心引擎基于 **Python 3.12+** 标准库即可直接运行，无需安装第三方依赖：

```bash
# 1. 运行全部 33 个单元与集成测试
python3 -m unittest discover -s tests -v

# 2. 生成示例数据（或将真实 Kaggle cs-training.csv 放入 data/raw/cs-training.csv）
python3 scripts/make_sample_data.py
python3 src/data_splitter.py
python3 src/data_profiler.py

# 3. 运行 5 轮闭环 Feature Mining Agent 演示
python3 src/feature_agent.py

# 4. 运行三线消融实验与独立测试集开盲盒评估
python3 experiments/run_ablation.py
```

#### 接入真实 LLM API（DeepSeek / 通义千问 / OpenAI / Ollama）

通过环境变量配置密钥（切勿将密钥硬编码进代码）：

```bash
export LLM_BASE_URL="https://api.deepseek.com/v1"
export LLM_API_KEY="your-api-key"
export LLM_MODEL="deepseek-chat"
```

随后将 `OpenAICompatibleProposer(LLMConfig.from_env(), target_col="SeriousDlqin2yrs", ...)` 传入 `FeatureMiningAgent` 即可运行。

### 仓库目录结构

```text
agentic-feature-engineering/
├── configs/
│   └── dataset_schemas.yaml      # 业务字段语义与已知数据坑点说明
├── scripts/
│   └── make_sample_data.py       # 合成 Give Me Some Credit 示例数据生成器
├── src/
│   ├── data_splitter.py          # 分层 80/20 Holdout 切分器
│   ├── data_profiler.py          # 仅面向 dev.csv 的防泄漏数据体检器
│   ├── code_sandbox.py           # 三层 AST + 受限运行时 + 共线性过滤沙盒
│   ├── stat_gate.py              # 精确配对 Wilcoxon 符号秩检验与胜率门控
│   ├── model_evaluator.py        # Repeated Stratified K-Fold + 精确 ROC-AUC
│   ├── error_diagnostics.py      # OOF 置换重要度 + Hard FN/FP 难例画像
│   ├── feature_agent.py          # 6 节点闭环状态机与历史记忆库
│   └── llm_proposer.py           # OpenAI 兼容 JSON 提案器与成本账本
├── experiments/
│   ├── run_ablation.py           # 三线消融与独立 Holdout 盲盒评估脚本
│   ├── agent_demo_trace.json     # 5 轮闭环演示日志
│   └── ablation_results.json     # 实测消融指标存档
├── tests/                        # 33 个单元与端到端集成测试
├── requirements.txt
└── README.md
```

---

<a id="en"></a>

## English

An **error-driven, leakage-free, statistically gated automated feature mining Agent** for tabular machine learning.

Instead of letting an LLM generate unchecked Pandas snippets and greedily keeping anything that nudges CV up by `0.0001`, this framework closes a 6-node loop designed around three core challenges: **data leakage prevention**, **validation-set overfitting (p-hacking)**, and **semantic interpretability**.

### Architecture (6-Node Closed Loop)

```text
[1. Data Profile & 15-Fold Baseline] ──▶ [2. OOF Error Diagnostics (Hard FN/FP + Perm Imp)]
                                                                │
                                                                ▼
[6. Memory Bank & Convergence] ◀── [5. Wilcoxon Stat Gate] ◀── [4. 3-Layer Sandbox & Fold-Isolated CV]
                                                                ▲               │
                                                                │  (self-repair │ up to 2 retries)
                                                                └─────── [3. Structured LLM Proposer]
```

#### Key Guardrails
1. **Strict Holdout Isolation ([`src/data_splitter.py`](src/data_splitter.py), [`src/data_profiler.py`](src/data_profiler.py))**: Stratified 80/20 split locks `holdout_test.csv` away before profiling or searching begins.
2. **3-Layer Defense-in-Depth Sandbox ([`src/code_sandbox.py`](src/code_sandbox.py))**:
   - **Layer 1 (AST Static Check)**: Import whitelist (`math`, `statistics`, `numpy`, `pandas`), blocks dangerous builtins (`eval`, `open`, `exec`), dunder sandbox escapes (`__subclasses__`), and target-column references.
   - **Layer 2 (Runtime Isolation)**: Restricted `__builtins__`, target column physically stripped before execution, deep-copied inputs, `SIGALRM` timeout protection, and mandatory `fit_transform(train_rows, val_rows)` contract executed **inside every CV fold**.
   - **Layer 3 (Quality & Collinearity Gate)**: Rejects `Inf`, `>95%` missing, zero-variance, and highly collinear (`|r| > 0.98`) features using training-fold statistics only.
3. **Error-Driven Feedback ([`src/error_diagnostics.py`](src/error_diagnostics.py))**: Computes Out-of-Fold Permutation Importance and Hard False Negative / Hard False Positive divergence profiles so the proposer targets real model blind spots.
4. **Statistical Acceptance Gate ([`src/stat_gate.py`](src/stat_gate.py))**: Compares 15 paired fold scores (5-fold × 3 repeats) using minimum practical gain (`>= 0.0005`), **exact one-sided paired Wilcoxon signed-rank test (`p < 0.05`)**, fold win-rate (`>= 70%`), and positive Permutation Importance (`> 0`).
5. **OpenAI-Compatible LLM Proposer ([`src/llm_proposer.py`](src/llm_proposer.py))**: Enforces JSON Schema output (`feature_name`, `hypothesis`, `transform_type`, `python_code`), supports self-repair on syntax/runtime errors, and logs token usage, latency, and estimated USD cost.

### Verified 3-Arm Ablation Results

Evaluated on the synthetic Give Me Some Credit benchmark (`dev.csv`: 1,600 rows; untouched `holdout_test.csv`: 400 rows) under identical 5-fold × 3-repeat CV and candidate stream ([`experiments/run_ablation.py`](experiments/run_ablation.py)):

| Method | +Features | Dev 15-Fold CV AUC | Untouched Holdout Test AUC |
| --- | :---: | :---: | :---: |
| Raw Baseline (10 raw features) | 0 | `0.6230` | `0.6332` |
| Naive Greedy Agent (No Stat Gate) | 4 | **`0.7477`** *(highest on CV)* | `0.7708` |
| **Full Agent (AST + Wilcoxon Stat Gate)** | **2** | `0.7456` | **`0.7862`** *(+0.0154 over Greedy)* |

**Takeaway:** The greedy agent accepted 2 extra statistically insignificant features (`clipped_log_utilization`, `unsecured_credit_lines`), inflating Dev CV (`0.7477`) while hurting generalization on the untouched holdout set (`0.7708`). The statistically gated agent kept only 2 high-signal features (`clean_delinquency_severity`, `log_per_capita_income`) and outperformed greedy on Holdout Test by **+1.54% AUC** (+15.30% over raw baseline).

### Quick Start (Zero External Dependencies)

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

#### Connecting a Real LLM API (DeepSeek / Qwen / OpenAI / Ollama)

Configure credentials via environment variables (never hardcode keys):

```bash
export LLM_BASE_URL="https://api.deepseek.com/v1"
export LLM_API_KEY="your-api-key"
export LLM_MODEL="deepseek-chat"
```

Then pass `OpenAICompatibleProposer(LLMConfig.from_env(), target_col="SeriousDlqin2yrs", ...)` into `FeatureMiningAgent`.

### Repository Layout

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
