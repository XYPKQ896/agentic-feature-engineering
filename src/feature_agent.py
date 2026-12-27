"""Step 4.1: 6-Node Closed-Loop Feature Mining Agent (State Machine + Memory + Self-Repair).

Directly mirrors the 6-node LangGraph architecture:
  [1. Baseline] -> [2. Error Diagnostics] -> [3. Propose / Repair]
                                                      |
                                                      v
  [6. Memory & Convergence] <- [5. Stat Gate] <- [4. Sandbox + 15-Fold CV]
                                  (sandbox errors loop back to [3] up to max_repairs=2)

Swap `DemoDiagnosticProposer` with any real LLM API proposer (Step 4.2) or wrap
the 6 node functions directly into `langgraph.graph.StateGraph(AgentState)`.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Protocol

from error_diagnostics import format_diagnostics_for_llm, run_error_diagnostics
from model_evaluator import CVResult, LogisticBaselineModel, evaluate_cv, load_numeric_csv
from stat_gate import StatGateDecision, evaluate_stat_gate


@dataclass
class FeatureProposal:
    feature_name: str
    hypothesis: str
    transform_type: str  # "row_wise" | "stateful"
    python_code: str


@dataclass
class MemoryEntry:
    round_id: int
    feature_name: str
    hypothesis: str
    outcome: str  # "accepted" | "rejected_sandbox" | "rejected_stat_gate"
    retries_used: int
    mean_gain: float | None = None
    p_value: float | None = None
    win_rate: float | None = None
    perm_importance: float | None = None
    reason: str = ""


@dataclass
class AgentState:
    max_rounds: int = 5
    max_repairs: int = 2
    patience: int = 3
    round_id: int = 0
    consecutive_rejects: int = 0

    baseline_fold_scores: list[float] = field(default_factory=list)
    current_fold_scores: list[float] = field(default_factory=list)
    current_mean_auc: float = 0.0

    accepted_features: list[FeatureProposal] = field(default_factory=list)
    history: list[MemoryEntry] = field(default_factory=list)
    last_diagnostics_text: str = ""

    # Per-round working registers
    current_proposal: FeatureProposal | None = None
    repair_attempts: int = 0
    last_cv_result: CVResult | None = None
    last_gate_decision: StatGateDecision | None = None

    converged: bool = False
    stop_reason: str = ""


class FeatureProposer(Protocol):
    def propose(self, diagnostics_text: str, memory_text: str, round_id: int) -> FeatureProposal | None:
        ...

    def repair(self, proposal: FeatureProposal, error_stage: str, error_msg: str) -> FeatureProposal:
        ...


def format_memory_for_llm(history: list[MemoryEntry]) -> str:
    """Summarize accepted & rejected attempts so the Agent avoids repeating mistakes."""
    if not history:
        return "=== Feature Memory Bank ===\n(empty - first round)"

    lines = ["=== Feature Memory Bank ==="]
    for e in history:
        if e.outcome == "accepted":
            lines.append(
                f"  [Round {e.round_id} ACCEPTED] {e.feature_name}: gain={e.mean_gain:+.4f}, "
                f"p={e.p_value:.4f}, wins={e.win_rate:.0%} | {e.hypothesis}"
            )
        else:
            lines.append(
                f"  [Round {e.round_id} {e.outcome.upper()}] {e.feature_name}: {e.reason}"
            )
    return "\n".join(lines)


class FeatureMiningAgent:
    """6-node closed-loop state machine orchestrating leakage-free feature discovery."""

    def __init__(
        self,
        rows: list[dict[str, float | None]],
        feature_cols: list[str],
        target_col: str,
        proposer: FeatureProposer,
        *,
        n_splits: int = 5,
        n_repeats: int = 3,
        seed: int = 42,
        min_gain: float = 0.0005,
        alpha: float = 0.05,
        min_win_rate: float = 0.70,
        greedy_mode: bool = False,
        model_factory: Any = LogisticBaselineModel,
        verbose: bool = True,
    ) -> None:
        self.rows = rows
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.proposer = proposer
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.seed = seed
        self.min_gain = min_gain
        self.alpha = alpha
        self.min_win_rate = min_win_rate
        self.greedy_mode = greedy_mode
        self.model_factory = model_factory
        self.verbose = verbose

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _accepted_pairs(self, state: AgentState) -> list[tuple[str, str]]:
        return [(f.feature_name, f.python_code) for f in state.accepted_features]

    # --- Node 1: Data & Baseline ---
    def node_1_baseline(self, state: AgentState) -> AgentState:
        base_cv = evaluate_cv(
            self.rows,
            self.feature_cols,
            self.target_col,
            n_splits=self.n_splits,
            n_repeats=self.n_repeats,
            seed=self.seed,
            model_factory=self.model_factory,
        )
        state.baseline_fold_scores = base_cv.fold_scores
        state.current_fold_scores = list(base_cv.fold_scores)
        state.current_mean_auc = base_cv.mean_score
        self._log(
            f"[Node 1: Baseline] {len(base_cv.fold_scores)}-fold ROC-AUC = "
            f"{base_cv.mean_score:.4f} ± {base_cv.std_score:.4f}"
        )
        return state

    # --- Node 2: Error Diagnostics ---
    def node_2_diagnose(self, state: AgentState) -> AgentState:
        diag = run_error_diagnostics(
            self.rows,
            self.feature_cols,
            self.target_col,
            existing_feature_codes=self._accepted_pairs(state),
            n_splits=self.n_splits,
            seed=self.seed,
            model_factory=self.model_factory,
        )
        state.last_diagnostics_text = format_diagnostics_for_llm(diag)
        return state

    # --- Node 3: Propose (or Repair) Feature Hypothesis & Code ---
    def node_3_propose(self, state: AgentState) -> AgentState:
        state.repair_attempts = 0
        state.last_cv_result = None
        state.last_gate_decision = None
        memory_text = format_memory_for_llm(state.history)
        state.current_proposal = self.proposer.propose(
            diagnostics_text=state.last_diagnostics_text,
            memory_text=memory_text,
            round_id=state.round_id,
        )
        return state

    # --- Node 4: AST Safety Sandbox + 15-Fold CV (with Self-Repair loop back to Node 3) ---
    def node_4_sandbox_and_eval(self, state: AgentState) -> AgentState:
        proposal = state.current_proposal
        assert proposal is not None

        while True:
            cv_res = evaluate_cv(
                self.rows,
                self.feature_cols,
                self.target_col,
                existing_feature_codes=self._accepted_pairs(state),
                extra_feature_name=proposal.feature_name,
                extra_feature_code=proposal.python_code,
                n_splits=self.n_splits,
                n_repeats=self.n_repeats,
                seed=self.seed,
                model_factory=self.model_factory,
            )
            state.last_cv_result = cv_res
            if cv_res.ok:
                return state

            # Sandbox / AST / Quality failure: self-repair only for fixable code/syntax/runtime issues
            self._log(
                f"  [Node 4: Sandbox Blocked] stage={cv_res.error_stage} | {cv_res.error}"
            )
            if cv_res.error_stage == "quality" or state.repair_attempts >= state.max_repairs:
                return state

            state.repair_attempts += 1
            self._log(
                f"  [Node 3: Self-Repair {state.repair_attempts}/{state.max_repairs}] "
                f"fixing '{proposal.feature_name}'..."
            )
            proposal = self.proposer.repair(
                proposal,
                error_stage=cv_res.error_stage or "unknown",
                error_msg=cv_res.error or "",
            )
            state.current_proposal = proposal

    # --- Node 5: Statistical Acceptance Gate ---
    def node_5_stat_gate(self, state: AgentState) -> AgentState:
        cv_res = state.last_cv_result
        if cv_res is None or not cv_res.ok:
            state.last_gate_decision = None
            return state

        if self.greedy_mode:
            # Naive greedy ablation: accept whenever mean CV score rises by any positive amount
            decision = evaluate_stat_gate(
                state.current_fold_scores,
                cv_res.fold_scores,
                min_gain=1e-9,
                alpha=1.01,
                min_win_rate=0.0,
                perm_importance=None,
            )
            state.last_gate_decision = decision
            return state

        state.last_gate_decision = evaluate_stat_gate(
            state.current_fold_scores,
            cv_res.fold_scores,
            min_gain=self.min_gain,
            alpha=self.alpha,
            min_win_rate=self.min_win_rate,
            perm_importance=cv_res.candidate_perm_importance,
        )
        return state

    # --- Node 6: Memory Update & Convergence Check ---
    def node_6_update_memory(self, state: AgentState) -> AgentState:
        proposal = state.current_proposal
        cv_res = state.last_cv_result
        gate = state.last_gate_decision
        assert proposal is not None

        if cv_res is None or not cv_res.ok:
            entry = MemoryEntry(
                round_id=state.round_id,
                feature_name=proposal.feature_name,
                hypothesis=proposal.hypothesis,
                outcome="rejected_sandbox",
                retries_used=state.repair_attempts,
                reason=f"[{cv_res.error_stage if cv_res else 'error'}] {cv_res.error if cv_res else ''}",
            )
            state.history.append(entry)
            state.consecutive_rejects += 1
            self._log(f"  [Node 6: REJECTED @ Sandbox] {proposal.feature_name} -> {entry.reason}")
        elif gate is not None and gate.accepted:
            state.accepted_features.append(proposal)
            state.current_fold_scores = list(cv_res.fold_scores)
            state.current_mean_auc = cv_res.mean_score
            state.consecutive_rejects = 0
            entry = MemoryEntry(
                round_id=state.round_id,
                feature_name=proposal.feature_name,
                hypothesis=proposal.hypothesis,
                outcome="accepted",
                retries_used=state.repair_attempts,
                mean_gain=gate.mean_gain,
                p_value=gate.p_value,
                win_rate=gate.win_rate,
                perm_importance=cv_res.candidate_perm_importance,
                reason="Passed sandbox & statistical gate",
            )
            state.history.append(entry)
            self._log(
                f"  [Node 6: ACCEPTED] {proposal.feature_name} | "
                f"AUC={cv_res.mean_score:.4f} ({gate.mean_gain:+.4f}), "
                f"wins={gate.win_count}/{gate.total_folds}, p={gate.p_value:.5f}, "
                f"perm_imp={cv_res.candidate_perm_importance:+.5f}"
            )
        else:
            reasons_str = "; ".join(gate.reasons) if gate else "Stat gate failed"
            entry = MemoryEntry(
                round_id=state.round_id,
                feature_name=proposal.feature_name,
                hypothesis=proposal.hypothesis,
                outcome="rejected_stat_gate",
                retries_used=state.repair_attempts,
                mean_gain=gate.mean_gain if gate else None,
                p_value=gate.p_value if gate else None,
                win_rate=gate.win_rate if gate else None,
                perm_importance=cv_res.candidate_perm_importance,
                reason=reasons_str,
            )
            state.history.append(entry)
            state.consecutive_rejects += 1
            self._log(
                f"  [Node 6: REJECTED @ Stat Gate] {proposal.feature_name} | "
                f"gain={gate.mean_gain:+.4f}, p={gate.p_value:.4f} -> {reasons_str}"
            )

        # Convergence check
        if state.round_id >= state.max_rounds:
            state.converged = True
            state.stop_reason = f"Reached max_rounds ({state.max_rounds})"
        elif state.consecutive_rejects >= state.patience:
            state.converged = True
            state.stop_reason = f"Early stop: {state.consecutive_rejects} consecutive rejections"

        return state

    def run(self, max_rounds: int = 5, patience: int = 3, max_repairs: int = 2) -> AgentState:
        state = AgentState(max_rounds=max_rounds, patience=patience, max_repairs=max_repairs)
        state = self.node_1_baseline(state)

        while not state.converged:
            state.round_id += 1
            self._log(f"\n--- Round {state.round_id}/{state.max_rounds} (current AUC={state.current_mean_auc:.4f}) ---")
            state = self.node_2_diagnose(state)
            state = self.node_3_propose(state)
            if state.current_proposal is None:
                state.converged = True
                state.stop_reason = "Proposer exhausted candidate ideas"
                break
            self._log(
                f"  [Node 3: Proposed] {state.current_proposal.feature_name} "
                f"({state.current_proposal.transform_type}) - {state.current_proposal.hypothesis}"
            )
            state = self.node_4_sandbox_and_eval(state)
            state = self.node_5_stat_gate(state)
            state = self.node_6_update_memory(state)

        self._log(
            f"\n=== Agent Finished: {state.stop_reason} | "
            f"Accepted {len(state.accepted_features)} features | "
            f"AUC {sum(state.baseline_fold_scores)/len(state.baseline_fold_scores):.4f} -> "
            f"{state.current_mean_auc:.4f} ==="
        )
        return state


class DemoDiagnosticProposer:
    """Offline mock proposer exercising all agent paths: accept, self-repair, collinearity reject, stateful fit."""

    def propose(self, diagnostics_text: str, memory_text: str, round_id: int) -> FeatureProposal | None:
        proposals = [
            # Round 1: Clean 96/98 delinquency codes & weight severity
            FeatureProposal(
                feature_name="clean_delinquency_severity",
                hypothesis="清洗 96/98 异常编码并按 1/2/3 加权合成历史违约严重度积分",
                transform_type="row_wise",
                python_code="""
def fit_transform(train_rows, val_rows):
    def _clean(v):
        return 0.0 if (v is None or v >= 90) else float(v)
    def _calc(rs):
        return [
            1.0 * _clean(r["NumberOfTime30-59DaysPastDueNotWorse"])
            + 2.0 * _clean(r["NumberOfTime60-89DaysPastDueNotWorse"])
            + 3.0 * _clean(r["NumberOfTimes90DaysLate"])
            for r in rs
        ]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # Round 2: Intentionally starts with a runtime KeyError typo to prove Self-Repair works!
            FeatureProposal(
                feature_name="clipped_log_utilization",
                hypothesis="针对误报难例中额度使用率极值(2.65)，做 1.5 截断+对数压缩，消除极端值放大效应",
                transform_type="row_wise",
                python_code="""
import math
def fit_transform(train_rows, val_rows):
    def _calc(rs):
        return [math.log1p(min(r["RevolvingUtil_TYPO"], 1.5)) for r in rs]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # Round 3: Linear clone -> should be blocked by Layer 3 Collinearity Gate
            FeatureProposal(
                feature_name="annual_income_linear_clone",
                hypothesis="尝试将月收入乘 12 得到年收入（预期被共线性门控拦截）",
                transform_type="row_wise",
                python_code="""
def fit_transform(train_rows, val_rows):
    def _calc(rs):
        return [None if r["MonthlyIncome"] is None else r["MonthlyIncome"] * 12.0 for r in rs]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # Round 4: Stateful feature (train-only median imputation -> log per-capita income)
            FeatureProposal(
                feature_name="log_per_capita_income",
                hypothesis="用训练集收入中位数填补缺失后计算家庭人均月收入对数，衡量实际还款余力",
                transform_type="stateful",
                python_code="""
import math, statistics
def fit_transform(train_rows, val_rows):
    valid = [r["MonthlyIncome"] for r in train_rows if r["MonthlyIncome"] is not None]
    med = statistics.median(valid) if valid else 5000.0
    def _calc(rs):
        out = []
        for r in rs:
            inc = med if r["MonthlyIncome"] is None else r["MonthlyIncome"]
            deps = 0.0 if r["NumberOfDependents"] is None else r["NumberOfDependents"]
            out.append(math.log1p(max(0.0, inc) / (deps + 1.0)))
        return out
    return _calc(train_rows), _calc(val_rows)
""",
            ),
            # Round 5: Unsecured credit lines count
            FeatureProposal(
                feature_name="unsecured_credit_lines",
                hypothesis="从总信用账户减去房产抵押贷款数，分离高风险无担保多头借贷账户数",
                transform_type="row_wise",
                python_code="""
def fit_transform(train_rows, val_rows):
    def _calc(rs):
        return [
            max(0.0, (r["NumberOfOpenCreditLinesAndLoans"] or 0.0) - (r["NumberRealEstateLoansOrLines"] or 0.0))
            for r in rs
        ]
    return _calc(train_rows), _calc(val_rows)
""",
            ),
        ]
        idx = round_id - 1
        return proposals[idx] if 0 <= idx < len(proposals) else None

    def repair(self, proposal: FeatureProposal, error_stage: str, error_msg: str) -> FeatureProposal:
        # Simulate LLM fixing the column typo reported in the runtime KeyError traceback
        fixed_code = proposal.python_code.replace(
            "RevolvingUtil_TYPO",
            "RevolvingUtilizationOfUnsecuredLines",
        )
        return FeatureProposal(
            feature_name=proposal.feature_name,
            hypothesis=proposal.hypothesis,
            transform_type=proposal.transform_type,
            python_code=fixed_code,
        )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    dev_csv = root / "data" / "splits" / "give_me_some_credit" / "dev.csv"
    rows, feat_cols = load_numeric_csv(dev_csv, target_col="SeriousDlqin2yrs")

    agent = FeatureMiningAgent(
        rows=rows,
        feature_cols=feat_cols,
        target_col="SeriousDlqin2yrs",
        proposer=DemoDiagnosticProposer(),
        model_factory=lambda: LogisticBaselineModel(epochs=50),
    )
    final_state = agent.run(max_rounds=5, patience=3, max_repairs=2)

    out_log = root / "experiments" / "agent_demo_trace.json"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text(
        json.dumps(
            {
                "baseline_auc": round(sum(final_state.baseline_fold_scores) / len(final_state.baseline_fold_scores), 6),
                "final_auc": final_state.current_mean_auc,
                "accepted_features": [f.feature_name for f in final_state.accepted_features],
                "history": [vars(e) for e in final_state.history],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved trace log to: {out_log}")
