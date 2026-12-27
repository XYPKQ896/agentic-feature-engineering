"""Step 3.1: Statistical Acceptance Gate (Anti-Overfitting / Anti-p-hacking).

Prevents validation-set overfitting across multi-round feature search by
evaluating paired fold-level score vectors (e.g., 5-fold x 3 repeats = 15 folds)
using:
  1. Minimum mean improvement threshold
  2. One-sided paired Wilcoxon signed-rank test (exact DP for n <= 25)
  3. Fold win-rate gate (e.g., at least 70% of folds must improve)
  4. Optional Permutation Importance > 0 check
"""

from dataclasses import dataclass, field
import math


def _average_ranks(abs_values: list[float]) -> list[float]:
    """Assign 1-based ranks with average-rank tie handling."""
    indexed = sorted(enumerate(abs_values), key=lambda pair: pair[1])
    ranks = [0.0] * len(abs_values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def wilcoxon_greater_pvalue(diffs: list[float]) -> tuple[float, float]:
    """One-sided paired Wilcoxon signed-rank test for H1: median(diffs) > 0.

    Returns (w_plus, p_value). Exact zeros are dropped (standard Wilcoxon convention).
    Uses exact subset-sum DP when non-zero count <= 25, and normal approximation otherwise.
    """
    nz = [d for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return 0.0, 1.0

    ranks = _average_ranks([abs(d) for d in nz])
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)

    if n <= 25:
        # Every average rank of consecutive integers is a multiple of 0.5,
        # so 2 * rank is always an exact integer.
        two_ranks = [int(round(2.0 * r)) for r in ranks]
        two_w_plus = int(round(2.0 * w_plus))

        dp: dict[int, int] = {0: 1}
        for tr in two_ranks:
            nxt = dict(dp)
            for s, cnt in dp.items():
                nxt[s + tr] = nxt.get(s + tr, 0) + cnt
            dp = nxt

        ge_count = sum(cnt for s, cnt in dp.items() if s >= two_w_plus)
        return w_plus, ge_count / (2**n)

    # Normal approximation for large n > 25 (with tie variance adjustment + continuity correction)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0

    # Tie correction: subtract sum(t^3 - t) / 48
    counts: dict[float, int] = {}
    for d in nz:
        a = abs(d)
        counts[a] = counts.get(a, 0) + 1
    tie_adj = sum(t**3 - t for t in counts.values() if t > 1) / 48.0
    var_w = max(1e-12, var_w - tie_adj)

    z = (w_plus - mean_w - 0.5) / math.sqrt(var_w)
    p_value = 0.5 * math.erfc(z / math.sqrt(2.0))
    return w_plus, p_value


@dataclass
class StatGateDecision:
    accepted: bool
    mean_gain: float
    win_count: int
    total_folds: int
    win_rate: float
    w_plus: float
    p_value: float
    reasons: list[str] = field(default_factory=list)


def evaluate_stat_gate(
    baseline_scores: list[float],
    candidate_scores: list[float],
    *,
    higher_is_better: bool = True,
    min_gain: float = 0.0005,
    alpha: float = 0.05,
    min_win_rate: float = 0.70,
    perm_importance: float | None = None,
) -> StatGateDecision:
    """Decide whether a candidate feature statistically improves CV over baseline."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError(
            f"Score vector length mismatch: {len(baseline_scores)} vs {len(candidate_scores)}"
        )
    if len(baseline_scores) < 5:
        raise ValueError(f"Need at least 5 paired folds for statistical gating, got {len(baseline_scores)}")

    sign = 1.0 if higher_is_better else -1.0
    diffs = [sign * (c - b) for b, c in zip(baseline_scores, candidate_scores)]

    n_folds = len(diffs)
    mean_gain = sum(diffs) / n_folds
    win_count = sum(1 for d in diffs if d > 0.0)
    win_rate = win_count / n_folds
    w_plus, p_value = wilcoxon_greater_pvalue(diffs)

    reasons: list[str] = []
    if mean_gain < min_gain:
        reasons.append(f"Mean gain too small ({mean_gain:+.6f} < {min_gain:.6f})")
    if p_value >= alpha:
        reasons.append(f"Not statistically significant (Wilcoxon p={p_value:.4f} >= {alpha})")
    if win_rate < min_win_rate:
        reasons.append(
            f"Low fold win rate ({win_count}/{n_folds} = {win_rate:.1%} < {min_win_rate:.0%})"
        )
    if perm_importance is not None and perm_importance <= 0.0:
        reasons.append(f"Non-positive permutation importance ({perm_importance:.6f} <= 0)")

    return StatGateDecision(
        accepted=len(reasons) == 0,
        mean_gain=round(mean_gain, 6),
        win_count=win_count,
        total_folds=n_folds,
        win_rate=round(win_rate, 4),
        w_plus=round(w_plus, 2),
        p_value=round(p_value, 6),
        reasons=reasons,
    )
