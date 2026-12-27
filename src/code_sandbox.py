"""Step 2.1, 2.2 & 2.3: AST Safety Checker + Restricted Sandbox + Quality Gate.

Layer 1 (Static AST): Parses LLM-generated feature code into an AST and blocks
dangerous imports, sandbox-escape builtins, and target-column references BEFORE
any code executes.

Layer 2 (Runtime Sandbox): Executes `fit_transform(train_rows, val_rows)` inside
a restricted namespace with whitelisted builtins, physically stripped target
columns, deep-copied inputs, and wall-clock timeout protection.

Layer 3 (Quality & Collinearity Gate): Rejects Inf, near-empty, constant, or
highly collinear (|r| > 0.98) features strictly using training statistics.
"""

import ast
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import signal
from typing import Any, Iterator


# Whitelist is safer than blacklist: only pure numeric/tabular libraries are allowed.
ALLOWED_IMPORTS: frozenset[str] = frozenset({"math", "statistics", "numpy", "pandas"})

FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
})


@dataclass
class SafetyCheckResult:
    passed: bool
    violations: list[str] = field(default_factory=list)


def check_code_safety(code: str, target_col: str) -> SafetyCheckResult:
    """Statically inspect generated Python code using AST."""
    violations: list[str] = []

    # 1. Syntax check
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return SafetyCheckResult(passed=False, violations=[f"SyntaxError at line {exc.lineno}: {exc.msg}"])

    # 2. Walk every AST node
    for node in ast.walk(tree):
        # 2a. Import whitelist check: `import x`
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    violations.append(f"Forbidden import: '{alias.name}' (allowed: {sorted(ALLOWED_IMPORTS)})")

        # 2b. Import whitelist check: `from x import y`
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in ALLOWED_IMPORTS:
                violations.append(f"Forbidden import-from: '{node.module}' (allowed: {sorted(ALLOWED_IMPORTS)})")

        # 2c. Dangerous builtin calls: eval(), open(), __import__(), ...
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"Forbidden call: '{node.func.id}()'")

        # 2d. Block dunder attributes (sandbox escape like obj.__class__.__subclasses__)
        #     and direct target attribute access (df.SeriousDlqin2yrs)
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                violations.append(f"Forbidden dunder attribute access: '.{node.attr}'")
            if target_col and node.attr == target_col:
                violations.append(f"Target leakage via attribute access: '.{target_col}'")

        # 2e. Block direct target variable reference
        elif isinstance(node, ast.Name):
            if target_col and node.id == target_col:
                violations.append(f"Target leakage via identifier: '{target_col}'")

        # 2f. Block target column name in string literals (e.g. df["SeriousDlqin2yrs"])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if target_col and target_col in node.value:
                violations.append(f"Target leakage via string literal containing '{target_col}'")

    return SafetyCheckResult(passed=len(violations) == 0, violations=violations)


# --- Step 2.2: Restricted Runtime Execution Sandbox ---

def _safe_import(
    name: str,
    globals_: dict[str, Any] | None = None,
    locals_: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    root_mod = name.split(".")[0]
    if root_mod not in ALLOWED_IMPORTS:
        raise ImportError(f"Module '{name}' is not allowed in sandbox")
    return __import__(name, globals_, locals_, fromlist, level)


SAFE_BUILTINS: dict[str, Any] = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}


@dataclass
class ExecutionResult:
    ok: bool
    stage: str  # "ok" | "ast_check" | "runtime" | "contract"
    train_values: list[float | None] = field(default_factory=list)
    val_values: list[float | None] = field(default_factory=list)
    error: str | None = None


@contextmanager
def _timeout_guard(timeout_sec: float) -> Iterator[None]:
    """Abort runaway loops using SIGALRM (Linux/Unix main thread)."""
    def _on_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Sandbox execution timed out after {timeout_sec}s")

    prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev_handler)


def _strip_target_and_copy(rows: list[dict[str, Any]], target_col: str) -> list[dict[str, Any]]:
    """Physically remove target_col and copy each row to prevent in-place mutation."""
    return [{k: v for k, v in row.items() if k != target_col} for row in rows]


def _validate_vector(values: Any, expected_len: int, split_name: str) -> list[float | None]:
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"'{split_name}' output must be a list/tuple, got {type(values).__name__}")
    if len(values) != expected_len:
        raise ValueError(f"'{split_name}' length mismatch: expected {expected_len}, got {len(values)}")

    out: list[float | None] = []
    for idx, val in enumerate(values):
        if val is None:
            out.append(None)
        elif isinstance(val, (int, float)):
            out.append(float(val))
        else:
            raise TypeError(f"'{split_name}[{idx}]' must be numeric or None, got {type(val).__name__}")
    return out


def execute_feature_code(
    code: str,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    target_col: str,
    timeout_sec: float = 3.0,
) -> ExecutionResult:
    """Run LLM feature code through Layer 1 (AST) and Layer 2 (isolated runtime sandbox).

    Generated code MUST define:
        def fit_transform(train_rows, val_rows) -> tuple[list, list]
    Statistics (mean/median/quantiles/groupby) MUST be fitted on train_rows only
    and applied to both train_rows and val_rows.
    """
    # Layer 1: Static AST check
    safety = check_code_safety(code, target_col=target_col)
    if not safety.passed:
        return ExecutionResult(ok=False, stage="ast_check", error="; ".join(safety.violations))

    # Layer 2: Isolated inputs (target physically removed + copied) & restricted namespace
    safe_train = _strip_target_and_copy(train_rows, target_col)
    safe_val = _strip_target_and_copy(val_rows, target_col)
    namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}

    try:
        with _timeout_guard(timeout_sec):
            exec(compile(code, "<llm_feature>", "exec"), namespace, namespace)  # noqa: S102
            fn = namespace.get("fit_transform")
            if not callable(fn):
                return ExecutionResult(
                    ok=False,
                    stage="contract",
                    error="Missing required function: fit_transform(train_rows, val_rows)",
                )
            raw_result = fn(safe_train, safe_val)
    except Exception as exc:
        return ExecutionResult(ok=False, stage="runtime", error=f"{type(exc).__name__}: {exc}")

    # Validate output contract
    if not isinstance(raw_result, tuple) or len(raw_result) != 2:
        return ExecutionResult(
            ok=False,
            stage="contract",
            error="fit_transform must return a 2-tuple: (train_feature_list, val_feature_list)",
        )

    try:
        train_vals = _validate_vector(raw_result[0], len(train_rows), "train")
        val_vals = _validate_vector(raw_result[1], len(val_rows), "val")
    except (TypeError, ValueError) as exc:
        return ExecutionResult(ok=False, stage="contract", error=str(exc))

    return ExecutionResult(ok=True, stage="ok", train_values=train_vals, val_values=val_vals)


# --- Step 2.3: Feature Quality & Collinearity Gate ---

def _is_missing(val: float | None) -> bool:
    return val is None or math.isnan(val)


def _pearson_corr(xs: list[float | None], ys: list[float | None]) -> float | None:
    """Compute Pearson correlation over pairwise non-missing finite values."""
    pairs = [
        (x, y)
        for x, y in zip(xs, ys)
        if not _is_missing(x) and not _is_missing(y) and not math.isinf(x) and not math.isinf(y)
    ]
    if len(pairs) < 3:
        return None

    n = len(pairs)
    mean_x = sum(x for x, _ in pairs) / n
    mean_y = sum(y for _, y in pairs) / n

    cov = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    var_x = sum((x - mean_x) ** 2 for x, _ in pairs)
    var_y = sum((y - mean_y) ** 2 for _, y in pairs)
    denom = math.sqrt(var_x * var_y)
    if denom == 0.0:
        return None
    return cov / denom


@dataclass
class QualityCheckResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    missing_rate: float = 0.0
    max_abs_corr: float = 0.0
    most_correlated_col: str | None = None


def check_feature_quality(
    train_values: list[float | None],
    val_values: list[float | None],
    existing_train_features: dict[str, list[float | None]] | None = None,
    max_missing_rate: float = 0.95,
    max_corr: float = 0.98,
) -> QualityCheckResult:
    """Validate candidate feature quality strictly on train stats (plus Inf check on val)."""
    reasons: list[str] = []

    # 1. Reject Inf in train or val (commonly caused by division by zero)
    has_train_inf = any(v is not None and math.isinf(v) for v in train_values)
    has_val_inf = any(v is not None and math.isinf(v) for v in val_values)
    if has_train_inf or has_val_inf:
        reasons.append("Contains Inf values (possible division by zero)")

    # 2. Missing rate check on train_values (treats None and NaN as missing)
    valid_train = [v for v in train_values if not _is_missing(v) and not math.isinf(v)]
    missing_rate = 1.0 - (len(valid_train) / len(train_values)) if train_values else 1.0
    if missing_rate > max_missing_rate or len(valid_train) < 2:
        reasons.append(f"Too many missing values on train ({missing_rate:.1%} > {max_missing_rate:.0%})")

    # 3. Constant / zero-variance check on train_values
    if len(valid_train) >= 2 and len(set(valid_train)) <= 1:
        reasons.append(f"Constant feature on train (single value: {valid_train[0]})")

    # 4. Collinearity filter against existing training features (|r| > max_corr)
    max_abs_corr = 0.0
    most_corr_col: str | None = None
    if not reasons and existing_train_features:
        for col_name, existing_vals in existing_train_features.items():
            r = _pearson_corr(train_values, existing_vals)
            if r is not None and abs(r) > max_abs_corr:
                max_abs_corr = abs(r)
                most_corr_col = col_name
        if max_abs_corr > max_corr and most_corr_col is not None:
            reasons.append(
                f"Redundant with existing feature '{most_corr_col}' (|r|={max_abs_corr:.4f} > {max_corr})"
            )

    return QualityCheckResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        missing_rate=round(missing_rate, 4),
        max_abs_corr=round(max_abs_corr, 4),
        most_correlated_col=most_corr_col,
    )


def run_sandbox_pipeline(
    code: str,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    target_col: str,
    timeout_sec: float = 3.0,
    max_missing_rate: float = 0.95,
    max_corr: float = 0.98,
) -> ExecutionResult:
    """Full Phase 2 guardrail: Layer 1 (AST) -> Layer 2 (Sandbox Exec) -> Layer 3 (Quality Gate)."""
    exec_res = execute_feature_code(
        code=code,
        train_rows=train_rows,
        val_rows=val_rows,
        target_col=target_col,
        timeout_sec=timeout_sec,
    )
    if not exec_res.ok:
        return exec_res

    existing_cols: dict[str, list[float | None]] = {}
    if train_rows:
        for col in train_rows[0]:
            if col == target_col:
                continue
            vals: list[float | None] = []
            numeric_ok = True
            for r in train_rows:
                v = r.get(col)
                if v is None:
                    vals.append(None)
                elif isinstance(v, (int, float)):
                    vals.append(float(v))
                else:
                    numeric_ok = False
                    break
            if numeric_ok:
                existing_cols[col] = vals

    qual = check_feature_quality(
        train_values=exec_res.train_values,
        val_values=exec_res.val_values,
        existing_train_features=existing_cols,
        max_missing_rate=max_missing_rate,
        max_corr=max_corr,
    )
    if not qual.passed:
        return ExecutionResult(ok=False, stage="quality", error="; ".join(qual.reasons))

    return exec_res


