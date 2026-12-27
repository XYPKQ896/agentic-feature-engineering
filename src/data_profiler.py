"""Step 1.3: Leakage-Free Data Profiler (runs ONLY on dev.csv).

Summarizes each feature's missingness, quantiles, zero-inflation, and tail
anomalies into a compact JSON report that the LLM Agent can read later.
"""

import csv
import json
from pathlib import Path


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Compute linear-interpolated percentile (q in [0, 1]) on a non-empty sorted list."""
    idx = (len(sorted_vals) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def profile_dev_csv(dev_csv: Path, target_col: str, output_json: Path | None = None) -> dict:
    """Profile numeric features strictly on dev.csv (never touches holdout_test.csv)."""
    if "test" in dev_csv.name.lower():
        raise ValueError(f"Refusing to profile a test split: {dev_csv.name}")

    with dev_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {dev_csv}")
        feature_cols = [c for c in reader.fieldnames if c != target_col]
        rows = list(reader)

    n_rows = len(rows)
    pos_count = sum(1 for r in rows if r[target_col] == "1")

    features_report: dict[str, dict] = {}
    for col in feature_cols:
        vals: list[float] = []
        n_missing = 0
        for r in rows:
            raw = r[col].strip()
            if raw == "":
                n_missing += 1
            else:
                vals.append(float(raw))

        vals.sort()
        n_valid = len(vals)
        missing_rate = n_missing / n_rows if n_rows else 0.0
        zero_rate = sum(1 for v in vals if v == 0.0) / n_valid if n_valid else 0.0

        min_v = vals[0] if n_valid else None
        p50 = _percentile(vals, 0.50) if n_valid else None
        p95 = _percentile(vals, 0.95) if n_valid else None
        max_v = vals[-1] if n_valid else None

        # Generic, dataset-agnostic diagnostic flags to guide downstream feature engineering
        flags: list[str] = []
        if missing_rate >= 0.05:
            flags.append("high_missing")
        if zero_rate >= 0.50:
            flags.append("zero_inflated")
        if p50 is not None and p95 is not None and p50 > 0 and p95 > 10 * p50:
            flags.append("extreme_right_skew")
        if p95 is not None and max_v is not None and p95 > 0 and max_v > 5 * p95:
            flags.append("heavy_tail_outliers")
        elif p95 == 0 and max_v is not None and max_v > 10:
            flags.append("extreme_positive_spike")

        features_report[col] = {
            "missing_rate": round(missing_rate, 4),
            "zero_rate": round(zero_rate, 4),
            "n_unique": len(set(vals)),
            "min": round(min_v, 4) if min_v is not None else None,
            "median": round(p50, 4) if p50 is not None else None,
            "p95": round(p95, 4) if p95 is not None else None,
            "max": round(max_v, 4) if max_v is not None else None,
            "flags": flags,
        }

    report = {
        "source_file": str(dev_csv),
        "n_rows": n_rows,
        "target_col": target_col,
        "positive_rate": round(pos_count / n_rows, 4) if n_rows else 0.0,
        "features": features_report,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def print_summary(report: dict) -> None:
    print(f"Profiled: {report['source_file']} ({report['n_rows']} rows, pos_rate={report['positive_rate']:.2%})\n")
    header = f"{'Feature':<38} {'Miss%':>6} {'Zero%':>6} {'Min':>7} {'Med':>8} {'P95':>9} {'Max':>9}  Flags"
    print(header)
    print("-" * len(header) + "-" * 25)
    for col, s in report["features"].items():
        flags_str = ", ".join(s["flags"]) if s["flags"] else "-"
        print(
            f"{col:<38} {s['missing_rate']*100:>5.1f}% {s['zero_rate']*100:>5.1f}% "
            f"{s['min']:>7.2f} {s['median']:>8.2f} {s['p95']:>9.2f} {s['max']:>9.2f}  {flags_str}"
        )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    split_dir = root / "data" / "splits" / "give_me_some_credit"
    res = profile_dev_csv(
        dev_csv=split_dir / "dev.csv",
        target_col="SeriousDlqin2yrs",
        output_json=split_dir / "dev_profile.json",
    )
    print_summary(res)
