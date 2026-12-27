"""Step 1.2: Strict Stratified Holdout Splitter.

Locks away an untouched Holdout Test Set (default 20%) BEFORE any feature
engineering, EDA statistics, or Agent search begins.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import random


def stratified_holdout_split(
    input_csv: Path,
    output_dir: Path,
    target_col: str,
    drop_cols: tuple[str, ...] = ("", "Unnamed: 0"),
    test_ratio: float = 0.2,
    seed: int = 42,
) -> dict:
    """Split raw CSV into dev.csv (80%) and holdout_test.csv (20%) with identical target ratio."""
    with input_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {input_csv}")

        dropped = [c for c in reader.fieldnames if c in drop_cols]
        kept_cols = [c for c in reader.fieldnames if c not in drop_cols]

        if target_col not in kept_cols:
            raise ValueError(f"Target column '{target_col}' not found in {input_csv}")

        # Group row indices by target label so each class is split at the exact same ratio.
        buckets: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
        for row_idx, row in enumerate(reader):
            clean_row = {col: row[col] for col in kept_cols}
            buckets[clean_row[target_col]].append((row_idx, clean_row))

    rng = random.Random(seed)
    dev_items: list[tuple[int, dict[str, str]]] = []
    test_items: list[tuple[int, dict[str, str]]] = []

    for label in sorted(buckets.keys()):
        items = buckets[label]
        rng.shuffle(items)
        n_test = round(len(items) * test_ratio)
        test_items.extend(items[:n_test])
        dev_items.extend(items[n_test:])

    # Shuffle combined rows so positive and negative classes are mixed naturally.
    rng.shuffle(dev_items)
    rng.shuffle(test_items)

    # Sanity check: zero overlap between dev and holdout_test.
    dev_ids = {row_idx for row_idx, _ in dev_items}
    test_ids = {row_idx for row_idx, _ in test_items}
    assert dev_ids.isdisjoint(test_ids), "Data leakage detected: overlapping rows!"

    output_dir.mkdir(parents=True, exist_ok=True)
    dev_path = output_dir / "dev.csv"
    test_path = output_dir / "holdout_test.csv"

    for path, items in [(dev_path, dev_items), (test_path, test_items)]:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=kept_cols)
            writer.writeheader()
            writer.writerows(row for _, row in items)

    def _pos_rate(items: list[tuple[int, dict[str, str]]]) -> float:
        pos = sum(1 for _, r in items if r[target_col] == "1")
        return pos / len(items) if items else 0.0

    meta = {
        "source_file": str(input_csv),
        "target_col": target_col,
        "dropped_cols": dropped,
        "feature_count": len(kept_cols) - 1,
        "test_ratio": test_ratio,
        "seed": seed,
        "total_rows": len(dev_items) + len(test_items),
        "dev_rows": len(dev_items),
        "dev_positive_rate": round(_pos_rate(dev_items), 4),
        "holdout_test_rows": len(test_items),
        "holdout_test_positive_rate": round(_pos_rate(test_items), 4),
        "overlap_rows": len(dev_ids & test_ids),
    }

    meta_path = output_dir / "split_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = stratified_holdout_split(
        input_csv=root / "data" / "raw" / "cs-training.csv",
        output_dir=root / "data" / "splits" / "give_me_some_credit",
        target_col="SeriousDlqin2yrs",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
