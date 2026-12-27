"""Generate a lightweight synthetic sample CSV matching Kaggle Give Me Some Credit schema.

Used for local/cloud development until the real Kaggle cs-training.csv is placed
at data/raw/cs-training.csv.
"""

import csv
import math
import random
from pathlib import Path


HEADERS = [
    "",  # Kaggle cs-training.csv has an unnamed leading index column ("Unnamed: 0" in pandas)
    "SeriousDlqin2yrs",
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def generate_sample_csv(output_path: Path, n_rows: int = 2000, seed: int = 42) -> None:
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADERS)

        for idx in range(1, n_rows + 1):
            # Age with rare 0 anomaly
            age = 0 if rng.random() < 0.002 else int(max(21, min(88, rng.gauss(52, 14))))

            # Credit utilization (mostly 0..1, occasional >1 over-limit / outlier)
            if rng.random() < 0.02:
                util = round(rng.uniform(1.05, 3.5), 6)
            else:
                util = round(min(1.0, max(0.0, rng.betavariate(0.8, 2.5))), 6)

            # Monthly income (~20% missing) and dependents (~2.5% missing)
            income_missing = rng.random() < 0.20
            income_val = None if income_missing else round(max(500.0, rng.lognormvariate(8.6, 0.55)), 2)

            dep_missing = rng.random() < 0.025
            dependents = None if dep_missing else rng.choices([0, 1, 2, 3, 4], weights=[58, 18, 13, 7, 4])[0]

            # DebtRatio: ratio when income present, absolute debt amount when income missing
            if income_missing:
                debt_ratio = round(rng.uniform(200.0, 4500.0), 6)
            else:
                debt_ratio = round(max(0.0, rng.lognormvariate(-1.1, 0.7)), 6)

            # Credit lines & real estate loans
            real_estate = rng.choices([0, 1, 2, 3, 4], weights=[38, 36, 18, 6, 2])[0]
            open_lines = max(real_estate, int(max(0, round(rng.gauss(8.5, 4.5)))))

            # Past due counts with rare 96 / 98 sentinel codes
            if rng.random() < 0.005:
                code = rng.choice([96, 98])
                d30, d60, d90 = code, code, code
                eff_d30, eff_d60, eff_d90 = 0, 0, 1
            else:
                d30 = rng.choices([0, 1, 2, 3, 4], weights=[84, 10, 3.5, 1.5, 1.0])[0]
                d60 = rng.choices([0, 1, 2, 3], weights=[94, 4, 1.5, 0.5])[0]
                d90 = rng.choices([0, 1, 2, 3], weights=[95, 3.2, 1.2, 0.6])[0]
                eff_d30, eff_d60, eff_d90 = d30, d60, d90

            # Latent default risk driven by meaningful financial interactions
            per_capita_income = (income_val if income_val is not None else 4500.0) / ((dependents or 0) + 1)
            unsecured_lines = max(0, open_lines - real_estate)
            logit = (
                -3.75
                + 1.65 * min(util, 1.5)
                + 0.45 * eff_d30
                + 0.85 * eff_d60
                + 1.35 * eff_d90
                + 0.35 * min(debt_ratio if not income_missing else 0.4, 2.0)
                - 0.015 * (age if age > 0 else 50)
                - 0.25 * math.log1p(per_capita_income / 1000.0)
                + 0.04 * unsecured_lines
            )
            target = 1 if rng.random() < _sigmoid(logit) else 0

            writer.writerow([
                idx,
                target,
                util,
                age,
                d30,
                debt_ratio,
                "" if income_val is None else income_val,
                open_lines,
                d90,
                real_estate,
                d60,
                "" if dependents is None else dependents,
            ])


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "raw" / "cs-training.csv"
    generate_sample_csv(out)
    print(f"Generated sample dataset at: {out}")
