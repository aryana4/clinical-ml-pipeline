"""Data validation: checks that run before any model sees the data.

Each check returns a list of problems (empty = passed), so a run can report
everything that is wrong at once instead of failing on the first issue.
"""

from __future__ import annotations

import pandas as pd

EXPECTED_MEASUREMENTS = 30  # 10 features x (mean, se, worst)


def check_validity(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    feature_cols = [c for c in df.columns if c not in ("patient_id", "malignant", "n_measurements")]

    if df["patient_id"].duplicated().any():
        problems.append(f"{df['patient_id'].duplicated().sum()} duplicated patient_id values")

    bad_labels = ~df["malignant"].isin([0, 1])
    if bad_labels.any():
        problems.append(f"{bad_labels.sum()} rows with a label other than 0/1")

    incomplete = df["n_measurements"] != EXPECTED_MEASUREMENTS
    if incomplete.any():
        problems.append(f"{incomplete.sum()} patients without exactly {EXPECTED_MEASUREMENTS} measurements")

    missing = df[feature_cols].isna().sum()
    for col, n in missing[missing > 0].items():
        problems.append(f"{col}: {n} missing values")

    # Every measurement here is a size, shape or texture value: none can be negative.
    negative = (df[feature_cols] < 0).sum()
    for col, n in negative[negative > 0].items():
        problems.append(f"{col}: {n} negative values")

    # A 'worst' value is the largest of three readings, so it can never be below the mean.
    for col in feature_cols:
        if col.endswith("_mean"):
            worst = col.replace("_mean", "_worst")
            below = (df[worst] < df[col] - 1e-9).sum()
            if below:
                problems.append(f"{worst} is below {col} for {below} patients")

    return problems
