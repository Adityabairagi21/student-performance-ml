"""
Data loading, cleaning and input validation.

Every function here is deterministic and does NOT learn anything from the
data (no means, no scalers). Learned preprocessing lives inside the sklearn
Pipeline in train_model.py so it is fitted on training data only, which is
what prevents data leakage.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    VALID_RANGES,
    YES_NO,
)


def load_raw_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the UCI CSV file (semicolon separated) and check its columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download 'student-por.csv' from "
            "https://archive.ics.uci.edu/dataset/320/student+performance "
            "and place it in the data/ folder."
        )

    df = pd.read_csv(path, sep=";")

    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")
    return df


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean the raw data and return (clean_df, report).

    Steps
    1. Strip whitespace / lower-case the yes-no text columns.
    2. Force numeric columns to numbers (bad values become NaN).
    3. Count missing values. Rows with a missing TARGET are dropped (we cannot
       learn from them). Missing FEATURE values are left in place - the
       pipeline's SimpleImputer fills them using training-set statistics only.
    4. Remove exact duplicate rows.
    5. Remove out-of-range values (set to NaN so the imputer handles them).
    6. Remove students whose final grade G3 is 0. In this dataset every such
       student also has 0 absences recorded, and several have G2 = 0: they did
       not sit the final evaluation (dropped out). That is a different
       question ("will the student drop out?") from "what mark will they
       get?", so they are excluded from this regression task.
    """
    df = df.copy()
    report = {"rows_raw": int(len(df))}

    # 1. Tidy text columns
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip().str.lower()
        df.loc[~df[col].isin(YES_NO), col] = pd.NA

    # 2. Numeric conversion
    for col in NUMERIC_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Missing values
    report["missing_values_per_column"] = {
        k: int(v) for k, v in df[FEATURES + [TARGET]].isna().sum().items() if v > 0
    }
    report["total_missing_values"] = int(df[FEATURES + [TARGET]].isna().sum().sum())
    before = len(df)
    df = df.dropna(subset=[TARGET])
    report["rows_dropped_missing_target"] = before - len(df)

    # 4. Duplicates
    before = len(df)
    df = df.drop_duplicates()
    report["duplicate_rows_removed"] = before - len(df)

    # 5. Out-of-range feature values -> NaN (imputed later)
    out_of_range = 0
    for col, (low, high) in VALID_RANGES.items():
        bad = ~df[col].between(low, high) & df[col].notna()
        out_of_range += int(bad.sum())
        df.loc[bad, col] = pd.NA
    report["out_of_range_values_set_to_missing"] = out_of_range

    # 6. Students who did not sit the final exam
    zero_mask = df[TARGET] == 0
    report["rows_removed_g3_zero"] = int(zero_mask.sum())
    df = df[~zero_mask]

    df = df.reset_index(drop=True)
    report["rows_clean"] = int(len(df))
    return df, report


def load_clean_data(path: Path | str = DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Convenience wrapper: load + clean in one call."""
    return clean_data(load_raw_data(path))


def validate_inputs(values: dict) -> list[str]:
    """
    Check a single student's inputs (e.g. from the web form).
    Returns a list of human-readable error messages (empty list = valid).
    """
    errors = []
    for col in FEATURES:
        if col not in values or values[col] is None or values[col] == "":
            errors.append(f"'{col}' is required.")

    for col, (low, high) in VALID_RANGES.items():
        if col in values and values[col] not in (None, ""):
            try:
                v = float(values[col])
            except (TypeError, ValueError):
                errors.append(f"'{col}' must be a number.")
                continue
            if not low <= v <= high:
                errors.append(f"'{col}' must be between {low} and {high} (got {v:g}).")
            elif v != int(v):  # every numeric field in this dataset is a whole number
                errors.append(f"'{col}' must be a whole number.")

    for col in CATEGORICAL_FEATURES:
        if col in values and values[col] not in YES_NO:
            errors.append(f"'{col}' must be 'yes' or 'no'.")
    return errors
