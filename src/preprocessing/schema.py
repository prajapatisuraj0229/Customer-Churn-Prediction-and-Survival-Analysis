"""Schema validation, data type enforcement, and data quality auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_CATEGORY_VALUES,
    ID_COLUMN,
    RAW_BINARY_INT_COLUMNS,
    RAW_CATEGORICAL_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
    TARGET_COLUMN,
)


@dataclass
class ValidationReport:
    """Structured report produced by schema & quality validation."""

    is_valid: bool
    row_count: int
    column_count: int
    duplicate_rows: int = 0
    duplicate_ids: int = 0
    missing_values: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_ids": self.duplicate_ids,
            "missing_values": self.missing_values,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw telecom churn DataFrame safely without fitting on test data.

    Operations:
    - Strip leading/trailing whitespace from object columns.
    - Convert blank strings in TotalCharges to NaN, then coerce numeric columns.
    - Normalize SeniorCitizen to numeric 0/1 where possible.
    - Fill missing TotalCharges only using deterministic domain rule
      (MonthlyCharges * tenure when tenure == 0), leaving other NaNs for the
      fitted sklearn SimpleImputer to prevent train/test leakage.
    """
    cleaned = df.copy()

    # Strip whitespace in string columns
    for col in cleaned.select_dtypes(include=["object"]).columns:
        cleaned[col] = cleaned[col].apply(
            lambda x: x.strip() if isinstance(x, str) else x
        )
        cleaned[col] = cleaned[col].replace({"": np.nan, " ": np.nan})

    # Coerce numeric columns
    for col in RAW_NUMERIC_COLUMNS + RAW_BINARY_INT_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Deterministic domain fix: brand-new customers with tenure == 0 have TotalCharges = 0
    if "TotalCharges" in cleaned.columns and "tenure" in cleaned.columns:
        zero_tenure_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
        cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    return cleaned


def encode_target(series: pd.Series) -> pd.Series:
    """Convert target Churn column (Yes/No or 1/0) to integer 0/1 series."""
    mapping = {"Yes": 1, "No": 0, "yes": 1, "no": 0, "1": 1, "0": 0, 1: 1, 0: 0}
    mapped = series.map(mapping)
    if mapped.isna().any():
        bad = series[mapped.isna()].unique().tolist()[:5]
        raise ValueError(f"Unrecognized target values in '{TARGET_COLUMN}': {bad}")
    return mapped.astype(int)


def validate_dataset(
    df: pd.DataFrame,
    require_target: bool = True,
    strict_categories: bool = True,
) -> ValidationReport:
    """Validate dataset schema, types, duplicates, ranges, and allowed categories."""
    errors: List[str] = []
    warnings: List[str] = []

    if df.empty:
        return ValidationReport(
            is_valid=False,
            row_count=0,
            column_count=len(df.columns),
            errors=["Dataset is empty."],
        )

    expected = list(REQUIRED_INPUT_COLUMNS)
    if require_target:
        expected.append(TARGET_COLUMN)

    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    dup_rows = int(df.duplicated().sum())
    if dup_rows > 0:
        warnings.append(f"Detected {dup_rows} exact duplicate row(s).")

    dup_ids = 0
    if ID_COLUMN in df.columns:
        dup_ids = int(df[ID_COLUMN].duplicated().sum())
        if dup_ids > 0:
            warnings.append(f"Detected {dup_ids} duplicate '{ID_COLUMN}' value(s).")

    cleaned = clean_raw_dataframe(df)
    missing_values = {
        col: int(cnt)
        for col, cnt in cleaned.isna().sum().items()
        if int(cnt) > 0
    }
    if missing_values:
        warnings.append(f"Missing values detected: {missing_values}")

    # Numeric range checks
    if "tenure" in cleaned.columns:
        neg_tenure = int((cleaned["tenure"].dropna() < 0).sum())
        if neg_tenure > 0:
            errors.append(f"'tenure' contains {neg_tenure} negative value(s).")

    if "MonthlyCharges" in cleaned.columns:
        bad_mc = int((cleaned["MonthlyCharges"].dropna() < 0).sum())
        if bad_mc > 0:
            errors.append(f"'MonthlyCharges' contains {bad_mc} negative value(s).")

    if "TotalCharges" in cleaned.columns:
        bad_tc = int((cleaned["TotalCharges"].dropna() < 0).sum())
        if bad_tc > 0:
            errors.append(f"'TotalCharges' contains {bad_tc} negative value(s).")

    if "SeniorCitizen" in cleaned.columns:
        valid_sc = cleaned["SeniorCitizen"].dropna().isin([0, 1])
        if not valid_sc.all():
            errors.append("'SeniorCitizen' must contain only 0 or 1.")

    # Categorical domain checks
    for col in RAW_CATEGORICAL_COLUMNS:
        if col in cleaned.columns:
            allowed = set(ALLOWED_CATEGORY_VALUES[col])
            observed = set(cleaned[col].dropna().astype(str).unique())
            unexpected = sorted(observed - allowed)
            if unexpected:
                msg = f"Column '{col}' has unexpected values: {unexpected}"
                if strict_categories:
                    errors.append(msg)
                else:
                    warnings.append(msg)

    # Target check
    if require_target and TARGET_COLUMN in cleaned.columns:
        try:
            y = encode_target(cleaned[TARGET_COLUMN])
            if y.nunique() < 2:
                errors.append(f"Target '{TARGET_COLUMN}' must contain at least 2 classes.")
        except ValueError as exc:
            errors.append(str(exc))

    return ValidationReport(
        is_valid=len(errors) == 0,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        duplicate_rows=dup_rows,
        duplicate_ids=dup_ids,
        missing_values=missing_values,
        errors=errors,
        warnings=warnings,
    )


def deduplicate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows and duplicate customerIDs (keeping first)."""
    out = df.drop_duplicates().reset_index(drop=True)
    if ID_COLUMN in out.columns:
        out = out.drop_duplicates(subset=[ID_COLUMN], keep="first").reset_index(drop=True)
    return out
