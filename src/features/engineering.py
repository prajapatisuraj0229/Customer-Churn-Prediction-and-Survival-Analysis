"""Stateless, leakage-free domain feature engineering transformer.

All derived features depend exclusively on a single customer row and never
peek at target values or cross-row statistics.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


SERVICE_COLUMNS: List[str] = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ENGINEERED_NUMERIC_COLUMNS: List[str] = [
    "avg_monthly_spend",
    "charge_delta",
    "num_addon_services",
    "has_support_or_security",
    "is_high_value_month_to_month",
]

ENGINEERED_CATEGORICAL_COLUMNS: List[str] = [
    "tenure_group",
]


def _tenure_bucket(t: float) -> str:
    if pd.isna(t):
        return "0-12"
    if t <= 12:
        return "0-12"
    if t <= 24:
        return "13-24"
    if t <= 48:
        return "25-48"
    if t <= 60:
        return "49-60"
    return "61+"


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-meaningful telecom churn features without data leakage."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TelcoFeatureEngineer":
        # Stateless row-wise feature engineering
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        tenure = pd.to_numeric(df["tenure"], errors="coerce")
        monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        total = pd.to_numeric(df["TotalCharges"], errors="coerce")

        # Average historical monthly spend (avoids divide-by-zero for tenure == 0)
        safe_tenure = tenure.replace(0, np.nan)
        avg_spend = total / safe_tenure
        df["avg_monthly_spend"] = avg_spend.fillna(monthly)

        # Difference between current monthly charge and historical average spend
        df["charge_delta"] = monthly - df["avg_monthly_spend"]

        # Count of optional add-on services subscribed
        service_count = np.zeros(len(df), dtype=float)
        for col in SERVICE_COLUMNS:
            if col in df.columns:
                service_count += (df[col].astype(str) == "Yes").astype(float).to_numpy()
        df["num_addon_services"] = service_count

        # Protective service indicator (TechSupport or OnlineSecurity)
        has_tech = (
            (df["TechSupport"].astype(str) == "Yes")
            if "TechSupport" in df.columns
            else pd.Series(False, index=df.index)
        )
        has_sec = (
            (df["OnlineSecurity"].astype(str) == "Yes")
            if "OnlineSecurity" in df.columns
            else pd.Series(False, index=df.index)
        )
        df["has_support_or_security"] = (has_tech | has_sec).astype(float)

        # High-value month-to-month interaction flag (monthly >= $70)
        is_mtm = (
            (df["Contract"].astype(str) == "Month-to-month")
            if "Contract" in df.columns
            else pd.Series(False, index=df.index)
        )
        df["is_high_value_month_to_month"] = (is_mtm & (monthly >= 70.0)).astype(float)

        # Tenure cohort bucket matching upstream EDA groupings
        df["tenure_group"] = tenure.apply(_tenure_bucket)

        return df

    def get_feature_names_out(self, input_features=None):
        return np.array(
            list(input_features or [])
            + ENGINEERED_NUMERIC_COLUMNS
            + ENGINEERED_CATEGORICAL_COLUMNS
        )
