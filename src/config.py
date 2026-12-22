"""Centralized configuration for Customer Churn Intelligence.

All paths, random seeds, model thresholds, risk segmentation tiers,
and revenue-at-risk assumptions are defined here and can be overridden
via environment variables (see .env.example).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


ROOT_DIR = Path(__file__).resolve().parent.parent


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw


@dataclass(frozen=True)
class RiskThresholds:
    """Configurable churn probability thresholds for risk segmentation."""

    low_max: float = field(default_factory=lambda: _env_float("RISK_LOW_MAX", 0.30))
    medium_max: float = field(default_factory=lambda: _env_float("RISK_MEDIUM_MAX", 0.55))
    high_max: float = field(default_factory=lambda: _env_float("RISK_HIGH_MAX", 0.75))

    def __post_init__(self) -> None:
        if not (0.0 < self.low_max < self.medium_max < self.high_max < 1.0):
            raise ValueError(
                "Risk thresholds must satisfy 0 < low_max < medium_max < high_max < 1."
            )

    def classify(self, probability: float) -> str:
        if probability < self.low_max:
            return "Low"
        if probability < self.medium_max:
            return "Medium"
        if probability < self.high_max:
            return "High"
        return "Critical"


@dataclass(frozen=True)
class BusinessAssumptions:
    """Documented assumptions used for revenue-at-risk & CLTV estimation."""

    expected_horizon_months: int = field(
        default_factory=lambda: _env_int("REVENUE_HORIZON_MONTHS", 12)
    )
    retention_discount_rate: float = field(
        default_factory=lambda: _env_float("RETENTION_DISCOUNT_RATE", 0.10)
    )
    estimated_gross_margin: float = field(
        default_factory=lambda: _env_float("ESTIMATED_GROSS_MARGIN", 0.70)
    )
    survival_cutoff_probability: float = field(
        default_factory=lambda: _env_float("SURVIVAL_CUTOFF_PROB", 0.10)
    )
    default_retention_cost: float = field(
        default_factory=lambda: _env_float("DEFAULT_RETENTION_COST", 35.0)
    )


@dataclass(frozen=True)
class AppConfig:
    """Application paths and ML pipeline configuration."""

    root_dir: Path = ROOT_DIR
    data_dir: Path = ROOT_DIR / "data"
    sample_data_path: Path = ROOT_DIR / "data" / "sample" / "telco_churn_sample.csv"
    real_data_path: Path = Path(
        _env_str("DATA_PATH", str(ROOT_DIR / "data" / "Telco-Customer-Churn.csv"))
    )
    artifacts_dir: Path = Path(
        _env_str("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts"))
    )
    reports_dir: Path = ROOT_DIR / "reports"

    random_seed: int = field(default_factory=lambda: _env_int("RANDOM_SEED", 42))
    test_size: float = field(default_factory=lambda: _env_float("TEST_SIZE", 0.20))
    cv_folds: int = field(default_factory=lambda: _env_int("CV_FOLDS", 5))
    decision_threshold: float = field(
        default_factory=lambda: _env_float("DECISION_THRESHOLD", 0.50)
    )
    model_version: str = field(
        default_factory=lambda: _env_str("MODEL_VERSION", "2.0.0")
    )
    api_url: str = field(
        default_factory=lambda: _env_str("API_URL", "http://localhost:8000")
    )
    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO"))

    risk_thresholds: RiskThresholds = field(default_factory=RiskThresholds)
    business: BusinessAssumptions = field(default_factory=BusinessAssumptions)

    def resolve_dataset_path(self) -> Path:
        """Prefer real dataset if present locally, otherwise use sample dataset."""
        if self.real_data_path.exists():
            return self.real_data_path
        return self.sample_data_path


# Canonical raw column schema for IBM Telco Customer Churn format
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

RAW_NUMERIC_COLUMNS: List[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_BINARY_INT_COLUMNS: List[str] = ["SeniorCitizen"]
RAW_CATEGORICAL_COLUMNS: List[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

REQUIRED_INPUT_COLUMNS: List[str] = (
    RAW_BINARY_INT_COLUMNS + RAW_NUMERIC_COLUMNS + RAW_CATEGORICAL_COLUMNS
)

ALLOWED_CATEGORY_VALUES: Dict[str, List[str]] = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


def get_config() -> AppConfig:
    """Return a fresh AppConfig reading current environment variables."""
    return AppConfig()
