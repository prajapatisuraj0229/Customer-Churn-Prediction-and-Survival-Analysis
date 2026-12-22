"""Reusable Scikit-learn preprocessing pipeline, ColumnTransformer,
stratified splitting, and class imbalance analysis.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ID_COLUMN,
    RAW_BINARY_INT_COLUMNS,
    RAW_CATEGORICAL_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
    TARGET_COLUMN,
)
from src.features.engineering import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    TelcoFeatureEngineer,
)
from src.preprocessing.schema import (
    clean_raw_dataframe,
    deduplicate_dataframe,
    encode_target,
    validate_dataset,
)


def get_feature_groups() -> Tuple[List[str], List[str], List[str]]:
    """Return numeric, binary, and categorical feature names after engineering."""
    numeric_cols = RAW_NUMERIC_COLUMNS + ENGINEERED_NUMERIC_COLUMNS
    binary_cols = list(RAW_BINARY_INT_COLUMNS)
    categorical_cols = RAW_CATEGORICAL_COLUMNS + ENGINEERED_CATEGORICAL_COLUMNS
    return numeric_cols, binary_cols, categorical_cols


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Build a leakage-free sklearn Pipeline + ColumnTransformer.

    All imputers, scalers, and encoders are fit strictly on training folds.
    """
    numeric_cols, binary_cols, categorical_cols = get_feature_groups()

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=num_steps)

    binary_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop="if_binary",
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("bin", binary_pipeline, binary_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", TelcoFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def analyze_class_imbalance(y: pd.Series) -> Dict[str, Any]:
    """Compute class distribution and imbalance metrics."""
    counts = y.value_counts().sort_index()
    total = int(len(y))
    n_neg = int(counts.get(0, 0))
    n_pos = int(counts.get(1, 0))
    ratio = round(n_neg / n_pos, 3) if n_pos > 0 else float("inf")
    return {
        "total_samples": total,
        "non_churn_count": n_neg,
        "churn_count": n_pos,
        "non_churn_rate": round(n_neg / total, 4) if total else 0.0,
        "churn_rate": round(n_pos / total, 4) if total else 0.0,
        "imbalance_ratio_neg_to_pos": ratio,
        "recommended_scale_pos_weight": round(n_neg / n_pos, 3) if n_pos > 0 else 1.0,
    }


def load_and_split_data(
    filepath: str | Any,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Load CSV, validate schema, deduplicate, clean, and perform stratified split."""
    raw_df = pd.read_csv(filepath)
    report = validate_dataset(raw_df, require_target=True, strict_categories=True)
    if not report.is_valid:
        raise ValueError(f"Dataset validation failed: {report.errors}")

    df = deduplicate_dataframe(raw_df)
    df = clean_raw_dataframe(df)

    y = encode_target(df[TARGET_COLUMN])
    X = df[REQUIRED_INPUT_COLUMNS].copy()
    customer_ids = df[ID_COLUMN].copy() if ID_COLUMN in df.columns else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "full_df": df,
        "customer_ids": customer_ids,
        "validation_report": report.to_dict(),
        "imbalance_analysis": {
            "full": analyze_class_imbalance(y),
            "train": analyze_class_imbalance(y_train),
            "test": analyze_class_imbalance(y_test),
        },
    }
