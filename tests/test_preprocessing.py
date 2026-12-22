"""Unit tests for schema validation, feature engineering, and preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generator import generate_synthetic_telco_data
from src.features.engineering import TelcoFeatureEngineer
from src.preprocessing.pipeline import (
    analyze_class_imbalance,
    build_preprocessor,
    load_and_split_data,
)
from src.preprocessing.schema import (
    clean_raw_dataframe,
    deduplicate_dataframe,
    encode_target,
    validate_dataset,
)


def test_synthetic_data_passes_schema_validation():
    df = generate_synthetic_telco_data(n_samples=200, seed=7)
    report = validate_dataset(df, require_target=True, strict_categories=True)
    assert report.is_valid
    assert report.row_count == 200
    assert len(report.errors) == 0


def test_schema_validation_rejects_missing_columns():
    df = pd.DataFrame({"gender": ["Male"], "tenure": [5]})
    report = validate_dataset(df, require_target=False)
    assert not report.is_valid
    assert any("Missing required columns" in e for e in report.errors)


def test_schema_validation_rejects_invalid_category_and_negative_tenure():
    df = generate_synthetic_telco_data(n_samples=20, seed=1)
    df.loc[0, "tenure"] = -3
    df.loc[1, "Contract"] = "Lifetime"
    report = validate_dataset(df, require_target=True, strict_categories=True)
    assert not report.is_valid
    assert any("negative" in e for e in report.errors)
    assert any("Contract" in e for e in report.errors)


def test_deduplication_and_blank_total_charges_handling():
    df = generate_synthetic_telco_data(n_samples=20, seed=2)
    df.loc[0, "tenure"] = 0
    df.loc[0, "TotalCharges"] = " "
    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    dedup = deduplicate_dataframe(df_dup)
    assert len(dedup) == len(df)

    cleaned = clean_raw_dataframe(dedup)
    assert cleaned.loc[0, "TotalCharges"] == 0.0


def test_feature_engineer_creates_expected_columns_without_div_zero():
    df = generate_synthetic_telco_data(n_samples=30, seed=3)
    df.loc[0, "tenure"] = 0
    cleaned = clean_raw_dataframe(df)
    eng = TelcoFeatureEngineer().fit_transform(cleaned)
    for col in [
        "avg_monthly_spend",
        "charge_delta",
        "num_addon_services",
        "has_support_or_security",
        "is_high_value_month_to_month",
        "tenure_group",
    ]:
        assert col in eng.columns
    assert not eng["avg_monthly_spend"].isna().any()


def test_preprocessor_pipeline_and_imbalance_analysis(tmp_path):
    csv_path = tmp_path / "sample.csv"
    df = generate_synthetic_telco_data(n_samples=150, seed=11)
    df.to_csv(csv_path, index=False)

    split = load_and_split_data(csv_path, test_size=0.2, random_state=42)
    pre = build_preprocessor(scale_numeric=True)
    Xt = pre.fit_transform(split["X_train"])
    X_test_t = pre.transform(split["X_test"])

    assert Xt.shape[0] == len(split["X_train"])
    assert X_test_t.shape[1] == Xt.shape[1]

    imb = analyze_class_imbalance(encode_target(df["Churn"]))
    assert imb["total_samples"] == 150
    assert imb["churn_count"] + imb["non_churn_count"] == 150
