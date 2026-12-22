"""Unit tests for business intelligence calculations."""

from __future__ import annotations

import pytest

from src.business_intelligence import (
    estimate_revenue_at_risk,
    generate_retention_recommendations,
    retention_priority_score,
    segment_risk,
)
from src.config import BusinessAssumptions, RiskThresholds


def test_risk_thresholds_validation_and_classification():
    th = RiskThresholds(low_max=0.25, medium_max=0.50, high_max=0.75)
    assert segment_risk(0.10, th) == "Low"
    assert segment_risk(0.30, th) == "Medium"
    assert segment_risk(0.60, th) == "High"
    assert segment_risk(0.90, th) == "Critical"

    with pytest.raises(ValueError):
        RiskThresholds(low_max=0.60, medium_max=0.40, high_max=0.80)


def test_revenue_at_risk_calculation():
    biz = BusinessAssumptions(expected_horizon_months=12, estimated_gross_margin=0.7)
    res = estimate_revenue_at_risk(churn_probability=0.5, monthly_charges=100.0, assumptions=biz)
    assert res["gross_horizon_revenue"] == 1200.0
    assert res["expected_revenue_at_risk"] == 600.0
    assert res["expected_margin_at_risk"] == 420.0


def test_retention_priority_and_recommendations():
    prio = retention_priority_score(0.85, 100.0)
    assert prio["priority_tier"] == "P1 - Immediate"

    customer = {
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "InternetService": "Fiber optic",
        "TechSupport": "No",
        "OnlineSecurity": "No",
        "tenure": 3,
        "MonthlyCharges": 95.0,
    }
    recs = generate_retention_recommendations(customer, 0.85, "Critical")
    actions = [r["action"] for r in recs]
    assert "Proactive Retention Outreach" in actions
    assert "Contract Upgrade Incentive" in actions
    assert "Auto-Pay Migration" in actions
