"""Business intelligence layer: risk segmentation, retention priority,
rule-based recommendations, and revenue-at-risk estimation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import BusinessAssumptions, RiskThresholds


def segment_risk(
    probability: float,
    thresholds: Optional[RiskThresholds] = None,
) -> str:
    """Assign a configurable churn risk tier from a churn probability."""
    th = thresholds or RiskThresholds()
    return th.classify(float(probability))


def estimate_revenue_at_risk(
    churn_probability: float,
    monthly_charges: float,
    assumptions: Optional[BusinessAssumptions] = None,
) -> Dict[str, float]:
    """Estimate expected revenue and margin at risk over a configurable horizon.

    Formula (documented assumption):
      - Annualized Revenue at Risk = MonthlyCharges * horizon_months * churn_probability
      - Expected Margin at Risk    = Annualized Revenue at Risk * gross_margin
    """
    biz = assumptions or BusinessAssumptions()
    horizon = biz.expected_horizon_months
    gross_value = float(monthly_charges) * horizon
    expected_rev_at_risk = gross_value * float(churn_probability)
    expected_margin_at_risk = expected_rev_at_risk * biz.estimated_gross_margin
    return {
        "horizon_months": float(horizon),
        "gross_horizon_revenue": round(gross_value, 2),
        "expected_revenue_at_risk": round(expected_rev_at_risk, 2),
        "expected_margin_at_risk": round(expected_margin_at_risk, 2),
    }


def retention_priority_score(
    churn_probability: float,
    monthly_charges: float,
    max_monthly_reference: float = 120.0,
) -> Dict[str, Any]:
    """Compute a 0-100 retention priority score combining risk and revenue."""
    revenue_weight = min(max(float(monthly_charges) / max_monthly_reference, 0.0), 1.0)
    score = round((0.65 * float(churn_probability) + 0.35 * revenue_weight) * 100.0, 1)
    if score >= 75:
        tier = "P1 - Immediate"
    elif score >= 55:
        tier = "P2 - High"
    elif score >= 35:
        tier = "P3 - Monitor"
    else:
        tier = "P4 - Standard"
    return {"priority_score": score, "priority_tier": tier}


def generate_retention_recommendations(
    customer: Dict[str, Any],
    churn_probability: float,
    risk_tier: str,
) -> List[Dict[str, str]]:
    """Generate rule-based, transparent retention actions for a customer profile."""
    recommendations: List[Dict[str, str]] = []

    contract = str(customer.get("Contract", ""))
    payment = str(customer.get("PaymentMethod", ""))
    internet = str(customer.get("InternetService", ""))
    tenure = float(customer.get("tenure", 0) or 0)
    monthly = float(customer.get("MonthlyCharges", 0) or 0)
    tech_support = str(customer.get("TechSupport", ""))
    online_security = str(customer.get("OnlineSecurity", ""))
    online_backup = str(customer.get("OnlineBackup", ""))

    if risk_tier in ("High", "Critical"):
        recommendations.append(
            {
                "action": "Proactive Retention Outreach",
                "reason": f"Customer is in the {risk_tier} risk tier ({churn_probability:.1%} estimated probability).",
                "suggested_offer": "Assign a retention specialist call within 48 hours with a tailored loyalty offer.",
                "priority": "High",
            }
        )

    if contract == "Month-to-month":
        recommendations.append(
            {
                "action": "Contract Upgrade Incentive",
                "reason": "Month-to-month contracts are strongly associated with higher churn rates in historical data.",
                "suggested_offer": "Offer a 10-15% discount or waived add-on fees for switching to a 1-year or 2-year plan.",
                "priority": "High" if risk_tier in ("High", "Critical") else "Medium",
            }
        )

    if payment == "Electronic check":
        recommendations.append(
            {
                "action": "Auto-Pay Migration",
                "reason": "Manual electronic check payments correlate with higher voluntary and involuntary churn.",
                "suggested_offer": "Provide a $5/month bill credit for enabling automatic bank transfer or credit card billing.",
                "priority": "Medium",
            }
        )

    if internet == "Fiber optic" and (tech_support == "No" or online_security == "No"):
        recommendations.append(
            {
                "action": "Bundle Support & Security Add-ons",
                "reason": "Fiber optic subscribers without Tech Support or Online Security show elevated churn risk.",
                "suggested_offer": "Offer a 3-month trial bundle of Tech Support and Online Security at reduced cost.",
                "priority": "High" if monthly >= 75 else "Medium",
            }
        )

    if tenure <= 6:
        recommendations.append(
            {
                "action": "Early-Tenure Onboarding Check-In",
                "reason": f"Short tenure ({int(tenure)} months) falls within the highest early-life attrition window.",
                "suggested_offer": "Send a service satisfaction check-in and confirm billing/service setup accuracy.",
                "priority": "Medium",
            }
        )

    if internet != "No" and online_backup == "No" and risk_tier in ("Medium", "High"):
        recommendations.append(
            {
                "action": "Value-Add Service Adoption",
                "reason": "Customers using fewer ecosystem services exhibit lower switching costs.",
                "suggested_offer": "Highlight included or discounted cloud backup benefits to increase engagement.",
                "priority": "Low",
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "action": "Maintain Engagement",
                "reason": "Customer exhibits low churn risk indicators under current profile.",
                "suggested_offer": "Include in standard quarterly satisfaction surveys and loyalty rewards.",
                "priority": "Low",
            }
        )

    return recommendations


def enrich_batch_predictions(
    df: pd.DataFrame,
    probabilities: List[float],
    decision_threshold: float = 0.50,
    thresholds: Optional[RiskThresholds] = None,
    assumptions: Optional[BusinessAssumptions] = None,
) -> pd.DataFrame:
    """Attach predictions, risk tiers, priorities, and revenue-at-risk to a DataFrame."""
    th = thresholds or RiskThresholds()
    biz = assumptions or BusinessAssumptions()
    result = df.copy()
    probs = [round(float(p), 4) for p in probabilities]
    result["churn_probability"] = probs
    result["predicted_churn"] = [1 if p >= decision_threshold else 0 for p in probs]
    result["risk_tier"] = [segment_risk(p, th) for p in probs]

    rev_at_risk = []
    priority_scores = []
    priority_tiers = []
    primary_actions = []

    records = df.to_dict(orient="records")
    for rec, p, tier in zip(records, probs, result["risk_tier"]):
        monthly = float(rec.get("MonthlyCharges", 0.0) or 0.0)
        rev = estimate_revenue_at_risk(p, monthly, biz)
        prio = retention_priority_score(p, monthly)
        actions = generate_retention_recommendations(rec, p, tier)
        rev_at_risk.append(rev["expected_revenue_at_risk"])
        priority_scores.append(prio["priority_score"])
        priority_tiers.append(prio["priority_tier"])
        primary_actions.append(actions[0]["action"])

    result["expected_revenue_at_risk"] = rev_at_risk
    result["priority_score"] = priority_scores
    result["priority_tier"] = priority_tiers
    result["recommended_action"] = primary_actions
    return result
