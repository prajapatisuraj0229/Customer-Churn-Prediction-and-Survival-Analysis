"""Survival analysis module preserving and extending upstream methodology.

Implements:
- Overall Kaplan-Meier survival curves with confidence intervals.
- Cohort-level Kaplan-Meier comparisons.
- Log-rank statistical significance tests (with Bonferroni note / clear p-values).
- Cox Proportional Hazards regression (with L2 penalizer for stability).
- Hazard ratio summaries.
- Proportional hazards assumption diagnostics (Schoenfeld residual test).
- Per-customer survival probability, cumulative hazard, and conservative CLTV.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from src.preprocessing.schema import clean_raw_dataframe, encode_target


SURVIVAL_COHORT_COLUMNS: List[str] = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "OnlineSecurity",
    "TechSupport",
    "Partner",
    "Dependents",
    "SeniorCitizen",
    "PaperlessBilling",
    "gender",
]

# Columns excluded from Cox PH to avoid perfect collinearity / duplicate info with tenure
COX_EXCLUDED_COLS: List[str] = ["customerID", "Churn", "tenure", "TotalCharges"]


def prepare_survival_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare cleaned dataset with numeric duration (`tenure`) and event (`event`)."""
    cleaned = clean_raw_dataframe(df)
    out = cleaned.copy()
    if "Churn" in out.columns:
        out["event"] = encode_target(out["Churn"])
    # Ensure non-negative duration; lifelines handles 0 properly but warn if NaN
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(
        out["MonthlyCharges"].median() if "MonthlyCharges" in out.columns else 0.0
    )
    return out


def compute_overall_km(df: pd.DataFrame) -> Dict[str, Any]:
    """Fit overall Kaplan-Meier survival estimator handling right-censored customers."""
    surv_df = prepare_survival_frame(df)
    kmf = KaplanMeierFitter()
    kmf.fit(durations=surv_df["tenure"], event_observed=surv_df["event"], label="All Customers")

    timeline = kmf.survival_function_.index.astype(float).tolist()
    survival = kmf.survival_function_["All Customers"].astype(float).tolist()
    ci = kmf.confidence_interval_survival_function_
    lower = ci.iloc[:, 0].astype(float).tolist()
    upper = ci.iloc[:, 1].astype(float).tolist()

    median_surv = kmf.median_survival_time_
    median_val = None if np.isinf(median_surv) or np.isnan(median_surv) else round(float(median_surv), 2)

    return {
        "timeline": [round(t, 2) for t in timeline],
        "survival_probability": [round(s, 4) for s in survival],
        "ci_lower": [round(l, 4) for l in lower],
        "ci_upper": [round(u, 4) for u in upper],
        "median_survival_months": median_val,
        "retention_12m": round(float(kmf.predict(12)), 4),
        "retention_24m": round(float(kmf.predict(24)), 4),
        "retention_36m": round(float(kmf.predict(36)), 4),
        "retention_60m": round(float(kmf.predict(60)), 4),
        "n_observations": int(len(surv_df)),
        "n_events": int(surv_df["event"].sum()),
        "n_censored": int((surv_df["event"] == 0).sum()),
    }


def compute_cohort_km(df: pd.DataFrame, group_col: str) -> Dict[str, Any]:
    """Compute Kaplan-Meier curves per cohort plus multivariate log-rank test."""
    if group_col not in df.columns:
        raise ValueError(f"Cohort column '{group_col}' not found in dataset.")

    surv_df = prepare_survival_frame(df)
    groups = sorted(surv_df[group_col].dropna().astype(str).unique().tolist())

    curves: Dict[str, Dict[str, List[float]]] = {}
    for g in groups:
        sub = surv_df[surv_df[group_col].astype(str) == g]
        if len(sub) < 5:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(durations=sub["tenure"], event_observed=sub["event"], label=g)
        ci = kmf.confidence_interval_survival_function_
        curves[g] = {
            "timeline": [round(float(t), 2) for t in kmf.survival_function_.index],
            "survival_probability": [round(float(s), 4) for s in kmf.survival_function_[g]],
            "ci_lower": [round(float(v), 4) for v in ci.iloc[:, 0]],
            "ci_upper": [round(float(v), 4) for v in ci.iloc[:, 1]],
            "n_observations": int(len(sub)),
            "n_events": int(sub["event"].sum()),
            "retention_12m": round(float(kmf.predict(12)), 4),
            "retention_24m": round(float(kmf.predict(24)), 4),
        }

    # Multivariate log-rank test
    logrank_result = multivariate_logrank_test(
        surv_df["tenure"],
        surv_df[group_col].astype(str),
        surv_df["event"],
    )

    return {
        "group_column": group_col,
        "curves": curves,
        "logrank_test_statistic": round(float(logrank_result.test_statistic), 4),
        "logrank_p_value": float(logrank_result.p_value),
        "statistically_significant_005": bool(logrank_result.p_value < 0.05),
    }


def _encode_for_cox(
    df: pd.DataFrame,
    reference_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """One-hot encode raw customer features for Cox Proportional Hazards model."""
    cleaned = clean_raw_dataframe(df)
    feature_cols = [c for c in cleaned.columns if c not in COX_EXCLUDED_COLS and c != "event"]
    X = cleaned[feature_cols].copy()

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)

    X_enc = pd.get_dummies(X, columns=cat_cols, drop_first=(reference_columns is None), dtype=float)

    if reference_columns is not None:
        for col in reference_columns:
            if col not in X_enc.columns:
                X_enc[col] = 0.0
        X_enc = X_enc[reference_columns]

    return X_enc


class CoxSurvivalService:
    """Encapsulates a fitted Cox Proportional Hazards model and its schema."""

    def __init__(
        self,
        model: CoxPHFitter,
        feature_columns: List[str],
        concordance_index: float,
        ph_assumption_report: Dict[str, Any],
        hazard_ratios: List[Dict[str, Any]],
    ) -> None:
        self.model = model
        self.feature_columns = feature_columns
        self.concordance_index = concordance_index
        self.ph_assumption_report = ph_assumption_report
        self.hazard_ratios = hazard_ratios

    @classmethod
    def fit(cls, df: pd.DataFrame, penalizer: float = 0.1) -> "CoxSurvivalService":
        surv_df = prepare_survival_frame(df)
        X_enc = _encode_for_cox(surv_df, reference_columns=None)
        # Drop constant columns to ensure numerical stability
        non_const_cols = [c for c in X_enc.columns if X_enc[c].nunique() > 1]
        X_enc = X_enc[non_const_cols].copy()

        cox_df = X_enc.copy()
        cox_df["tenure"] = surv_df["tenure"].to_numpy()
        cox_df["event"] = surv_df["event"].to_numpy()

        cph = CoxPHFitter(penalizer=penalizer)
        cph.fit(cox_df, duration_col="tenure", event_col="event")

        summary = cph.summary.reset_index().rename(columns={"covariate": "feature"})
        hazard_ratios: List[Dict[str, Any]] = []
        for _, row in summary.iterrows():
            hazard_ratios.append(
                {
                    "feature": str(row["feature"]),
                    "coef": round(float(row["coef"]), 4),
                    "hazard_ratio": round(float(row["exp(coef)"]), 4),
                    "hr_lower_95": round(float(row["exp(coef) lower 95%"]), 4),
                    "hr_upper_95": round(float(row["exp(coef) upper 95%"]), 4),
                    "p_value": round(float(row["p"]), 6),
                }
            )
        hazard_ratios.sort(key=lambda r: abs(r["coef"]), reverse=True)

        # Proportional hazards assumption check (Schoenfeld residuals)
        ph_report: Dict[str, Any] = {"status": "unavailable", "violations": []}
        try:
            from lifelines.statistics import proportional_hazard_test

            test_res = proportional_hazard_test(cph, cox_df, time_transform="rank")
            res_df = test_res.summary.reset_index().rename(columns={"index": "feature"})
            violations = []
            for _, row in res_df.iterrows():
                p_val = float(row["p"])
                if p_val < 0.05:
                    violations.append(
                        {
                            "feature": str(row["feature"]),
                            "test_statistic": round(float(row["test_statistic"]), 4),
                            "p_value": round(p_val, 6),
                        }
                    )
            ph_report = {
                "status": "completed",
                "method": "Schoenfeld residuals (rank time transform)",
                "alpha": 0.05,
                "n_features_tested": int(len(res_df)),
                "n_violations": int(len(violations)),
                "violations": violations,
                "note": (
                    "Features with p < 0.05 show statistical evidence of non-proportional "
                    "hazards over time; interpret their hazard ratios as time-averaged effects."
                ),
            }
        except Exception as exc:
            ph_report = {"status": "error", "error": str(exc), "violations": []}

        return cls(
            model=cph,
            feature_columns=list(non_const_cols),
            concordance_index=round(float(cph.concordance_index_), 4),
            ph_assumption_report=ph_report,
            hazard_ratios=hazard_ratios,
        )

    def predict_customer(
        self,
        customer_df: pd.DataFrame,
        survival_cutoff: float = 0.10,
    ) -> Dict[str, Any]:
        """Compute individual survival function, cumulative hazard, and conservative CLTV."""
        row = customer_df.iloc[[0]].copy()
        current_tenure = float(pd.to_numeric(row["tenure"], errors="coerce").fillna(0.0).iloc[0])
        monthly_charges = float(
            pd.to_numeric(row["MonthlyCharges"], errors="coerce").fillna(0.0).iloc[0]
        )

        X_enc = _encode_for_cox(row, reference_columns=self.feature_columns)

        surv_fn = self.model.predict_survival_function(X_enc)
        haz_fn = self.model.predict_cumulative_hazard(X_enc)

        timeline = [round(float(t), 2) for t in surv_fn.index]
        surv_probs = [round(float(v), 4) for v in surv_fn.iloc[:, 0]]
        cum_haz = [round(float(v), 4) for v in haz_fn.iloc[:, 0]]

        # Expected lifetime based on survival probability cutoff (preserving upstream logic)
        above_cutoff = [t for t, p in zip(timeline, surv_probs) if p > survival_cutoff]
        expected_lifetime = float(max(above_cutoff)) if above_cutoff else max(current_tenure, 1.0)
        estimated_cltv = round(expected_lifetime * monthly_charges, 2)

        def _interp(target_month: float) -> float:
            if not timeline:
                return 0.0
            return round(float(np.interp(target_month, timeline, surv_probs)), 4)

        return {
            "current_tenure": round(current_tenure, 1),
            "monthly_charges": round(monthly_charges, 2),
            "timeline": timeline,
            "survival_probability": surv_probs,
            "cumulative_hazard": cum_haz,
            "survival_at_6m": _interp(6.0),
            "survival_at_12m": _interp(12.0),
            "survival_at_24m": _interp(24.0),
            "survival_at_36m": _interp(36.0),
            "survival_cutoff_probability": survival_cutoff,
            "expected_lifetime_months": round(expected_lifetime, 1),
            "estimated_cltv": estimated_cltv,
            "caveat": (
                "Estimates assume proportional hazards and stationary customer covariates; "
                "use for relative prioritization rather than guaranteed future tenure."
            ),
        }
