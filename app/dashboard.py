"""Customer Churn Intelligence — Enterprise Streamlit Dashboard.

Pages:
  1. Business Overview
  2. Customer Analytics
  3. Individual Churn Prediction
  4. Batch Prediction
  5. Survival Analysis
  6. Explainable AI
  7. Model Comparison
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when running `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import ALLOWED_CATEGORY_VALUES, REQUIRED_INPUT_COLUMNS, get_config
from src.models.predict import ChurnInferenceService
from src.preprocessing.schema import clean_raw_dataframe
from src.survival.analysis import SURVIVAL_COHORT_COLUMNS, compute_cohort_km


st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle enterprise styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.15rem;
    }
    .sub-header {
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 0.85rem 1rem;
        border-radius: 10px;
    }
    .disclaimer-box {
        background-color: #FEF9C3;
        border-left: 4px solid #CA8A04;
        padding: 0.7rem 1rem;
        border-radius: 6px;
        font-size: 0.88rem;
        color: #713F12;
        margin: 0.75rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


RISK_COLORS = {
    "Low": "#16A34A",
    "Medium": "#D97706",
    "High": "#EA580C",
    "Critical": "#DC2626",
}


@st.cache_resource
def load_inference_service() -> ChurnInferenceService:
    svc = ChurnInferenceService(get_config())
    svc.load()
    return svc


@st.cache_data
def load_dataset() -> pd.DataFrame:
    cfg = get_config()
    path = cfg.resolve_dataset_path()
    df = pd.read_csv(path)
    return clean_raw_dataframe(df)


@st.cache_data
def load_json_report(filename: str) -> Dict[str, Any]:
    path = get_config().reports_dir / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _render_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="main-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">{subtitle}</div>', unsafe_allow_html=True)


def _churn_gauge(probability: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100, 1),
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Churn Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#0F172A"},
                "steps": [
                    {"range": [0, 30], "color": "#BBF7D0"},
                    {"range": [30, 55], "color": "#FDE68A"},
                    {"range": [55, 75], "color": "#FED7AA"},
                    {"range": [75, 100], "color": "#FECACA"},
                ],
                "threshold": {
                    "line": {"color": "#DC2626", "width": 3},
                    "thickness": 0.75,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def page_business_overview(df: pd.DataFrame, svc: ChurnInferenceService) -> None:
    _render_header(
        "Business Overview",
        "Executive snapshot of customer churn exposure, revenue at risk, and segmentation.",
    )
    meta = svc.get_metadata()
    if meta.get("dataset_source") == "synthetic_demonstration":
        st.markdown(
            '<div class="disclaimer-box">'
            "<strong>Demonstration Mode:</strong> Displaying metrics computed on the bundled "
            "synthetic telecom dataset (<code>data/sample/telco_churn_sample.csv</code>). "
            "Place the real Telco Customer Churn CSV at <code>data/Telco-Customer-Churn.csv</code> "
            "and re-run training to switch to production data."
            "</div>",
            unsafe_allow_html=True,
        )

    scored = svc.predict_batch(df.head(min(len(df), 2500)))
    total_customers = len(scored)
    actual_churn_rate = (df["Churn"] == "Yes").mean() if "Churn" in df.columns else 0.0
    mrr = float(scored["MonthlyCharges"].sum())
    rev_at_risk_12m = float(scored["expected_revenue_at_risk"].sum())
    high_crit = int(scored["risk_tier"].isin(["High", "Critical"]).sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Customers Analyzed", f"{total_customers:,}")
    c2.metric("Historical Churn Rate", f"{actual_churn_rate:.1%}")
    c3.metric("Monthly Recurring Revenue", f"${mrr:,.0f}")
    c4.metric("12M Revenue at Risk", f"${rev_at_risk_12m:,.0f}")
    c5.metric("High / Critical Risk", f"{high_crit:,}")

    col1, col2 = st.columns(2)
    with col1:
        tier_counts = (
            scored["risk_tier"]
            .value_counts()
            .reindex(["Low", "Medium", "High", "Critical"], fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Risk Tier", "Customers"]
        fig_tier = px.bar(
            tier_counts,
            x="Risk Tier",
            y="Customers",
            color="Risk Tier",
            color_discrete_map=RISK_COLORS,
            title="Customer Segmentation by Risk Tier",
            text_auto=True,
        )
        fig_tier.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_tier, use_container_width=True)

    with col2:
        rar_by_contract = (
            scored.groupby("Contract", as_index=False)["expected_revenue_at_risk"]
            .sum()
            .sort_values("expected_revenue_at_risk", ascending=False)
        )
        fig_rar = px.bar(
            rar_by_contract,
            x="Contract",
            y="expected_revenue_at_risk",
            color="Contract",
            title="12-Month Expected Revenue at Risk by Contract",
            labels={"expected_revenue_at_risk": "Expected Revenue at Risk ($)"},
        )
        fig_rar.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_rar, use_container_width=True)

    st.subheader("Top Priority Retention Accounts")
    top_accounts = scored.sort_values("priority_score", ascending=False).head(15)[
        [
            c
            for c in [
                "customerID",
                "Contract",
                "tenure",
                "MonthlyCharges",
                "churn_probability",
                "risk_tier",
                "priority_tier",
                "expected_revenue_at_risk",
                "recommended_action",
            ]
            if c in scored.columns
        ]
    ]
    st.dataframe(top_accounts, use_container_width=True, hide_index=True)


def page_customer_analytics(df: pd.DataFrame) -> None:
    _render_header(
        "Customer Analytics",
        "Interactive exploratory analysis of churn patterns across tenure, billing, and services.",
    )
    if "Churn" not in df.columns:
        st.warning("Target column 'Churn' not found in dataset.")
        return

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(
            df,
            x="tenure",
            color="Churn",
            barmode="overlay",
            nbins=24,
            color_discrete_map={"No": "#2563EB", "Yes": "#DC2626"},
            title="Tenure Distribution by Churn Status",
            labels={"tenure": "Tenure (Months)"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig2 = px.box(
            df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map={"No": "#2563EB", "Yes": "#DC2626"},
            title="Monthly Charges Distribution by Churn Status",
        )
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        contract_churn = (
            df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
        )
        fig3 = px.bar(
            contract_churn,
            x="Contract",
            y="Count",
            color="Churn",
            barmode="group",
            color_discrete_map={"No": "#2563EB", "Yes": "#DC2626"},
            title="Churn Volume by Contract Type",
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        pay_rate = (
            df.assign(is_churn=(df["Churn"] == "Yes").astype(int))
            .groupby("PaymentMethod", as_index=False)["is_churn"]
            .mean()
            .sort_values("is_churn", ascending=True)
        )
        pay_rate["Churn Rate (%)"] = (pay_rate["is_churn"] * 100).round(1)
        fig4 = px.bar(
            pay_rate,
            x="Churn Rate (%)",
            y="PaymentMethod",
            orientation="h",
            title="Churn Rate by Payment Method",
            color="Churn Rate (%)",
            color_continuous_scale="Reds",
        )
        st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Churn Rate by Service Feature")
    selected_col = st.selectbox(
        "Select Feature",
        options=[
            "InternetService",
            "OnlineSecurity",
            "TechSupport",
            "OnlineBackup",
            "DeviceProtection",
            "StreamingTV",
            "StreamingMovies",
            "PaperlessBilling",
            "Partner",
            "Dependents",
        ],
    )
    feat_summary = (
        df.assign(is_churn=(df["Churn"] == "Yes").astype(int))
        .groupby(selected_col, as_index=False)
        .agg(customers=("is_churn", "count"), churn_rate=("is_churn", "mean"))
    )
    feat_summary["churn_rate_pct"] = (feat_summary["churn_rate"] * 100).round(1)
    fig_feat = px.bar(
        feat_summary,
        x=selected_col,
        y="churn_rate_pct",
        text_auto=True,
        title=f"Churn Rate (%) by {selected_col}",
        labels={"churn_rate_pct": "Churn Rate (%)"},
    )
    st.plotly_chart(fig_feat, use_container_width=True)


def page_individual_prediction(svc: ChurnInferenceService) -> None:
    _render_header(
        "Individual Churn Prediction",
        "Score a single customer, inspect SHAP risk drivers, view survival curve, and review retention actions.",
    )
    meta = svc.get_metadata()
    default_th = float(meta.get("default_decision_threshold", 0.50))

    with st.form("single_prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            customer_id = st.text_input("Customer ID", value="CUST-2049")
            gender = st.selectbox("Gender", ALLOWED_CATEGORY_VALUES["gender"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ALLOWED_CATEGORY_VALUES["Partner"])
            dependents = st.selectbox("Dependents", ALLOWED_CATEGORY_VALUES["Dependents"])
        with c2:
            tenure = st.slider("Tenure (Months)", 0, 72, 6)
            monthly = st.number_input("Monthly Charges ($)", 0.0, 250.0, 84.50, step=1.0)
            total = st.number_input(
                "Total Charges ($)",
                0.0,
                25000.0,
                round(monthly * tenure, 2),
                step=10.0,
            )
            contract = st.selectbox("Contract", ALLOWED_CATEGORY_VALUES["Contract"])
            paperless = st.selectbox("Paperless Billing", ALLOWED_CATEGORY_VALUES["PaperlessBilling"])
        with c3:
            payment = st.selectbox("Payment Method", ALLOWED_CATEGORY_VALUES["PaymentMethod"])
            phone = st.selectbox("Phone Service", ALLOWED_CATEGORY_VALUES["PhoneService"])
            multiple_lines = st.selectbox("Multiple Lines", ALLOWED_CATEGORY_VALUES["MultipleLines"])
            internet = st.selectbox("Internet Service", ALLOWED_CATEGORY_VALUES["InternetService"])
            threshold = st.slider("Decision Threshold", 0.10, 0.90, default_th, step=0.05)
        with c4:
            online_sec = st.selectbox("Online Security", ALLOWED_CATEGORY_VALUES["OnlineSecurity"])
            online_bak = st.selectbox("Online Backup", ALLOWED_CATEGORY_VALUES["OnlineBackup"])
            device_prot = st.selectbox("Device Protection", ALLOWED_CATEGORY_VALUES["DeviceProtection"])
            tech_sup = st.selectbox("Tech Support", ALLOWED_CATEGORY_VALUES["TechSupport"])
            stream_tv = st.selectbox("Streaming TV", ALLOWED_CATEGORY_VALUES["StreamingTV"])
            stream_mov = st.selectbox("Streaming Movies", ALLOWED_CATEGORY_VALUES["StreamingMovies"])

        submitted = st.form_submit_button("Analyze Customer Risk", type="primary")

    customer = {
        "customerID": customer_id,
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_bak,
        "DeviceProtection": device_prot,
        "TechSupport": tech_sup,
        "StreamingTV": stream_tv,
        "StreamingMovies": stream_mov,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    if submitted:
        pred = svc.predict_single(customer, threshold=threshold)
        expl = svc.explain_single(customer, top_n=12)
        surv = svc.predict_survival(customer)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Risk Tier", pred["risk_tier"])
        k2.metric("Priority", pred["priority"]["priority_tier"])
        k3.metric("12M Revenue at Risk", f"${pred['revenue_at_risk']['expected_revenue_at_risk']:,.2f}")
        k4.metric("Est. Lifetime / CLTV", f"{surv['expected_lifetime_months']} mo | ${surv['estimated_cltv']:,.0f}")

        g_col, shap_col = st.columns([1, 1.4])
        with g_col:
            st.plotly_chart(_churn_gauge(pred["churn_probability"], threshold), use_container_width=True)
        with shap_col:
            shap_df = pd.DataFrame(expl["top_contributions"]).sort_values("shap_value")
            fig_shap = px.bar(
                shap_df,
                x="shap_value",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={
                    "increases_risk": "#DC2626",
                    "decreases_risk": "#2563EB",
                },
                title="Local SHAP Feature Impact (Model Contribution)",
                labels={"shap_value": "SHAP Value", "feature": "Feature"},
            )
            fig_shap.update_layout(height=340, showlegend=True)
            st.plotly_chart(fig_shap, use_container_width=True)

        surv_df = pd.DataFrame(
            {
                "Months": surv["timeline"],
                "Survival Probability": surv["survival_probability"],
                "Cumulative Hazard": surv["cumulative_hazard"],
            }
        )
        s1, s2 = st.columns(2)
        with s1:
            fig_s = px.line(
                surv_df,
                x="Months",
                y="Survival Probability",
                title="Customer Survival Probability Curve (Cox PH)",
            )
            fig_s.add_vline(x=tenure, line_dash="dash", line_color="#2563EB", annotation_text="Current Tenure")
            st.plotly_chart(fig_s, use_container_width=True)
        with s2:
            fig_h = px.line(
                surv_df,
                x="Months",
                y="Cumulative Hazard",
                title="Cumulative Hazard Curve (Cox PH)",
                color_discrete_sequence=["#DC2626"],
            )
            fig_h.add_vline(x=tenure, line_dash="dash", line_color="#2563EB", annotation_text="Current Tenure")
            st.plotly_chart(fig_h, use_container_width=True)

        st.subheader("Recommended Retention Actions")
        for rec in pred["recommendations"]:
            st.markdown(
                f"- **[{rec['priority']}] {rec['action']}** — {rec['reason']}  \n"
                f"  *Suggested Offer:* {rec['suggested_offer']}"
            )


def page_batch_prediction(df: pd.DataFrame, svc: ChurnInferenceService) -> None:
    _render_header(
        "Batch Prediction",
        "Upload a customer CSV to score churn risk, prioritize retention outreach, and download a report.",
    )
    template_csv = df[REQUIRED_INPUT_COLUMNS].head(20).to_csv(index=False)
    st.download_button(
        "Download Sample CSV Template",
        data=template_csv,
        file_name="telco_batch_template.csv",
        mime="text/csv",
    )

    threshold = st.slider("Batch Decision Threshold", 0.10, 0.90, 0.50, step=0.05)
    uploaded = st.file_uploader("Upload customer CSV file", type=["csv"])

    if uploaded is not None:
        try:
            in_df = pd.read_csv(uploaded)
            scored = svc.predict_batch(in_df, threshold=threshold)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows Scored", f"{len(scored):,}")
            c2.metric("Predicted Churners", f"{int(scored['predicted_churn'].sum()):,}")
            c3.metric("High / Critical Risk", f"{int(scored['risk_tier'].isin(['High', 'Critical']).sum()):,}")
            c4.metric("Total 12M Rev at Risk", f"${scored['expected_revenue_at_risk'].sum():,.2f}")

            tier_df = (
                scored["risk_tier"]
                .value_counts()
                .reindex(["Low", "Medium", "High", "Critical"], fill_value=0)
                .reset_index()
            )
            tier_df.columns = ["Risk Tier", "Count"]
            fig = px.bar(
                tier_df,
                x="Risk Tier",
                y="Count",
                color="Risk Tier",
                color_discrete_map=RISK_COLORS,
                title="Batch Risk Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(scored.head(100), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Full Predictions Report (CSV)",
                data=scored.to_csv(index=False),
                file_name="churn_batch_predictions_report.csv",
                mime="text/csv",
                type="primary",
            )
        except Exception as exc:
            st.error(f"Could not score uploaded CSV: {exc}")


def page_survival_analysis(df: pd.DataFrame) -> None:
    _render_header(
        "Survival Analysis",
        "Kaplan-Meier retention curves, log-rank cohort tests, and Cox Proportional Hazards modeling.",
    )
    report = load_json_report("survival_summary.json")
    if not report:
        st.warning("Survival report not found. Run `python -m src.models.train` first.")
        return

    overall = report["overall_km"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Observations", f"{overall['n_observations']:,}")
    c2.metric("Events / Censored", f"{overall['n_events']:,} / {overall['n_censored']:,}")
    c3.metric("12M Retention", f"{overall['retention_12m']:.1%}")
    c4.metric("24M Retention", f"{overall['retention_24m']:.1%}")
    c5.metric("Cox Concordance (C-index)", f"{report['cox_summary']['concordance_index']:.3f}")

    km_fig = go.Figure()
    km_fig.add_trace(
        go.Scatter(
            x=overall["timeline"],
            y=overall["survival_probability"],
            mode="lines",
            name="Survival Probability",
            line=dict(color="#0F172A", width=3),
        )
    )
    km_fig.add_trace(
        go.Scatter(
            x=overall["timeline"] + overall["timeline"][::-1],
            y=overall["ci_upper"] + overall["ci_lower"][::-1],
            fill="toself",
            fillcolor="rgba(37,99,235,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Confidence Interval",
        )
    )
    km_fig.update_layout(
        title="Overall Kaplan-Meier Survival Curve",
        xaxis_title="Tenure (Months)",
        yaxis_title="Survival Probability",
        height=380,
    )
    st.plotly_chart(km_fig, use_container_width=True)

    st.subheader("Cohort Comparison & Log-Rank Test")
    cohort_col = st.selectbox("Compare by Cohort", SURVIVAL_COHORT_COLUMNS)
    cohort_data = report.get("cohorts", {}).get(cohort_col) or compute_cohort_km(df, cohort_col)

    cohort_fig = go.Figure()
    for name, cdata in cohort_data["curves"].items():
        cohort_fig.add_trace(
            go.Scatter(
                x=cdata["timeline"],
                y=cdata["survival_probability"],
                mode="lines",
                name=f"{name} (n={cdata['n_observations']})",
            )
        )
    p_val = cohort_data["logrank_p_value"]
    sig_text = "Statistically Significant (p < 0.05)" if p_val < 0.05 else "Not Significant (p >= 0.05)"
    cohort_fig.update_layout(
        title=f"Kaplan-Meier by {cohort_col} — Log-Rank p = {p_val:.4e} ({sig_text})",
        xaxis_title="Tenure (Months)",
        yaxis_title="Survival Probability",
        height=400,
    )
    st.plotly_chart(cohort_fig, use_container_width=True)

    st.subheader("Cox Proportional Hazards — Hazard Ratios")
    hr_df = pd.DataFrame(report["cox_summary"]["hazard_ratios"]).head(15).sort_values("hazard_ratio")
    fig_hr = go.Figure()
    fig_hr.add_trace(
        go.Scatter(
            x=hr_df["hazard_ratio"],
            y=hr_df["feature"],
            error_x=dict(
                type="data",
                symmetric=False,
                array=hr_df["hr_upper_95"] - hr_df["hazard_ratio"],
                arrayminus=hr_df["hazard_ratio"] - hr_df["hr_lower_95"],
            ),
            mode="markers",
            marker=dict(size=9, color="#DC2626"),
            name="Hazard Ratio (95% CI)",
        )
    )
    fig_hr.add_vline(x=1.0, line_dash="dash", line_color="#475569")
    fig_hr.update_layout(
        title="Top 15 Covariate Hazard Ratios (HR > 1 = Higher Churn Hazard)",
        xaxis_title="Hazard Ratio (exp(coef))",
        height=460,
    )
    st.plotly_chart(fig_hr, use_container_width=True)

    ph = report["cox_summary"]["ph_assumption_report"]
    with st.expander("Proportional Hazards Assumption Check & Limitations"):
        st.write(f"**Method:** {ph.get('method', 'Schoenfeld residuals')}")
        st.write(
            f"**Features tested:** {ph.get('n_features_tested', 0)} | "
            f"**Violations (p < 0.05):** {ph.get('n_violations', 0)}"
        )
        if ph.get("violations"):
            st.dataframe(pd.DataFrame(ph["violations"]), use_container_width=True, hide_index=True)
        for item in report.get("limitations", []):
            st.markdown(f"- {item}")


def page_explainable_ai(df: pd.DataFrame, svc: ChurnInferenceService) -> None:
    _render_header(
        "Explainable AI (SHAP)",
        "Global and individual model interpretation showing which features drive churn predictions.",
    )
    st.markdown(
        '<div class="disclaimer-box">'
        "SHAP values quantify statistical feature contributions to the model's output based on "
        "historical data. They do <strong>not</strong> represent proven causal relationships."
        "</div>",
        unsafe_allow_html=True,
    )
    shap_report = load_json_report("shap_global.json")
    if shap_report:
        top_df = pd.DataFrame(shap_report["top_features"]).sort_values("mean_abs_shap")
        fig = px.bar(
            top_df,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title=f"Global Feature Importance (Mean |SHAP| via {shap_report['explainer_type']})",
            labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": "Feature"},
            color="mean_abs_shap",
            color_continuous_scale="Blues",
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Explore Individual Customer Explanation")
    idx = st.number_input(
        "Select Customer Row Index from Dataset",
        min_value=0,
        max_value=max(0, len(df) - 1),
        value=0,
        step=1,
    )
    customer = df.iloc[int(idx)].to_dict()
    expl = svc.explain_single(customer, top_n=12)
    st.write(
        f"**Customer:** `{customer.get('customerID', idx)}` | "
        f"**Estimated Churn Probability:** `{expl['churn_probability']:.1%}` | "
        f"**Base Value:** `{expl['base_value']:.4f}`"
    )
    loc_df = pd.DataFrame(expl["top_contributions"]).sort_values("shap_value")
    fig_loc = px.bar(
        loc_df,
        x="shap_value",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={"increases_risk": "#DC2626", "decreases_risk": "#2563EB"},
        title="Local Feature Contributions",
    )
    fig_loc.update_layout(height=420)
    st.plotly_chart(fig_loc, use_container_width=True)


def page_model_comparison(svc: ChurnInferenceService) -> None:
    _render_header(
        "Model Comparison & Governance",
        "Cross-validated benchmark comparing five supervised classification algorithms.",
    )
    report = load_json_report("model_comparison.json")
    if not report:
        st.warning("Model comparison report not found. Run `python -m src.models.train` first.")
        return

    meta = svc.get_metadata()
    lb = pd.DataFrame(report["leaderboard"])
    selected = report["selected_model"]
    cal = report["calibration"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", selected)
    c2.metric("Test ROC-AUC", f"{meta['selected_model_metrics']['roc_auc']:.4f}")
    c3.metric("Test PR-AUC", f"{meta['selected_model_metrics']['pr_auc']:.4f}")
    c4.metric("Probability Calibration", "Applied" if cal["applied"] else "Not Needed")

    st.subheader("Model Leaderboard")
    st.dataframe(lb, use_container_width=True, hide_index=True)

    melted = lb.melt(
        id_vars=["model"],
        value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Test Set Performance Comparison Across Models",
    )
    fig.update_layout(height=420, yaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        cm = meta["selected_model_metrics"]["confusion_matrix"]["matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted Retain", "Predicted Churn"],
            y=["Actual Retain", "Actual Churn"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {selected} (Threshold {meta['default_decision_threshold']})",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        sweep = report["details"][selected]["threshold_sweep"]
        sw_df = pd.DataFrame(sweep)
        fig_sw = px.line(
            sw_df.melt(id_vars=["threshold"], value_vars=["precision", "recall", "f1_score"]),
            x="threshold",
            y="value",
            color="variable",
            title=f"Threshold Trade-off Analysis — {selected}",
            labels={"value": "Score", "threshold": "Decision Threshold"},
        )
        st.plotly_chart(fig_sw, use_container_width=True)


def main() -> None:
    st.sidebar.title("Customer Churn Intelligence")
    st.sidebar.caption("Built by Suraj Prajapati • v2.0.0")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Business Overview",
            "Customer Analytics",
            "Individual Churn Prediction",
            "Batch Prediction",
            "Survival Analysis",
            "Explainable AI",
            "Model Comparison",
        ],
    )

    try:
        svc = load_inference_service()
        df = load_dataset()
    except Exception as exc:
        st.error(
            f"Initialization failed: {exc}\n\n"
            "Run `python -m src.models.train` to generate artifacts and reports."
        )
        st.stop()

    st.sidebar.markdown("---")
    meta = svc.get_metadata()
    st.sidebar.markdown(
        f"**Active Model:** {meta.get('selected_model')}  \n"
        f"**Dataset Source:** `{meta.get('dataset_source')}`  \n"
        f"**Records:** {meta.get('n_rows_total'):,}"
    )

    if page == "Business Overview":
        page_business_overview(df, svc)
    elif page == "Customer Analytics":
        page_customer_analytics(df)
    elif page == "Individual Churn Prediction":
        page_individual_prediction(svc)
    elif page == "Batch Prediction":
        page_batch_prediction(df, svc)
    elif page == "Survival Analysis":
        page_survival_analysis(df)
    elif page == "Explainable AI":
        page_explainable_ai(df, svc)
    elif page == "Model Comparison":
        page_model_comparison(svc)


if __name__ == "__main__":
    main()
