# Customer Churn Intelligence

**An end-to-end customer churn prediction, survival analysis, explainable AI, and retention intelligence platform.**

- **Project Name:** Customer Churn Intelligence
- **Repository:** `customer-churn-intelligence`
- **Developer & Contributor (v2.0):** Suraj Prajapati
- **License:** MIT License (retaining upstream attribution — see [LICENSE](LICENSE) and [ATTRIBUTION.md](ATTRIBUTION.md))

---

## Business Problem

Acquiring a new telecom subscriber costs significantly more than retaining an existing one. Historically, analytics teams relied on isolated notebooks and ad-hoc scripts to flag churners without clear risk prioritization, survival timelines, or actionable retention workflows.

**Customer Churn Intelligence** transforms an upstream notebook + Flask prototype into a modular, reproducible, production-style analytics platform providing:

1. **Automated churn probability scoring** across 5 benchmarked ML models with probability calibration.
2. **Time-to-churn survival modeling** via Kaplan-Meier curves, log-rank tests, and Cox Proportional Hazards regression.
3. **Explainable AI (SHAP)** detailing statistical feature contributions globally and per customer.
4. **Retention business intelligence** including configurable risk tiers, priority scoring, rule-based retention actions, and 12-month revenue-at-risk estimation.
5. **FastAPI REST backend** and an **enterprise 7-page Streamlit dashboard**.

---

## Architecture

```text
customer-churn-intelligence/
├── api/                         # FastAPI backend & Pydantic schemas
│   ├── main.py
│   └── schemas.py
├── app/                         # Enterprise 7-page Streamlit dashboard
│   └── dashboard.py
├── src/
│   ├── config.py                # Centralized env-configurable settings & thresholds
│   ├── logging_config.py        # Structured logging
│   ├── data_generator.py        # Synthetic Telco dataset generator
│   ├── business_intelligence.py # Risk segmentation, priority, recommendations, RAR
│   ├── preprocessing/
│   │   ├── schema.py            # Schema validation, duplicate detection, cleaning
│   │   └── pipeline.py          # sklearn Pipeline + ColumnTransformer + split
│   ├── features/
│   │   └── engineering.py       # Leakage-free domain feature transformer
│   ├── models/
│   │   ├── artifact_security.py # SHA-256 integrity manifest verification
│   │   ├── train.py             # Reproducible 5-model training & evaluation
│   │   └── predict.py           # Thread-safe inference service
│   ├── survival/
│   │   └── analysis.py          # Kaplan-Meier, log-rank tests, Cox PH & diagnostics
│   ├── explainability/
│   │   └── shap_explainer.py    # Global & local SHAP explanations
│   └── evaluation/
│       └── metrics.py           # Classification metrics & threshold sweep
├── notebooks/legacy/            # Preserved upstream analytical notebooks
├── data/sample/                 # Bundled synthetic demonstration CSV
├── artifacts/                   # Versioned model artifacts + SHA-256 manifest
├── reports/                     # Measured JSON/CSV evaluation & survival reports
├── tests/                       # pytest unit & FastAPI integration suite
├── docs/DATASET.md              # Schema & real-dataset acquisition guide
├── .github/workflows/ci.yml     # GitHub Actions CI workflow
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── ATTRIBUTION.md
├── CHANGELOG.md
└── LICENSE
```

---

## Dataset & Preprocessing Methodology

The platform follows the **IBM Telco Customer Churn** schema (20 customer attributes + `Churn` target). See [docs/DATASET.md](docs/DATASET.md) for full column descriptions and instructions for loading the real dataset (`data/Telco-Customer-Churn.csv`).

> **Note:** Out of the box, the repository uses a reproducible synthetic demonstration dataset (`data/sample/telco_churn_sample.csv`, 2,500 records, 35.32% churn rate, seed `42`) generated via `src/data_generator.py`. Replace it with the real CSV and re-run `python -m src.models.train` for production datasets.

### Preprocessing Safeguards
- **Schema Validation:** Checks required columns, numeric non-negativity, binary `SeniorCitizen` values, and allowed categories.
- **Duplicate Detection:** Removes exact duplicates and duplicate `customerID` rows prior to splitting.
- **Missing Value Handling:** Deterministically sets blank `TotalCharges` to `0.0` when `tenure == 0`; all other imputation occurs inside the Scikit-learn `Pipeline` fit strictly on training folds.
- **Domain Feature Engineering (`TelcoFeatureEngineer`):** Adds `avg_monthly_spend`, `charge_delta`, `num_addon_services`, `has_support_or_security`, `is_high_value_month_to_month`, and `tenure_group` without target leakage.
- **Stratified Split:** 80% train (`2,000` rows) / 20% test (`500` rows) preserving class proportions.

---

## Actual Model Comparison Results

All results below are **actually measured** from `python -m src.models.train` on the bundled synthetic demonstration dataset (`data/sample/telco_churn_sample.csv`, seed `42`, 5-fold stratified CV, held-out test set `n = 500`, default threshold `0.50`):

| Model | CV ROC-AUC | CV PR-AUC | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | Test PR-AUC | Brier Score | Optimal F1 Thresh | F1 @ Optimal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **0.8793** | **0.7818** | 0.7840 | 0.6533 | 0.8305 | 0.7313 | **0.8659** | 0.7534 | 0.1498 | 0.45 | 0.7373 |
| Random Forest | 0.8760 | 0.7794 | 0.7780 | 0.6500 | 0.8079 | 0.7204 | 0.8596 | **0.7557** | 0.1530 | 0.60 | 0.7292 |
| XGBoost | 0.8743 | 0.7748 | **0.7860** | 0.6535 | **0.8418** | **0.7358** | 0.8587 | 0.7529 | 0.1537 | 0.55 | **0.7379** |
| Gradient Boosting | 0.8743 | 0.7739 | 0.7780 | **0.6854** | 0.6893 | 0.6873 | 0.8525 | 0.7383 | **0.1467** | 0.35 | 0.7259 |
| Decision Tree | 0.8483 | 0.7106 | 0.7620 | 0.6330 | 0.7797 | 0.6987 | 0.8335 | 0.6936 | 0.1677 | 0.60 | 0.7044 |

### Selected Final Model (Post-Calibration)
- **Model:** `Logistic Regression` (selected by highest 5-fold CV ROC-AUC `0.8793` and CV PR-AUC `0.7818`)
- **Probability Calibration:** Sigmoid (`CalibratedClassifierCV`) **applied** — improved Brier score from **`0.1498` -> `0.1394`** and ROC-AUC from **`0.8659` -> `0.8662`**.
- **Test Metrics @ threshold `0.50`:** Accuracy `0.8080`, Precision `0.7396`, Recall `0.7062`, F1-Score `0.7225`, ROC-AUC `0.8662`, PR-AUC `0.7538`, Brier `0.1394`
- **Confusion Matrix @ `0.50`:** TN = `279`, FP = `44`, FN = `52`, TP = `125`
- **Recommended F1-optimal Threshold (`0.30`):** Accuracy `0.7780`, Precision `0.6352`, Recall `0.8757`, F1-Score `0.7363` (TN = `234`, FP = `89`, FN = `22`, TP = `155`)

> *Why did Logistic Regression slightly outperform tree ensembles here?* The synthetic demonstration data uses an additive log-odds structure. On the real IBM Telco dataset, tree-based ensembles (Random Forest, Gradient Boosting, XGBoost) should be re-evaluated automatically by running `python -m src.models.train`.

---

## Survival Analysis Results

Measured from `reports/survival_summary.json` (`n = 2,500`, events = `883`, right-censored = `1,617`):

- **Overall Kaplan-Meier Retention:** 12m = **`80.91%`**, 24m = **`71.08%`**, 36m = **`65.31%`**, 60m = **`57.60%`**
- **Cox Proportional Hazards Concordance Index (C-index):** **`0.8113`**
- **Top Covariate Hazard Ratios:**
  - `Contract_Two year`: `0.1583` (substantially lower hazard vs month-to-month)
  - `Contract_One year`: `0.2794`
  - `PaymentMethod_Electronic check`: `1.4326` (elevated hazard)
  - `InternetService_Fiber optic`: `1.2764`
  - `PaymentMethod_Credit card (automatic)`: `0.8357`
- **Proportional Hazards Check (Schoenfeld residuals, alpha = 0.05):** `3 / 28` features showed evidence of time-varying effects; their hazard ratios should be interpreted as time-averaged associations.
- **Statistically Significant Log-Rank Cohort Tests (p < 0.05):** `Contract`, `InternetService`, `PaymentMethod`, `OnlineSecurity`, `TechSupport`, `Partner` (`p = 0.0254`). Not significant: `gender`, `Dependents`, `SeniorCitizen`, `PaperlessBilling`.

### Survival Limitations
- Customer `tenure` is treated as duration to churn; active accounts are right-censored.
- Snapshot features do not capture time-varying changes (price changes, plan switches, outages).
- Conservative CLTV (`expected_lifetime * MonthlyCharges`) is intended for **relative prioritization**, not guaranteed future revenue.

---

## Explainable AI (SHAP)

Global and per-customer feature attributions are computed via SHAP (`LinearExplainer` for Logistic Regression; `TreeExplainer` for tree-based winners; `KernelExplainer` fallback).

Top global drivers (mean |SHAP| over 250 test samples): `tenure` (`0.609`), `Contract_Month-to-month` (`0.567`), `MonthlyCharges` (`0.513`), `avg_monthly_spend` (`0.512`), `Contract_Two year` (`0.296`), `PaymentMethod_Electronic check` (`0.246`), `num_addon_services` (`0.237`).

> **Important:** SHAP values quantify statistical contributions to model predictions; they do **not** establish causal relationships.

---

## FastAPI Backend Endpoints

Start with:
```bash
uvicorn api.main:app --reload --port 8000
```
Interactive OpenAPI docs: `http://localhost:8000/docs`

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Readiness & active model version check |
| `POST` | `/predict` | Single customer churn probability, risk tier, priority, RAR, recommendations |
| `POST` | `/predict/batch` | JSON batch scoring (up to 1,000 records) |
| `POST` | `/predict/batch/csv` | CSV upload returning enriched downloadable CSV report |
| `POST` | `/explain` | Local SHAP explanation for a single customer |
| `POST` | `/survival` | Cox PH survival curve, cumulative hazard & conservative CLTV |
| `GET` | `/metrics` | Full 5-model leaderboard, threshold sweeps, and calibration stats |
| `GET` | `/metadata` | Active model metadata, dataset source, and feature schema |

---

## Streamlit Dashboard (7 Pages)

Start with:
```bash
streamlit run app/dashboard.py
```

1. **Business Overview** — KPI cards, risk segmentation, 12M revenue-at-risk by contract, top priority accounts.
2. **Customer Analytics** — Interactive Plotly EDA across tenure, monthly charges, contract, payment method, and services.
3. **Individual Churn Prediction** — Form scoring with gauge chart, live local SHAP bar chart, Cox survival/hazard curves, CLTV, and retention actions.
4. **Batch Prediction** — CSV upload, sample template download, threshold slider, risk distribution chart, downloadable report.
5. **Survival Analysis** — Overall Kaplan-Meier curve (95% CI), cohort comparison + log-rank tests, Cox hazard ratio forest plot, PH diagnostics.
6. **Explainable AI** — Global SHAP importance + dataset row-level local explanation explorer.
7. **Model Comparison** — 5-model leaderboard, metric bars, confusion matrix heatmap, and precision/recall/F1 threshold trade-off curve.

---

## Quickstart & Execution Commands

```bash
# 1. Create & activate virtual environment (Python 3.12+ recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic sample dataset (optional; train script auto-generates if absent)
python -m src.data_generator --rows 2500 --seed 42 --output data/sample/telco_churn_sample.csv

# 4. Run reproducible training, evaluation, survival & SHAP pipeline
python -m src.models.train

# 5. Run unit & integration test suite
pytest -v

# 6. Launch FastAPI backend
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 7. Launch Streamlit dashboard (in a second terminal)
streamlit run app/dashboard.py
```

### Docker Deployment

```bash
docker compose up --build
```
- FastAPI: `http://localhost:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`

---

## Security & Artifact Integrity

- **Legacy untrusted pickles (`model.pkl`, `survivemodel.pkl`, `explainer.bz2`) are never loaded.**
- All artifacts are retrained from verified CSVs and protected with a SHA-256 manifest (`artifacts/artifact_manifest.json`) verified prior to loading.
- Thread-safe inference with zero shared mutable plot files.

---

## Attribution & Contributions

This project builds upon the MIT-licensed repository **Customer Survival Analysis and Churn Prediction** by **Arch Desai** (`archd3sai`).
See [ATTRIBUTION.md](ATTRIBUTION.md) for the full breakdown of preserved analytical concepts and new v2.0 contributions by **Suraj Prajapati**, and [CHANGELOG.md](CHANGELOG.md) for release notes.
