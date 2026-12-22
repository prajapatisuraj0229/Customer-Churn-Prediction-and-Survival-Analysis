# Changelog

## [2.0.0] - Customer Churn Intelligence (Suraj Prajapati)

### Added
- Modular ML architecture under `src/` (`preprocessing`, `features`, `models`, `survival`, `explainability`, `evaluation`, `business_intelligence`).
- Schema validation (`validate_dataset`), duplicate detection, deterministic `tenure == 0` cleaning, and leakage-free `Pipeline` + `ColumnTransformer`.
- Synthetic demonstration dataset generator (`src/data_generator.py`) and dataset documentation (`docs/DATASET.md`).
- Reproducible multi-model training and tuning (`src/models/train.py`) comparing Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
- Probability calibration (`CalibratedClassifierCV`) with Brier score gating and configurable decision threshold sweep.
- Enhanced survival analysis (`src/survival/analysis.py`): overall/cohort Kaplan-Meier curves, multivariate log-rank tests, penalized Cox PH regression, hazard ratio 95% CIs, and Schoenfeld residual proportional hazards assumption tests.
- Secure SHA-256 artifact integrity manifest (`src/models/artifact_security.py`).
- Modern SHAP explainer (`src/explainability/shap_explainer.py`) for global and per-customer explanations.
- FastAPI REST backend (`api/main.py`, `api/schemas.py`) with health, single/batch/CSV prediction, explain, survival, metrics, and metadata endpoints.
- Enterprise 7-page Streamlit analytics dashboard (`app/dashboard.py`) with Plotly charts.
- Automated `pytest` unit & integration suite (`tests/`), `Dockerfile`, `docker-compose.yml`, and GitHub Actions CI (`.github/workflows/ci.yml`).
- Upstream attribution (`ATTRIBUTION.md`) and updated `LICENSE`.

### Fixed
- Eliminated form-value string vs integer comparison bugs present in the upstream Flask `app.py`.
- Replaced global shared matplotlib state/plots with thread-safe in-memory Plotly visualizations and stateless API responses.
- Replaced hardcoded `"C:/Data/Telco-Customer-Churn.csv"` paths with environment-configurable paths and automatic sample fallback.
- Removed all runtime loading of legacy untrusted `model.pkl`, `survivemodel.pkl`, and `explainer.bz2` files.
- Upgraded all dependencies from 2019–2020 versions to modern Python 3.12+/3.13-compatible releases.
