# Attribution & Upstream Credits

## Upstream Repository

This project (`customer-churn-intelligence`) builds upon and substantially re-engineers:

- **Original Project:** Customer Survival Analysis and Churn Prediction
- **Original Author:** Arch Desai (`archd3sai`)
- **Upstream License:** MIT License (Copyright (c) 2020 Arch Desai) — preserved in `LICENSE` and `LICENSE.md`

### Analytical Concepts Preserved from Upstream

- Telecom customer churn exploratory data analysis patterns (tenure, contract, payment method, internet service add-ons).
- Random Forest churn classification with class imbalance handling.
- Kaplan-Meier survival curves and cohort-level log-rank tests.
- Cox Proportional Hazards survival regression and survival/hazard curve plotting.
- Conservative customer lifetime value (CLTV) estimation using a survival probability cutoff.
- SHAP-based feature impact explainability.

### Security Note on Legacy Artifacts

The original repository shipped pre-serialized binaries (`model.pkl`, `survivemodel.pkl`, `explainer.bz2`). In this rebuilt platform:

- **None of those untrusted legacy files are loaded or executed.**
- All models and explainers are retrained cleanly from verified CSV datasets using reproducible scripts (`src/models/train.py`).
- Newly generated artifacts are protected by a SHA-256 integrity manifest (`artifacts/artifact_manifest.json`) verified prior to deserialization.

## New Contributions by Suraj Prajapati (v2.0.0)

- End-to-end modular Python architecture (`src/`, `api/`, `app/`, `tests/`, `docs/`).
- Reusable Scikit-learn `Pipeline` + `ColumnTransformer` preprocessing with schema validation, duplicate detection, leakage prevention, and domain feature engineering.
- Synthetic demonstration dataset generator following the IBM Telco schema.
- Multi-model benchmark and hyperparameter tuning across 5 algorithms (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost) with probability calibration and threshold optimization.
- Full evaluation suite (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, confusion matrix).
- Enhanced survival analysis with Cox PH penalization, hazard ratio confidence intervals, and Schoenfeld residual proportional hazards assumption checks.
- Modern SHAP explainability supporting global importance and local customer explanations without legacy `bz2` files.
- Business intelligence layer (configurable risk segmentation, retention priority scoring, rule-based retention recommendations, revenue-at-risk estimation).
- Production FastAPI backend with Pydantic validation, single/batch/CSV scoring, explainability, survival curves, metrics, and metadata endpoints.
- Enterprise 7-page Streamlit dashboard with interactive Plotly visualizations.
- Unit & integration test suite, Dockerfile, docker-compose.yml, GitHub Actions CI, structured logging, and comprehensive documentation.
