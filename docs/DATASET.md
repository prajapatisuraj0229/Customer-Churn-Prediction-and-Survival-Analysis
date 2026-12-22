# Dataset Documentation

## Schema (IBM Telco Customer Churn Format)

The platform expects a CSV file with the following columns:

| Column | Type | Description |
| --- | --- | --- |
| `customerID` | string | Unique customer identifier |
| `gender` | categorical | `Male`, `Female` |
| `SeniorCitizen` | int | `0` (No), `1` (Yes) |
| `Partner` | categorical | `Yes`, `No` |
| `Dependents` | categorical | `Yes`, `No` |
| `tenure` | int | Months the customer has stayed with the company |
| `PhoneService` | categorical | `Yes`, `No` |
| `MultipleLines` | categorical | `Yes`, `No`, `No phone service` |
| `InternetService` | categorical | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity` | categorical | `Yes`, `No`, `No internet service` |
| `OnlineBackup` | categorical | `Yes`, `No`, `No internet service` |
| `DeviceProtection` | categorical | `Yes`, `No`, `No internet service` |
| `TechSupport` | categorical | `Yes`, `No`, `No internet service` |
| `StreamingTV` | categorical | `Yes`, `No`, `No internet service` |
| `StreamingMovies` | categorical | `Yes`, `No`, `No internet service` |
| `Contract` | categorical | `Month-to-month`, `One year`, `Two year` |
| `PaperlessBilling` | categorical | `Yes`, `No` |
| `PaymentMethod` | categorical | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |
| `MonthlyCharges` | float | Current monthly charge amount |
| `TotalCharges` | float | Total charges accumulated to date (blank values for `tenure == 0` are deterministically set to `0.0`) |
| `Churn` | categorical | Target variable (`Yes` / `No`) — required for training only |

## Synthetic Demonstration Dataset

To allow reproducible execution out of the box without redistributing third-party datasets, a synthetic dataset is generated at:

```
data/sample/telco_churn_sample.csv
```

Regenerate it anytime with:

```bash
python -m src.data_generator --rows 2500 --seed 42 --output data/sample/telco_churn_sample.csv
```

## Using the Real IBM Telco Customer Churn Dataset

1. Obtain the public **Telco Customer Churn** dataset (originally published by IBM Sample Data Sets / commonly distributed on Kaggle as `WA_Fn-UseC_-Telco-Customer-Churn.csv`).
2. Save it to:
   ```
   data/Telco-Customer-Churn.csv
   ```
3. Re-run the training pipeline:
   ```bash
   python -m src.models.train
   ```
   The pipeline automatically detects `data/Telco-Customer-Churn.csv`, validates the schema, retrains all five classifiers + Cox PH model, regenerates SHAP summaries, updates SHA-256 artifact checksums, and refreshes `reports/`.

## Data Integrity & Leakage Prevention

- Exact duplicates and duplicate `customerID` values are removed before splitting.
- Missing `TotalCharges` values for `tenure == 0` are set to `0.0`; all other missing numeric/categorical values are imputed strictly inside the Scikit-learn `Pipeline` fit only on training folds.
- Stratified train-test splitting preserves class proportions across train and test sets.
