"""Generate a realistic synthetic telecom churn dataset following the exact
IBM Telco Customer Churn schema for reproducible demonstration and testing.

NOTE: This synthetic dataset is provided solely so the platform runs end-to-end
out of the box without redistributing proprietary datasets. Users should replace
or supplement it with the real Telco Customer Churn CSV (see docs/DATASET.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_telco_data(
    n_samples: int = 2500,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic synthetic telecom customer records with churn labels."""
    rng = np.random.default_rng(seed)

    customer_id = [f"SYN-{i + 1:05d}" for i in range(n_samples)]
    gender = rng.choice(["Male", "Female"], size=n_samples)
    senior = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.50, 0.50]),
        rng.choice(["Yes", "No"], size=n_samples, p=[0.12, 0.88]),
    )

    # Contract & tenure relationship (realistic clustering)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.21, 0.24],
    )

    tenure = np.zeros(n_samples, dtype=int)
    for i, c in enumerate(contract):
        if c == "Month-to-month":
            tenure[i] = int(np.clip(rng.exponential(scale=18) + 1, 0, 72))
        elif c == "One year":
            tenure[i] = int(np.clip(rng.normal(loc=42, scale=18), 1, 72))
        else:
            tenure[i] = int(np.clip(rng.normal(loc=56, scale=14), 6, 72))

    phone_service = rng.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.46, 0.54]),
    )

    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_samples,
        p=[0.44, 0.34, 0.22],
    )

    def _internet_addon(p_yes: float) -> np.ndarray:
        return np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n_samples, p=[p_yes, 1.0 - p_yes]),
        )

    # Longer-tenure customers adopt protective add-ons more frequently
    online_security = _internet_addon(0.36)
    online_backup = _internet_addon(0.44)
    device_protection = _internet_addon(0.44)
    tech_support = _internet_addon(0.37)
    streaming_tv = _internet_addon(0.49)
    streaming_movies = _internet_addon(0.50)

    paperless = rng.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_method = np.where(
        contract == "Month-to-month",
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_samples,
            p=[0.46, 0.22, 0.16, 0.16],
        ),
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_samples,
            p=[0.16, 0.18, 0.33, 0.33],
        ),
    )

    # Realistic monthly charges derived from subscribed services
    monthly = np.full(n_samples, 18.0, dtype=float)
    monthly += np.where(phone_service == "Yes", 12.0, 0.0)
    monthly += np.where(multiple_lines == "Yes", 6.0, 0.0)
    monthly += np.where(internet_service == "DSL", 25.0, 0.0)
    monthly += np.where(internet_service == "Fiber optic", 48.0, 0.0)
    for addon, fee in [
        (online_security, 5.0),
        (online_backup, 5.0),
        (device_protection, 5.0),
        (tech_support, 5.0),
        (streaming_tv, 10.0),
        (streaming_movies, 10.0),
    ]:
        monthly += np.where(addon == "Yes", fee, 0.0)
    monthly += rng.normal(0.0, 3.5, size=n_samples)
    monthly = np.round(np.clip(monthly, 18.25, 118.75), 2)

    # TotalCharges with slight billing variance; blank strings for a few tenure==0 rows
    noise = rng.normal(1.0, 0.03, size=n_samples)
    total_charges = np.round(np.maximum(0.0, monthly * tenure * noise), 2)
    total_charges_str = total_charges.astype(str)
    # Introduce a small realistic fraction of blank TotalCharges where tenure == 0
    zero_idx = np.where(tenure == 0)[0]
    if len(zero_idx) > 0:
        total_charges_str[zero_idx] = " "

    # Latent churn log-odds reflecting well-known telecom attrition drivers
    logit = (
        -0.55
        - 0.042 * tenure
        + 0.022 * (monthly - 60.0)
        + np.where(contract == "Month-to-month", 1.10, 0.0)
        - np.where(contract == "One year", 0.55, 0.0)
        - np.where(contract == "Two year", 1.40, 0.0)
        + np.where(internet_service == "Fiber optic", 0.72, 0.0)
        - np.where(internet_service == "No", 0.65, 0.0)
        + np.where(payment_method == "Electronic check", 0.55, 0.0)
        + np.where(senior == 1, 0.30, 0.0)
        - np.where(partner == "Yes", 0.22, 0.0)
        - np.where(dependents == "Yes", 0.28, 0.0)
        - np.where(tech_support == "Yes", 0.45, 0.0)
        - np.where(online_security == "Yes", 0.42, 0.0)
        + np.where(paperless == "Yes", 0.22, 0.0)
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    churn_prob = _sigmoid(logit)
    churn = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly,
            "TotalCharges": total_charges_str,
            "Churn": churn,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Telco churn dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/sample/telco_churn_sample.csv"),
        help="Output CSV path.",
    )
    parser.add_argument("--rows", type=int, default=2500, help="Number of rows.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    df = generate_synthetic_telco_data(n_samples=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    churn_rate = (df["Churn"] == "Yes").mean()
    print(f"Generated {len(df)} synthetic records at {args.output} (churn rate: {churn_rate:.2%})")


if __name__ == "__main__":
    main()
