from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES

RANDOM_STATE = 42


def make_synthetic_churn(n: int = 500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, size=n)
    monthly_charges = rng.uniform(18, 118, size=n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20])
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.35, 0.45, 0.20])

    data = {
        "gender": rng.choice(["Male", "Female"], size=n),
        "SeniorCitizen": rng.integers(0, 2, size=n),
        "Partner": rng.choice(["Yes", "No"], size=n),
        "Dependents": rng.choice(["Yes", "No"], size=n),
        "tenure": tenure,
        "PhoneService": rng.choice(["Yes", "No"], size=n, p=[0.9, 0.1]),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], size=n),
        "InternetService": internet_service,
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], size=n),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], size=n),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], size=n),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], size=n),
        "StreamingTV": rng.choice(["Yes", "No", "No internet service"], size=n),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], size=n),
        "Contract": contract,
        "PaperlessBilling": rng.choice(["Yes", "No"], size=n),
        "PaymentMethod": rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n,
        ),
        "MonthlyCharges": monthly_charges,
        "TotalCharges": tenure * monthly_charges,
    }

    df = pd.DataFrame(data)
    score = (
        (tenure < 12).astype(float) * 1.2
        + (monthly_charges > 85).astype(float) * 0.8
        + (contract == "Month-to-month").astype(float) * 0.8
        + rng.normal(0, 0.25, size=n)
    )
    df["churn"] = (score > 1.0).astype(int)
    df["prediction"] = df["churn"].copy()
    df["prediction_probability"] = np.clip(
        0.15 + 0.7 * df["churn"] + rng.normal(0, 0.08, size=n), 0, 1
    )
    return df[
        [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, "churn", "prediction", "prediction_probability"]
    ]


def make_scenarios(reference: pd.DataFrame, n: int = 500) -> dict[str, pd.DataFrame]:
    scenarios: dict[str, pd.DataFrame] = {}

    stable = make_synthetic_churn(n=n, seed=123)
    scenarios["stable_no_drift"] = stable

    numeric_drift = make_synthetic_churn(n=n, seed=124)
    numeric_drift["tenure"] = np.clip(numeric_drift["tenure"] + 24, 0, None)
    numeric_drift["MonthlyCharges"] = numeric_drift["MonthlyCharges"] * 1.35 + 10
    numeric_drift["TotalCharges"] = numeric_drift["tenure"] * numeric_drift["MonthlyCharges"]
    scenarios["numeric_data_drift"] = numeric_drift

    categorical_drift = make_synthetic_churn(n=n, seed=125)
    categorical_drift["Contract"] = "Month-to-month"
    categorical_drift["PaymentMethod"] = "Electronic check"
    categorical_drift["InternetService"] = "Fiber optic"
    scenarios["categorical_data_drift"] = categorical_drift

    missingness_drift = make_synthetic_churn(n=n, seed=126)
    missingness_drift.loc[
        missingness_drift.sample(frac=0.25, random_state=RANDOM_STATE).index, "MonthlyCharges"
    ] = np.nan
    missingness_drift.loc[
        missingness_drift.sample(frac=0.20, random_state=RANDOM_STATE).index, "Contract"
    ] = np.nan
    scenarios["missingness_drift"] = missingness_drift

    concept_drift = make_synthetic_churn(n=n, seed=127)
    concept_drift["prediction"] = 1 - concept_drift["churn"]
    concept_drift["prediction_probability"] = np.clip(
        1 - concept_drift["prediction_probability"], 0, 1
    )
    scenarios["concept_drift_with_true_labels"] = concept_drift

    no_labels = make_synthetic_churn(n=n, seed=128).drop(columns=["churn"])
    no_labels["prediction"] = 1
    no_labels["prediction_probability"] = 0.9
    scenarios["data_drift_without_true_labels"] = no_labels.assign(
        Contract="Month-to-month",
        MonthlyCharges=lambda d: d["MonthlyCharges"] * 1.4,
    )

    small_sample = make_synthetic_churn(n=20, seed=129)
    scenarios["insufficient_sample_no_alert"] = small_sample

    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère scénarios monitoring synthétiques")
    parser.add_argument("--output-dir", type=Path, default=Path("data/monitoring/scenarios"))
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()

    reference = make_synthetic_churn(n=args.n, seed=RANDOM_STATE)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference.to_csv(args.output_dir / "reference.csv", index=False)

    for name, df in make_scenarios(reference, n=args.n).items():
        df.to_csv(args.output_dir / f"{name}.csv", index=False)

    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "reference": str(args.output_dir / "reference.csv"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
