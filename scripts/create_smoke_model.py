from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data.schema import CATEGORICAL_FEATURES, CLEAN_TARGET_COLUMN, NUMERIC_FEATURES
from features.preprocessing import build_preprocessor

RANDOM_STATE = 42


def make_synthetic_churn(n: int = 240) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(RANDOM_STATE)
    tenure = rng.integers(0, 72, size=n)
    monthly_charges = rng.uniform(18, 118, size=n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n)
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=n)

    data = {
        "gender": rng.choice(["Male", "Female"], size=n),
        "SeniorCitizen": rng.integers(0, 2, size=n),
        "Partner": rng.choice(["Yes", "No"], size=n),
        "Dependents": rng.choice(["Yes", "No"], size=n),
        "tenure": tenure,
        "PhoneService": rng.choice(["Yes", "No"], size=n),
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

    X = pd.DataFrame(data)
    y = (tenure < 12).astype(int)

    expected = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = X[[col for col in expected if col in X.columns]]
    return X, y


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crée un modèle smoke test local pour Docker CI")
    parser.add_argument("--output", type=Path, default=Path("models/best_model_pipeline.joblib"))
    parser.add_argument("--metadata", type=Path, default=Path("models/best_model_metadata.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    X, y = make_synthetic_churn()
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )
    pipeline.fit(X, y)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, args.output)
    args.metadata.write_text(
        json.dumps(
            {
                "model_name": "customer-churn",
                "model_version": "ci-smoke",
                "model_uri": "local-ci-smoke",
                "model_source": "local",
                "threshold": 0.5,
                CLEAN_TARGET_COLUMN: None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
