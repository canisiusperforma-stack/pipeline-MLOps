from __future__ import annotations

import pandas as pd

from data.schema import CLEAN_TARGET_COLUMN
from models.train import train_all_models


def make_split(n=120, offset=0):
    return pd.DataFrame(
        {
            "customerID": [f"C{offset + i}" for i in range(n)],
            "gender": ["Male" if i % 2 else "Female" for i in range(n)],
            "SeniorCitizen": [i % 2 for i in range(n)],
            "Partner": ["Yes" if i % 2 else "No" for i in range(n)],
            "Dependents": ["No"] * n,
            "tenure": list(range(n)),
            "PhoneService": ["Yes"] * n,
            "MultipleLines": ["No"] * n,
            "InternetService": ["DSL"] * n,
            "OnlineSecurity": ["No"] * n,
            "OnlineBackup": ["No"] * n,
            "DeviceProtection": ["No"] * n,
            "TechSupport": ["No"] * n,
            "StreamingTV": ["No"] * n,
            "StreamingMovies": ["No"] * n,
            "Contract": ["Month-to-month"] * n,
            "PaperlessBilling": ["Yes"] * n,
            "PaymentMethod": ["Electronic check"] * n,
            "MonthlyCharges": [float(10 + i) for i in range(n)],
            "TotalCharges": [float(100 + i) for i in range(n)],
            "Churn": ["No"] * n,
            CLEAN_TARGET_COLUMN: [int(i % 4 == 0) for i in range(n)],
        }
    )


def test_train_all_models_selects_on_validation(tmp_path):
    train_path = tmp_path / "train.csv"
    validation_path = tmp_path / "validation.csv"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    make_split(120, offset=0).to_csv(train_path, index=False)
    make_split(40, offset=1000).to_csv(validation_path, index=False)

    summary = train_all_models(
        train_path=train_path,
        validation_path=validation_path,
        models_dir=models_dir,
        reports_dir=reports_dir,
        random_state=42,
        cv_folds=3,
        scoring="f1",
        selection_metric="f1",
        n_jobs=1,
        class_weight="balanced",
        include_baseline=True,
        include_gradient_boosting=True,
        mlflow_enabled=False,
    )

    assert summary["selection_data"] == "validation"
    assert summary["test_used_for_selection"] is False
    assert len(summary["models_compared"]) == 4
    assert (models_dir / "best_model_pipeline.joblib").exists()
    assert (models_dir / "best_preprocessor.joblib").exists()
    assert (models_dir / "best_model_metadata.json").exists()
    assert (reports_dir / "model_comparison.csv").exists()
    assert (reports_dir / "training_summary.json").exists()
