from __future__ import annotations

from data.schema import CLEAN_TARGET_COLUMN
from models.mlflow_integration import load_registered_model
from models.train import train_all_models


def make_split(n=120, offset=0):
    import pandas as pd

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


def test_train_all_models_logs_mlflow_and_registers_champion(tmp_path):
    train_path = tmp_path / "train.csv"
    validation_path = tmp_path / "validation.csv"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    registered_model_name = "customer-churn-test"

    train_df = make_split(120, offset=0)
    validation_df = make_split(40, offset=1000)
    train_df.to_csv(train_path, index=False)
    validation_df.to_csv(validation_path, index=False)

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
        mlflow_enabled=True,
        mlflow_tracking_uri=tracking_uri,
        mlflow_registry_uri=tracking_uri,
        mlflow_experiment_name="customer-churn-test",
        mlflow_registered_model_name=registered_model_name,
        mlflow_model_alias="champion",
    )

    assert summary["mlflow_enabled"] is True
    assert summary["mlflow_registered_model_name"] == registered_model_name
    assert summary["mlflow_model_alias"] == "champion"
    assert summary["mlflow_model_uri"] == f"models:/{registered_model_name}@champion"
    assert summary["mlflow_best_model_version"] is not None
    assert summary["mlflow_best_model_run_id"] is not None
    assert (tmp_path / "mlflow.db").exists()
    assert (reports_dir / "mlflow_model_registry.json").exists()

    model = load_registered_model(
        model_name=registered_model_name,
        alias="champion",
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )
    X = validation_df.drop(columns=["customerID", "Churn", CLEAN_TARGET_COLUMN])
    predictions = model.predict(X)
    assert len(predictions) == len(validation_df)
