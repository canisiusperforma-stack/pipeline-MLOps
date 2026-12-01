from __future__ import annotations

import joblib
import pandas as pd

from data.schema import CLEAN_TARGET_COLUMN
from models.evaluate import evaluate_saved_model
from models.train import train_single_model


def make_features(n=60):
    return pd.DataFrame(
        {
            "customerID": [f"C{i}" for i in range(n)],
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


def test_independent_evaluation(tmp_path):
    from models.model_factory import default_model_specs

    df = make_features()
    train = df.iloc[:40].reset_index(drop=True)
    test = df.iloc[40:].reset_index(drop=True)

    X_train = train.drop(columns=["customerID", "Churn", CLEAN_TARGET_COLUMN])
    y_train = train[CLEAN_TARGET_COLUMN].to_numpy().astype(int)
    X_val = test.drop(columns=["customerID", "Churn", CLEAN_TARGET_COLUMN])
    y_val = test[CLEAN_TARGET_COLUMN].to_numpy().astype(int)

    spec = default_model_specs(include_baseline=False, include_gradient_boosting=False)[0]
    spec = type(spec)(name=spec.name, estimator=spec.estimator, param_grid={})

    result = train_single_model(
        spec=spec,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_val,
        y_validation=y_val,
        random_state=42,
        cv_folds=3,
    )

    model_path = tmp_path / "pipeline.joblib"
    joblib.dump(result.pipeline, model_path)

    test_path = tmp_path / "test.csv"
    test.to_csv(test_path, index=False)

    output_dir = tmp_path / "eval"
    evaluation = evaluate_saved_model(
        model_path=model_path,
        data_path=test_path,
        output_dir=output_dir,
        threshold=result.threshold,
    )

    assert (output_dir / "evaluation_metrics.json").exists()
    assert (output_dir / "confusion_matrix.csv").exists()
    assert (output_dir / "misclassified.csv").exists()
    assert evaluation["metrics"]["n_samples"] == len(test)
