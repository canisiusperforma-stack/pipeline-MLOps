from __future__ import annotations

import numpy as np
import pandas as pd

from data.schema import CLEAN_TARGET_COLUMN, IDENTIFIER_COLUMN, TARGET_COLUMN
from models.model_factory import default_model_specs
from models.train import train_single_model


def make_features(n=80):
    data = {
        IDENTIFIER_COLUMN: [f"C{i}" for i in range(n)],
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
        TARGET_COLUMN: ["No"] * n,
        CLEAN_TARGET_COLUMN: [int(i % 4 == 0) for i in range(n)],
    }
    return pd.DataFrame(data)


def test_default_models():
    names = {spec.name for spec in default_model_specs()}
    assert "logistic_regression" in names
    assert "random_forest" in names
    assert "hist_gradient_boosting" in names
    assert "dummy_most_frequent" in names


def test_train_single_model_pipeline_and_no_leakage():
    df = make_features()
    train = df.iloc[:60].reset_index(drop=True)
    validation = df.iloc[60:].reset_index(drop=True)

    X_train = train.drop(columns=[IDENTIFIER_COLUMN, TARGET_COLUMN, CLEAN_TARGET_COLUMN])
    y_train = train[CLEAN_TARGET_COLUMN].to_numpy().astype(int)
    X_validation = validation.drop(columns=[IDENTIFIER_COLUMN, TARGET_COLUMN, CLEAN_TARGET_COLUMN])
    y_validation = validation[CLEAN_TARGET_COLUMN].to_numpy().astype(int)

    spec = default_model_specs(include_baseline=False, include_gradient_boosting=False)[0]
    spec = type(spec)(name=spec.name, estimator=spec.estimator, param_grid={})

    result = train_single_model(
        spec=spec,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        random_state=42,
        cv_folds=3,
    )

    assert list(result.pipeline.named_steps) == ["preprocessor", "classifier"]
    assert IDENTIFIER_COLUMN not in X_train.columns
    assert TARGET_COLUMN not in X_train.columns
    assert CLEAN_TARGET_COLUMN not in X_train.columns
    assert np.isfinite(result.validation_metrics["f1"])
