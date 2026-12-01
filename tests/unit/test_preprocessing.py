from __future__ import annotations

import numpy as np
import pandas as pd

from data.schema import CLEAN_TARGET_COLUMN, IDENTIFIER_COLUMN, TARGET_COLUMN
from features.preprocessing import (
    build_preprocessor,
    feature_columns,
    fit_transform_train_only,
    split_xy,
)

CATEGORICAL = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def make_features(n=20):
    data = {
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
        TARGET_COLUMN: ["No"] * n,
        CLEAN_TARGET_COLUMN: [i % 2 for i in range(n)],
    }
    return pd.DataFrame(data)


def test_feature_columns_exclude_leakage():
    df = make_features()
    features = feature_columns(df)
    assert IDENTIFIER_COLUMN not in features
    assert TARGET_COLUMN not in features
    assert CLEAN_TARGET_COLUMN not in features


def test_split_xy_excludes_target_and_identifier():
    df = make_features()
    X, y = split_xy(df)
    assert IDENTIFIER_COLUMN not in X.columns
    assert TARGET_COLUMN not in X.columns
    assert CLEAN_TARGET_COLUMN not in X.columns
    assert len(y) == len(X)


def test_preprocessor_output_is_numeric_finite():
    df = make_features()
    X, _ = split_xy(df)
    preprocessor = build_preprocessor()
    X_train, X_val, X_test = fit_transform_train_only(preprocessor, X, X, X)
    assert np.isfinite(X_train).all()
    assert np.isfinite(X_val).all()
    assert np.isfinite(X_test).all()
    assert len(preprocessor.get_feature_names_out()) > len(X.columns)


def test_numeric_imputation_learned_on_train_only():
    df = make_features(10)
    X, _ = split_xy(df)
    X_train = X.copy()
    X_validation = X.copy()
    X_train.loc[0, "MonthlyCharges"] = np.nan
    X_validation.loc[0, "MonthlyCharges"] = 999999.0

    preprocessor = build_preprocessor()
    X_train_t, X_validation_t, _ = fit_transform_train_only(preprocessor, X_train, X_validation, X)

    numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    assert numeric_imputer.statistics_[2] < 100  # median MonthlyCharges from train
    assert X_validation_t is not None
