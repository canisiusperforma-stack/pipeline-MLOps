from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from features.preprocessing import build_preprocessor
from models.model_factory import logistic_regression_spec
from models.reproducibility import set_global_seed


def make_xy(n=60):
    X = pd.DataFrame(
        {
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
        }
    )
    y = np.array([int(i % 4 == 0) for i in range(n)])
    return X, y


def build_fitted(random_state=42):
    set_global_seed(random_state)
    X, y = make_xy()
    spec = logistic_regression_spec(random_state=random_state)
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("classifier", clone(spec.estimator)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline, X


def test_reproducible_training_same_seed():
    pipeline_a, X = build_fitted(42)
    pipeline_b, _ = build_fitted(42)

    pred_a = pipeline_a.predict_proba(X)[:, 1]
    pred_b = pipeline_b.predict_proba(X)[:, 1]

    assert np.allclose(pred_a, pred_b)
