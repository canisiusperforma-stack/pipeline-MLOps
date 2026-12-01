from __future__ import annotations

from dataclasses import replace

import numpy as np
from fastapi.testclient import TestClient
from pydantic import SecretStr

import serving.api as serving_api
from serving.model_loader import LoadedModel

VALID_FEATURES = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 358.2,
}


class MockPipeline:
    def __init__(self, probability: float = 0.73):
        self.probability = probability
        self.predict_calls = []
        self.fit_called = False

    def predict_proba(self, X):
        self.predict_calls.append(X)
        return np.array([[1 - self.probability, self.probability]])

    def predict(self, X):
        return np.array([int(self.probability >= 0.5)])

    def fit(self, X, y):
        self.fit_called = True
        return self


def make_loaded_model(pipeline=None) -> LoadedModel:
    return LoadedModel(
        pipeline=pipeline or MockPipeline(),
        model_name="customer-churn",
        model_version="1",
        model_uri="models:/customer-churn@champion",
        model_source="mlflow",
        threshold=0.5,
    )


def make_client(monkeypatch, loaded_model=None, config=None):
    loaded = loaded_model or make_loaded_model()
    monkeypatch.setattr(serving_api, "load_model", lambda cfg: loaded)
    if config is not None:
        monkeypatch.setattr(serving_api, "config", config)
    return TestClient(serving_api.app), loaded


def test_health(monkeypatch):
    client, loaded = make_client(monkeypatch)
    with client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "customer-churn"
    assert body["model_version"] == "1"
    assert body["model_uri"] == "models:/customer-churn@champion"


def test_predict_valid(monkeypatch):
    pipeline = MockPipeline(probability=0.73)
    loaded = make_loaded_model(pipeline)
    client, _ = make_client(monkeypatch, loaded_model=loaded)

    with client:
        response = client.post(
            "/predict",
            json={"customer_id": "C-1", "features": VALID_FEATURES},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["customer_id"] == "C-1"
    assert body["churn_probability"] == 0.73
    assert body["churn_prediction"] == 1
    assert body["threshold"] == 0.5
    assert body["model_name"] == "customer-churn"
    assert body["model_version"] == "1"
    assert len(pipeline.predict_calls) == 1
    assert pipeline.fit_called is False
    assert "customer_id" not in pipeline.predict_calls[0].columns
    assert "customerID" not in pipeline.predict_calls[0].columns


def test_predict_threshold_override(monkeypatch):
    loaded = make_loaded_model(MockPipeline(probability=0.4))
    client, _ = make_client(monkeypatch, loaded_model=loaded)

    with client:
        response = client.post(
            "/predict",
            json={"features": VALID_FEATURES, "threshold": 0.3},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["threshold"] == 0.3
    assert body["churn_prediction"] == 1


def test_predict_allows_total_charges_null(monkeypatch):
    client, _ = make_client(monkeypatch)
    features = {**VALID_FEATURES, "TotalCharges": None}

    with client:
        response = client.post("/predict", json={"features": features})

    assert response.status_code == 200


def test_predict_rejects_missing_feature(monkeypatch):
    client, _ = make_client(monkeypatch)
    features = {k: v for k, v in VALID_FEATURES.items() if k != "tenure"}

    with client:
        response = client.post("/predict", json={"features": features})

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_predict_rejects_invalid_categorical(monkeypatch):
    client, _ = make_client(monkeypatch)
    features = {**VALID_FEATURES, "Contract": "Nope"}

    with client:
        response = client.post("/predict", json={"features": features})

    assert response.status_code == 422


def test_predict_rejects_negative_numbers(monkeypatch):
    client, _ = make_client(monkeypatch)
    features = {**VALID_FEATURES, "MonthlyCharges": -1}

    with client:
        response = client.post("/predict", json={"features": features})

    assert response.status_code == 422


def test_predict_rejects_unknown_extra_feature(monkeypatch):
    client, _ = make_client(monkeypatch)
    features = {**VALID_FEATURES, "unknown": "x"}

    with client:
        response = client.post("/predict", json={"features": features})

    assert response.status_code == 422


def test_predict_rejects_leakage_fields(monkeypatch):
    client, _ = make_client(monkeypatch)
    features = {**VALID_FEATURES, "Churn": "Yes", "customerID": "X"}

    with client:
        response = client.post("/predict", json={"features": features})

    assert response.status_code == 422


def test_openapi_swagger(monkeypatch):
    client, _ = make_client(monkeypatch)

    with client:
        docs = client.get("/docs")
        openapi = client.get("/openapi.json")

    assert docs.status_code == 200
    assert openapi.status_code == 200
    assert openapi.json()["info"]["title"] == "Customer Churn MLOps API"


def test_optional_api_key(monkeypatch):
    config = replace(serving_api.config, api_key=SecretStr("secret"))
    client, _ = make_client(monkeypatch, config=config)

    with client:
        no_key = client.post("/predict", json={"features": VALID_FEATURES})
        with_key = client.post(
            "/predict",
            json={"features": VALID_FEATURES},
            headers={"X-API-Key": "secret"},
        )

    assert no_key.status_code == 401
    assert with_key.status_code == 200
