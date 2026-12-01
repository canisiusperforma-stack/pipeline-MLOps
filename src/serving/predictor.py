from __future__ import annotations

import numpy as np
import pandas as pd

from serving.model_loader import LoadedModel
from serving.schemas import PredictionRequest


class PredictionError(RuntimeError):
    """Erreur pendant inférence."""


def features_to_frame(features: dict) -> pd.DataFrame:
    """Construit DataFrame 1 ligne. customer_id/Churn/churn exclus."""
    safe_features = {
        k: v
        for k, v in features.items()
        if k not in {"customerID", "Churn", "churn", "customer_id"}
    }
    return pd.DataFrame([safe_features])


def predict_score(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        return np.asarray(probabilities)[:, 1]

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))

    raise PredictionError("Modèle ne supporte ni predict_proba ni decision_function")


def predict_churn(loaded_model: LoadedModel, request: PredictionRequest) -> dict:
    threshold = request.threshold if request.threshold is not None else loaded_model.threshold

    X = features_to_frame(request.features.model_dump())
    score = predict_score(loaded_model.pipeline, X)

    if len(score) != 1 or not np.isfinite(score[0]):
        raise PredictionError("Score modèle invalide")

    probability = float(score[0])
    probability = max(0.0, min(1.0, probability))
    prediction = int(probability >= threshold)

    return {
        "customer_id": request.customer_id,
        "churn_probability": probability,
        "churn_prediction": prediction,
        "threshold": float(threshold),
        "model_name": loaded_model.model_name,
        "model_version": loaded_model.model_version,
        "model_uri": loaded_model.model_uri,
    }
