from __future__ import annotations

import json
import math
import os
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from models.artifacts import json_safe

DEFAULT_MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_MLFLOW_EXPERIMENT_NAME = "customer-churn-prediction"
DEFAULT_MLFLOW_REGISTERED_MODEL_NAME = "customer-churn"
DEFAULT_MLFLOW_MODEL_ALIAS = "champion"

REGISTERED_MODEL_ALIAS = DEFAULT_MLFLOW_MODEL_ALIAS


def mlflow_tracking_uri_from_env(default: str | None = None) -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", default or DEFAULT_MLFLOW_TRACKING_URI)


def mlflow_registry_uri_from_env(default: str | None = None) -> str:
    return os.environ.get("MLFLOW_REGISTRY_URI", default or mlflow_tracking_uri_from_env())


def configure_mlflow(
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
    experiment_name: str | None = None,
) -> None:
    """Configure tracking + registry locaux. Aucun service cloud."""
    uri = tracking_uri or mlflow_tracking_uri_from_env()
    reg_uri = registry_uri or mlflow_registry_uri_from_env(uri)

    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(reg_uri)

    if experiment_name:
        mlflow.set_experiment(experiment_name)


def safe_metric_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_").replace("-", "_")


def flatten_numeric_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, float]:
    """Convertit métriques numériques en metrics MLflow. Ignore None/NaN."""
    output: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            numeric = float(value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            numeric = float(value)
        else:
            continue

        if not math.isfinite(numeric):
            continue

        metric_name = safe_metric_name(f"{prefix}.{key}" if prefix else key)
        output[metric_name] = numeric

    return output


def safe_param_value(value: Any) -> str | int | float:
    if value is None:
        return "None"
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=json_safe)


def log_params(params: dict[str, Any]) -> None:
    safe_params = {safe_metric_name(k): safe_param_value(v) for k, v in params.items()}
    mlflow.log_params(safe_params)


def log_metrics(metrics: dict[str, float]) -> None:
    if metrics:
        mlflow.log_metrics(metrics)


def model_signature(pipeline: Pipeline, X_example: pd.DataFrame):
    X_sample = X_example.head(5).copy()
    prediction = pipeline.predict(X_sample)
    return infer_signature(X_sample, prediction)


def log_pipeline_model(
    pipeline: Pipeline,
    artifact_path: str,
    X_example: pd.DataFrame,
    registered_model_name: str | None,
) -> Any:
    """Log modèle scikit-learn complet + signature + input_example."""
    X_sample = X_example.head(5).copy()
    signature = model_signature(pipeline, X_sample)

    model_info = mlflow.sklearn.log_model(
        sk_model=pipeline,
        name=artifact_path,
        signature=signature,
        input_example=X_sample,
        registered_model_name=registered_model_name,
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )
    return model_info


def get_registered_model_version(model_info: Any) -> str | None:
    version = getattr(model_info, "registered_model_version", None)
    if version is not None:
        return str(version)

    # Compatibilité versions MLflow
    registered = getattr(model_info, "registered_model", None)
    version = getattr(registered, "version", None)
    if version is not None:
        return str(version)

    return None


def promote_model_version(
    model_name: str,
    version: str | int,
    alias: str = DEFAULT_MLFLOW_MODEL_ALIAS,
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
) -> dict[str, str]:
    """Assigne alias champion / production / challenger à une version."""
    configure_mlflow(tracking_uri=tracking_uri, registry_uri=registry_uri)
    client = MlflowClient()

    version = str(version)
    client.set_registered_model_alias(model_name, alias, version)

    return {
        "registered_model_name": model_name,
        "registered_model_version": version,
        "alias": alias,
        "model_uri": f"models:/{model_name}@{alias}",
        "versioned_model_uri": f"models:/{model_name}/{version}",
    }


def register_existing_model(
    model_uri: str,
    model_name: str,
    alias: str | None = None,
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
) -> dict[str, str]:
    """Enregistre un artefact déjà loggé dans le Model Registry."""
    configure_mlflow(tracking_uri=tracking_uri, registry_uri=registry_uri)

    model_version = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = str(model_version.version)

    result = {
        "registered_model_name": model_name,
        "registered_model_version": version,
        "model_uri": f"models:/{model_name}/{version}",
    }

    if alias:
        result.update(promote_model_version(model_name, version, alias=alias))

    return result


def model_uri_for_alias(model_name: str, alias: str = DEFAULT_MLFLOW_MODEL_ALIAS) -> str:
    return f"models:/{model_name}@{alias}"


def model_uri_for_version(model_name: str, version: str | int) -> str:
    return f"models:/{model_name}/{version}"


def load_registered_model(
    model_name: str = DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
    alias: str | None = DEFAULT_MLFLOW_MODEL_ALIAS,
    version: str | int | None = None,
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
):
    """Charge modèle depuis MLflow Registry. alias=champion ou version explicite."""
    configure_mlflow(tracking_uri=tracking_uri, registry_uri=registry_uri)

    if version is not None:
        model_uri = model_uri_for_version(model_name, version)
    elif alias:
        model_uri = model_uri_for_alias(model_name, alias)
    else:
        model_uri = f"models:/{model_name}/latest"

    return mlflow.sklearn.load_model(model_uri)


def load_registered_pyfunc(
    model_name: str = DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
    alias: str | None = DEFAULT_MLFLOW_MODEL_ALIAS,
    version: str | int | None = None,
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
):
    """Charge flavor pyfunc pour inférence portable."""
    configure_mlflow(tracking_uri=tracking_uri, registry_uri=registry_uri)

    if version is not None:
        model_uri = model_uri_for_version(model_name, version)
    elif alias:
        model_uri = model_uri_for_alias(model_name, alias)
    else:
        model_uri = f"models:/{model_name}/latest"

    return mlflow.pyfunc.load_model(model_uri)


def list_model_versions(
    model_name: str = DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
) -> list[dict[str, Any]]:
    configure_mlflow(tracking_uri=tracking_uri, registry_uri=registry_uri)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{model_name}'")
    return [
        {
            "name": version.name,
            "version": version.version,
            "status": version.status,
            "run_id": version.run_id,
            "source": version.source,
            "aliases": list(getattr(version, "aliases", []) or []),
        }
        for version in versions
    ]
