from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
from mlflow import MlflowClient

from serving.config import ServingConfig

logger = logging.getLogger(__name__)


class ModelLoadingError(RuntimeError):
    """Erreur de chargement modèle au démarrage."""


@dataclass
class LoadedModel:
    pipeline: Any
    model_name: str
    model_version: str | None
    model_uri: str
    model_source: str
    threshold: float


def _read_json(path: Path) -> dict:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Impossible de lire metadata %s: %s", path, exc)
    return {}


def _threshold_from_metadata(config: ServingConfig) -> float:
    metadata = _read_json(config.model_threshold_path)
    value = metadata.get("threshold", config.default_threshold)
    try:
        return float(value)
    except (TypeError, ValueError):
        return config.default_threshold


def _mlflow_model_uri(config: ServingConfig) -> str:
    if config.model_uri:
        return config.model_uri

    name = config.mlflow_registered_model_name
    if config.mlflow_model_version:
        return f"models:/{name}/{config.mlflow_model_version}"
    return f"models:/{name}@{config.mlflow_model_alias}"


def _mlflow_version(config: ServingConfig, model_uri: str) -> str | None:
    try:
        client = MlflowClient(
            tracking_uri=config.mlflow_tracking_uri,
            registry_uri=config.mlflow_registry_uri or config.mlflow_tracking_uri,
        )

        name = config.mlflow_registered_model_name

        if config.mlflow_model_version:
            version = client.get_model_version(name, config.mlflow_model_version)
            return str(version.version)

        if config.mlflow_model_alias and not config.model_uri:
            version = client.get_model_version_by_alias(name, config.mlflow_model_alias)
            return str(version.version)

        if model_uri.startswith(f"models:/{name}/"):
            version = model_uri.rsplit("/", 1)[-1]
            if version != "latest":
                return version

        latest_versions = client.get_latest_versions(name)
        if latest_versions:
            return str(max(int(v.version) for v in latest_versions))

    except Exception as exc:  # noqa: BLE001
        logger.warning("Version MLflow indisponible: %s", exc)

    return None


def load_model(config: ServingConfig) -> LoadedModel:
    """Charge le modèle UNE FOIS au démarrage. Ne réentraîne jamais."""
    threshold = _threshold_from_metadata(config)
    model_source = config.model_source.lower()

    try:
        if model_source == "local":
            if not config.model_path.exists():
                raise ModelLoadingError(f"Modèle local introuvable: {config.model_path}")

            pipeline = joblib.load(config.model_path)
            model_uri = str(config.model_path.resolve())
            model_name = config.model_name
            model_version = None

        elif model_source == "mlflow":
            mlflow.set_tracking_uri(config.mlflow_tracking_uri)
            mlflow.set_registry_uri(config.mlflow_registry_uri or config.mlflow_tracking_uri)

            model_uri = _mlflow_model_uri(config)
            logger.info("Chargement modèle MLflow: %s", model_uri)

            pipeline = mlflow.sklearn.load_model(model_uri)
            model_name = config.mlflow_registered_model_name
            model_version = _mlflow_version(config, model_uri)

        else:
            raise ModelLoadingError(f"MODEL_SOURCE inconnu: {config.model_source}")

    except Exception as exc:  # noqa: BLE001
        raise ModelLoadingError(f"Impossible de charger le modèle ({model_source}): {exc}") from exc

    if not hasattr(pipeline, "predict"):
        raise ModelLoadingError("Artefact chargé n'est pas un modèle scikit-learn avec predict()")

    logger.info(
        "Modèle chargé source=%s name=%s version=%s uri=%s threshold=%s",
        model_source,
        model_name,
        model_version,
        model_uri,
        threshold,
    )

    return LoadedModel(
        pipeline=pipeline,
        model_name=model_name,
        model_version=model_version,
        model_uri=model_uri,
        model_source=model_source,
        threshold=threshold,
    )
