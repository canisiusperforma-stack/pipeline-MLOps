from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pydantic import SecretStr


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServingConfig:
    app_name: str = "Customer Churn MLOps API"
    app_version: str = "0.1.0"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    model_source: str = "mlflow"  # mlflow | local
    model_uri: str | None = None
    model_path: Path = Path("models/best_model_pipeline.joblib")

    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_registry_uri: str | None = None
    mlflow_registered_model_name: str = "customer-churn"
    mlflow_model_alias: str = "champion"
    mlflow_model_version: str | None = None

    model_name: str = "customer-churn"
    default_threshold: float = 0.5
    model_threshold_path: Path = Path("models/best_model_metadata.json")

    api_key: SecretStr | None = None
    cors_allow_origins: list[str] | None = None

    @classmethod
    def from_env(cls) -> ServingConfig:
        api_key_raw = os.environ.get("API_KEY")
        cors_raw = os.environ.get("CORS_ALLOW_ORIGINS", "")
        cors = [origin.strip() for origin in cors_raw.split(",") if origin.strip()] or None

        mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        model_uri = os.environ.get("MODEL_URI")
        model_source = os.environ.get("MODEL_SOURCE", "mlflow").lower()

        return cls(
            app_name=os.environ.get("APP_NAME", cls.app_name),
            app_version=os.environ.get("APP_VERSION", cls.app_version),
            host=os.environ.get("HOST", cls.host),
            port=int(os.environ.get("PORT", cls.port)),
            log_level=os.environ.get("LOG_LEVEL", cls.log_level),
            model_source=model_source,
            model_uri=model_uri,
            model_path=Path(os.environ.get("MODEL_PATH", str(cls.model_path))),
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_registry_uri=os.environ.get("MLFLOW_REGISTRY_URI", mlflow_tracking_uri),
            mlflow_registered_model_name=os.environ.get(
                "MLFLOW_REGISTERED_MODEL_NAME", "customer-churn"
            ),
            mlflow_model_alias=os.environ.get("MLFLOW_MODEL_ALIAS", "champion"),
            # `MLFLOW_MODEL_VERSION` est la variable canonique ; `MODEL_VERSION` reste un alias.
            mlflow_model_version=os.environ.get("MLFLOW_MODEL_VERSION")
            or os.environ.get("MODEL_VERSION"),
            model_name=os.environ.get("MODEL_NAME", "customer-churn"),
            default_threshold=float(os.environ.get("DEFAULT_THRESHOLD", cls.default_threshold)),
            model_threshold_path=Path(
                os.environ.get("MODEL_THRESHOLD_PATH", str(cls.model_threshold_path))
            ),
            api_key=SecretStr(api_key_raw) if api_key_raw else None,
            cors_allow_origins=cors,
        )


def api_key_value(config: ServingConfig) -> str | None:
    return config.api_key.get_secret_value() if config.api_key else None
