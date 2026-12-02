from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from models.mlflow_integration import (
    DEFAULT_MLFLOW_EXPERIMENT_NAME,
    DEFAULT_MLFLOW_MODEL_ALIAS,
    DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
    DEFAULT_MLFLOW_TRACKING_URI,
)
from models.train import load_training_config, train_all_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraîne et compare plusieurs modèles Customer Churn"
    )
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--validation-path", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("params.yaml"))
    parser.add_argument("--random-state", type=int, default=None)
    parser.add_argument("--cv-folds", type=int, default=None)
    parser.add_argument("--scoring", type=str, default=None)
    parser.add_argument("--selection-metric", type=str, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--class-weight", type=str, default=None)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--no-gradient-boosting", action="store_true")
    parser.add_argument("--mlflow-tracking-uri", type=str, default=None)
    parser.add_argument("--mlflow-registry-uri", type=str, default=None)
    parser.add_argument("--mlflow-experiment-name", type=str, default=None)
    parser.add_argument("--mlflow-registered-model-name", type=str, default=None)
    parser.add_argument("--mlflow-model-alias", type=str, default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args()


def load_yaml_params(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def main() -> None:
    args = parse_args()

    config_path = args.config
    if config_path and config_path.suffix == ".json":
        config = load_training_config(config_path)
    else:
        config = load_yaml_params(config_path)

    model_config = config.get("model", config)
    mlflow_config = config.get("mlflow", config)

    # Compatibilité avec ancien configs/training.json flat + nouveau params.yaml model.*
    if not model_config:
        model_config = config

    mlflow_enabled = not args.no_mlflow and mlflow_config.get(
        "enabled",
        mlflow_config.get("mlflow_enabled", True),
    )

    summary = train_all_models(
        train_path=args.train_path
        or Path(model_config.get("train_path", "data/processed/train.csv")),
        validation_path=args.validation_path
        or Path(model_config.get("validation_path", "data/processed/validation.csv")),
        models_dir=args.models_dir or Path(model_config.get("models_dir", "models")),
        reports_dir=args.reports_dir
        or Path(model_config.get("reports_dir", "reports/metrics/training")),
        random_state=args.random_state
        if args.random_state is not None
        else model_config.get("random_state", 42),
        cv_folds=args.cv_folds if args.cv_folds is not None else model_config.get("cv_folds", 3),
        scoring=args.scoring or model_config.get("scoring", "f1"),
        selection_metric=args.selection_metric or model_config.get("selection_metric", "f1"),
        n_jobs=args.n_jobs if args.n_jobs is not None else model_config.get("n_jobs", 1),
        class_weight=args.class_weight or model_config.get("class_weight", "balanced"),
        include_baseline=not args.no_baseline and model_config.get("include_baseline", True),
        include_gradient_boosting=not args.no_gradient_boosting
        and model_config.get("include_gradient_boosting", True),
        mlflow_enabled=mlflow_enabled,
        mlflow_tracking_uri=args.mlflow_tracking_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or mlflow_config.get(
            "tracking_uri",
            mlflow_config.get("mlflow_tracking_uri", DEFAULT_MLFLOW_TRACKING_URI),
        ),
        mlflow_registry_uri=args.mlflow_registry_uri
        or os.environ.get("MLFLOW_REGISTRY_URI")
        or mlflow_config.get("registry_uri", mlflow_config.get("mlflow_registry_uri")),
        mlflow_experiment_name=args.mlflow_experiment_name
        or os.environ.get("MLFLOW_EXPERIMENT_NAME")
        or mlflow_config.get(
            "experiment_name",
            mlflow_config.get("mlflow_experiment_name", DEFAULT_MLFLOW_EXPERIMENT_NAME),
        ),
        mlflow_registered_model_name=args.mlflow_registered_model_name
        or os.environ.get("MLFLOW_REGISTERED_MODEL_NAME")
        or mlflow_config.get(
            "registered_model_name",
            mlflow_config.get(
                "mlflow_registered_model_name",
                DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
            ),
        ),
        mlflow_model_alias=args.mlflow_model_alias
        or os.environ.get("MLFLOW_MODEL_ALIAS")
        or mlflow_config.get(
            "model_alias",
            mlflow_config.get("mlflow_model_alias", DEFAULT_MLFLOW_MODEL_ALIAS),
        ),
        validation_min_f1=model_config.get("validation_min_f1", 0.0),
        validation_min_recall=model_config.get("validation_min_recall", 0.0),
        validation_min_precision=model_config.get("validation_min_precision", 0.0),
        validation_min_accuracy=model_config.get("validation_min_accuracy", 0.0),
        validation_min_roc_auc=model_config.get("validation_min_roc_auc", 0.0),
        validation_min_balanced_accuracy=model_config.get("validation_min_balanced_accuracy", 0.0),
        validation_require_beats_baseline=model_config.get(
            "validation_require_beats_baseline", True
        ),
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
