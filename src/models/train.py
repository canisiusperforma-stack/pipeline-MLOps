from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from data.schema import CLEAN_TARGET_COLUMN
from features.preprocessing import build_preprocessor, split_xy
from models.artifacts import save_csv, save_json, save_model_artifacts
from models.error_analysis import analyze_errors, error_analysis_summary
from models.metrics import (
    choose_threshold_f1,
    compute_metrics,
    confusion_matrix_rows,
    predict_with_threshold,
)
from models.mlflow_integration import (
    DEFAULT_MLFLOW_EXPERIMENT_NAME,
    DEFAULT_MLFLOW_MODEL_ALIAS,
    DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
    DEFAULT_MLFLOW_TRACKING_URI,
    configure_mlflow,
    flatten_numeric_metrics,
    get_registered_model_version,
    log_metrics,
    log_params,
    log_pipeline_model,
    promote_model_version,
    register_existing_model,
)
from models.model_factory import ModelSpec, default_model_specs
from models.reproducibility import RANDOM_STATE, set_global_seed
from models.validation import ValidationGate, assert_validation_passed


@dataclass
class TrainingResult:
    model_name: str
    pipeline: Pipeline
    best_params: dict[str, Any]
    threshold: float
    train_metrics: dict[str, Any]
    validation_metrics: dict[str, Any]
    comparison_row: dict[str, Any]
    artifact_path: Path | None = None
    mlflow_run_id: str | None = None
    mlflow_model_uri: str | None = None
    mlflow_registered_model_version: str | None = None


def predict_score(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def feature_names(pipeline: Pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        return [str(x) for x in preprocessor.get_feature_names_out()]
    except Exception:
        return []


def train_single_model(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_validation: pd.DataFrame,
    y_validation: np.ndarray,
    random_state: int = RANDOM_STATE,
    cv_folds: int = 3,
    scoring: str = "f1",
    n_jobs: int = 1,
    output_dir: str | Path | None = None,
    selection_metric: str = "f1",
    mlflow_enabled: bool = False,
    mlflow_tracking_uri: str | None = None,
    mlflow_registry_uri: str | None = None,
    mlflow_experiment_name: str | None = DEFAULT_MLFLOW_EXPERIMENT_NAME,
    mlflow_registered_model_name: str | None = DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
    mlflow_run_name: str | None = None,
) -> TrainingResult:
    """Entraîne un modèle + preprocessing complet. Fit uniquement sur train."""
    artifact_path: Path | None = None
    mlflow_run_id: str | None = None
    mlflow_model_uri: str | None = None
    mlflow_registered_model_version: str | None = None

    if mlflow_enabled:
        configure_mlflow(
            tracking_uri=mlflow_tracking_uri or DEFAULT_MLFLOW_TRACKING_URI,
            registry_uri=mlflow_registry_uri or mlflow_tracking_uri or DEFAULT_MLFLOW_TRACKING_URI,
            experiment_name=mlflow_experiment_name,
        )
        mlflow.start_run(
            run_name=mlflow_run_name or spec.name,
            nested=mlflow.active_run() is not None,
        )

    try:
        preprocessor = build_preprocessor()
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", clone(spec.estimator)),
            ]
        )

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=spec.param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        )

        # Fit sur train uniquement. Validation et test ne sont pas passés ici.
        grid.fit(X_train, y_train)
        best_pipeline: Pipeline = grid.best_estimator_

        # Score train
        train_score = predict_score(best_pipeline, X_train)
        train_pred_default = (train_score >= 0.5).astype(int)

        # Score validation
        validation_score = predict_score(best_pipeline, X_validation)

        # Seuil choisi sur validation uniquement. Baseline garde 0.5.
        if spec.name == "dummy_most_frequent":
            threshold = 0.5
        else:
            threshold = choose_threshold_f1(y_validation, validation_score)
        validation_pred = predict_with_threshold(validation_score, threshold)

        train_metrics = compute_metrics(
            y_train,
            train_pred_default,
            train_score,
            threshold=0.5,
        )

        validation_metrics = compute_metrics(
            y_validation,
            validation_pred,
            validation_score,
            threshold=threshold,
        )

        comparison_row = {
            "model": spec.name,
            "best_params": json.dumps(grid.best_params_, ensure_ascii=False, sort_keys=True),
            "cv_scoring": scoring,
            "cv_best_score": float(grid.best_score_),
            "selection_metric": selection_metric,
            "threshold": threshold,
            **{f"validation_{k}": v for k, v in validation_metrics.items() if k != "threshold"},
            **{
                f"train_{k}": v
                for k, v in train_metrics.items()
                if k not in {"n_samples", "threshold"}
            },
        }

        metadata = {
            "random_state": random_state,
            "cv_folds": cv_folds,
            "scoring": scoring,
            "selection_metric": selection_metric,
            "threshold": threshold,
            "best_params": grid.best_params_,
            "train_metrics": train_metrics,
            "validation_metrics": validation_metrics,
            "n_features": len(feature_names(best_pipeline)),
            "feature_names": feature_names(best_pipeline),
            "class_weight": getattr(best_pipeline.named_steps["classifier"], "class_weight", None),
            "fit_on": "X_train_only",
            "validation_used_for": "hyperparameter_selection_and_threshold",
            "test_used_for_selection": False,
            "no_data_leakage": True,
        }

        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            artifact_path = save_model_artifacts(
                best_pipeline,
                output_dir=output_dir,
                model_name=spec.name,
                metadata=metadata,
            )

            # Matrice confusion validation
            save_csv(
                pd.DataFrame(confusion_matrix_rows(y_validation, validation_pred)),
                output_dir / "confusion_matrix_validation.csv",
            )

            # Erreurs validation
            errors = analyze_errors(
                X_validation,
                y_validation,
                validation_pred,
                validation_score,
                threshold,
            )
            save_csv(errors, output_dir / "error_analysis_validation.csv")
            save_csv(errors[errors["is_error"] == 1], output_dir / "misclassified_validation.csv")
            save_csv(
                errors[(errors["y_true"] == 0) & (errors["y_pred"] == 1)],
                output_dir / "false_positives_validation.csv",
            )
            save_csv(
                errors[(errors["y_true"] == 1) & (errors["y_pred"] == 0)],
                output_dir / "false_negatives_validation.csv",
            )
            save_json(
                error_analysis_summary(errors),
                output_dir / "error_analysis_summary_validation.json",
            )

        if mlflow_enabled:
            active_run = mlflow.active_run()
            mlflow_run_id = active_run.info.run_id if active_run else None

            mlflow.set_tags(
                {
                    "project": "end-to-end-mlops-pipeline",
                    "task": "customer_churn_prediction",
                    "model_name": spec.name,
                    "classifier": type(best_pipeline.named_steps["classifier"]).__name__,
                    "preprocessing": "sklearn_pipeline",
                    "selection_metric": selection_metric,
                    "scoring": scoring,
                    "random_state": str(random_state),
                    "cv_folds": str(cv_folds),
                    "n_jobs": str(n_jobs),
                    "fit_on": "X_train_only",
                    "validation_used_for": "hyperparameter_selection_and_threshold",
                    "test_used_for_selection": "false",
                    "no_data_leakage": "true",
                }
            )

            log_params(
                {
                    "model_name": spec.name,
                    "classifier": type(best_pipeline.named_steps["classifier"]).__name__,
                    "preprocessor": "ColumnTransformer_SimpleImputer_StandardScaler_OneHotEncoder",
                    "random_state": random_state,
                    "cv_folds": cv_folds,
                    "scoring": scoring,
                    "selection_metric": selection_metric,
                    "n_jobs": n_jobs,
                    "n_train_samples": len(X_train),
                    "n_validation_samples": len(X_validation),
                    "n_features_input": len(X_train.columns),
                    "n_features_transformed": len(feature_names(best_pipeline)),
                    "class_weight": getattr(
                        best_pipeline.named_steps["classifier"],
                        "class_weight",
                        None,
                    ),
                    "threshold": threshold,
                    "mlflow_version": mlflow.__version__,
                }
            )

            for key, value in grid.best_params_.items():
                mlflow.log_param(f"best_param.{key}", safe_param_value(value))

            log_metrics(flatten_numeric_metrics("cv", {"best_score": float(grid.best_score_)}))
            log_metrics(flatten_numeric_metrics("train", train_metrics))
            log_metrics(flatten_numeric_metrics("validation", validation_metrics))

            model_info = log_pipeline_model(
                pipeline=best_pipeline,
                artifact_path="model",
                X_example=X_train,
                registered_model_name=mlflow_registered_model_name,
            )
            mlflow_model_uri = getattr(model_info, "model_uri", None)
            mlflow_registered_model_version = get_registered_model_version(model_info)

            mlflow.log_param("mlflow_model_uri", str(mlflow_model_uri))
            if mlflow_registered_model_name:
                mlflow.log_param("mlflow_registered_model_name", mlflow_registered_model_name)
            if mlflow_registered_model_version:
                mlflow.log_param(
                    "mlflow_registered_model_version",
                    mlflow_registered_model_version,
                )

            mlflow.log_dict(metadata, "metadata/metadata.json")
            mlflow.log_dict(metadata, "metadata/model_card.json")

            if output_dir is not None:
                mlflow.log_artifacts(str(output_dir), artifact_path="local_artifacts")

        return TrainingResult(
            model_name=spec.name,
            pipeline=best_pipeline,
            best_params=grid.best_params_,
            threshold=threshold,
            train_metrics=train_metrics,
            validation_metrics=validation_metrics,
            comparison_row=comparison_row,
            artifact_path=artifact_path,
            mlflow_run_id=mlflow_run_id,
            mlflow_model_uri=mlflow_model_uri,
            mlflow_registered_model_version=mlflow_registered_model_version,
        )

    finally:
        if mlflow_enabled and mlflow.active_run() is not None:
            mlflow.end_run()


def safe_param_value(value: Any) -> str | int | float:
    if value is None:
        return "None"
    if isinstance(value, (bool, int, float, str)):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def load_split_csv(
    path: str | Path, target_column: str = CLEAN_TARGET_COLUMN
) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path)
    X, y = split_xy(df, target_column=target_column)
    return X, y.to_numpy().astype(int)


def train_all_models(
    train_path: str | Path,
    validation_path: str | Path,
    models_dir: str | Path,
    reports_dir: str | Path,
    random_state: int = RANDOM_STATE,
    cv_folds: int = 3,
    scoring: str = "f1",
    selection_metric: str = "f1",
    n_jobs: int = 1,
    class_weight: str | None = "balanced",
    include_baseline: bool = True,
    include_gradient_boosting: bool = True,
    mlflow_enabled: bool = True,
    mlflow_tracking_uri: str | None = None,
    mlflow_registry_uri: str | None = None,
    mlflow_experiment_name: str | None = DEFAULT_MLFLOW_EXPERIMENT_NAME,
    mlflow_registered_model_name: str | None = DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
    mlflow_model_alias: str | None = DEFAULT_MLFLOW_MODEL_ALIAS,
    validation_min_f1: float = 0.0,
    validation_min_recall: float = 0.0,
    validation_min_precision: float = 0.0,
    validation_min_accuracy: float = 0.0,
    validation_min_roc_auc: float = 0.0,
    validation_min_balanced_accuracy: float = 0.0,
    validation_require_beats_baseline: bool = True,
) -> dict[str, Any]:
    """Entraîne tous les modèles, sélectionne sur validation, jamais test."""
    set_global_seed(random_state)

    X_train, y_train = load_split_csv(train_path)
    X_validation, y_validation = load_split_csv(validation_path)

    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = mlflow_tracking_uri or DEFAULT_MLFLOW_TRACKING_URI
    registry_uri = mlflow_registry_uri or tracking_uri

    if mlflow_enabled:
        configure_mlflow(
            tracking_uri=tracking_uri,
            registry_uri=registry_uri,
            experiment_name=mlflow_experiment_name,
        )
        mlflow.start_run(
            run_name="training-session",
            nested=mlflow.active_run() is not None,
        )
        mlflow.set_tags(
            {
                "project": "end-to-end-mlops-pipeline",
                "task": "customer_churn_prediction",
                "phase": "training-session",
                "selection_data": "validation",
                "test_used_for_selection": "false",
                "no_data_leakage": "true",
                "random_state": str(random_state),
            }
        )
        mlflow.log_param("train_path", str(train_path))
        mlflow.log_param("validation_path", str(validation_path))
        mlflow.log_param("test_used_for_selection", False)

    try:
        specs = default_model_specs(
            class_weight=class_weight,
            random_state=random_state,
            include_baseline=include_baseline,
            include_gradient_boosting=include_gradient_boosting,
        )

        results: list[TrainingResult] = []

        for spec in specs:
            result = train_single_model(
                spec=spec,
                X_train=X_train,
                y_train=y_train,
                X_validation=X_validation,
                y_validation=y_validation,
                random_state=random_state,
                cv_folds=cv_folds,
                scoring=scoring,
                n_jobs=n_jobs,
                output_dir=models_dir / spec.name,
                selection_metric=selection_metric,
                mlflow_enabled=mlflow_enabled,
                mlflow_tracking_uri=tracking_uri,
                mlflow_registry_uri=registry_uri,
                mlflow_experiment_name=mlflow_experiment_name,
                # On n'enregistre PAS chaque candidat. Seul le meilleur validé est enregistré.
                mlflow_registered_model_name=None,
                mlflow_run_name=spec.name,
            )
            results.append(result)

        comparison = pd.DataFrame([result.comparison_row for result in results])
        selection_column = (
            selection_metric
            if selection_metric in comparison.columns
            else f"validation_{selection_metric}"
        )
        if selection_column not in comparison.columns:
            raise ValueError(f"Métrique de sélection inconnue: {selection_metric}")
        comparison = comparison.sort_values(selection_column, ascending=False).reset_index(
            drop=True
        )

        save_csv(comparison, reports_dir / "model_comparison.csv")
        save_json(comparison.to_dict(orient="records"), reports_dir / "model_comparison.json")

        # Sélection uniquement sur validation. Test absent ici.
        best_model_name = str(comparison.iloc[0]["model"])
        best_result = next(result for result in results if result.model_name == best_model_name)

        best_output_dir = models_dir / "best"
        best_output_dir.mkdir(parents=True, exist_ok=True)

        # Garde-fou validation : jamais enregistrer/promouvoir un modèle qui échoue.
        baseline_f1: float | None = None
        for result in results:
            if result.model_name == "dummy_most_frequent":
                baseline_f1 = float(result.validation_metrics.get("f1", 0.0))
                break

        validation_gate = ValidationGate(
            min_f1=validation_min_f1,
            min_recall=validation_min_recall,
            min_precision=validation_min_precision,
            min_accuracy=validation_min_accuracy,
            min_roc_auc=validation_min_roc_auc,
            min_balanced_accuracy=validation_min_balanced_accuracy,
            require_beats_baseline=validation_require_beats_baseline,
        )
        # Lève ModelValidationError => pas de registration, pas de champion, pas de serving.
        assert_validation_passed(
            best_result.validation_metrics, validation_gate, baseline_f1=baseline_f1
        )

        mlflow_registry_info: dict[str, str] = {}
        if mlflow_enabled and mlflow_registered_model_name and best_result.mlflow_model_uri:
            registered = register_existing_model(
                model_uri=best_result.mlflow_model_uri,
                model_name=mlflow_registered_model_name,
                alias=None,
                tracking_uri=tracking_uri,
                registry_uri=registry_uri,
            )
            best_result.mlflow_registered_model_version = registered.get("registered_model_version")
            if mlflow_model_alias:
                mlflow_registry_info = promote_model_version(
                    model_name=mlflow_registered_model_name,
                    version=best_result.mlflow_registered_model_version or "1",
                    alias=mlflow_model_alias,
                    tracking_uri=tracking_uri,
                    registry_uri=registry_uri,
                )
                mlflow.set_tag("best_model_alias", mlflow_model_alias)
                mlflow.set_tag(
                    "best_model_version", best_result.mlflow_registered_model_version or ""
                )
                mlflow.set_tag("best_model_name", mlflow_registered_model_name)

        best_metadata = {
            "model_name": best_result.model_name,
            "random_state": random_state,
            "cv_folds": cv_folds,
            "scoring": scoring,
            "selection_metric": selection_metric,
            "selection_data": "validation",
            "threshold": best_result.threshold,
            "best_params": best_result.best_params,
            "train_metrics": best_result.train_metrics,
            "validation_metrics": best_result.validation_metrics,
            "feature_names": feature_names(best_result.pipeline),
            "n_features": len(feature_names(best_result.pipeline)),
            "class_weight": getattr(
                best_result.pipeline.named_steps["classifier"], "class_weight", None
            ),
            "test_used_for_selection": False,
            "no_data_leakage": True,
            "mlflow_run_id": best_result.mlflow_run_id,
            "mlflow_model_uri": best_result.mlflow_model_uri,
            "mlflow_registered_model_name": mlflow_registered_model_name,
            "mlflow_registered_model_version": best_result.mlflow_registered_model_version,
            "mlflow_model_alias": mlflow_model_alias,
            "mlflow_registry_info": mlflow_registry_info,
        }

        joblib.dump(best_result.pipeline, models_dir / "best_model_pipeline.joblib")
        joblib.dump(
            best_result.pipeline.named_steps["preprocessor"],
            models_dir / "best_preprocessor.joblib",
        )
        joblib.dump(
            best_result.pipeline.named_steps["classifier"], models_dir / "best_model.joblib"
        )
        joblib.dump(best_result.pipeline, best_output_dir / "pipeline.joblib")
        joblib.dump(
            best_result.pipeline.named_steps["preprocessor"],
            best_output_dir / "preprocessor.joblib",
        )
        joblib.dump(
            best_result.pipeline.named_steps["classifier"], best_output_dir / "classifier.joblib"
        )

        save_json(best_metadata, models_dir / "best_model_metadata.json")
        save_json(best_metadata, best_output_dir / "metadata.json")

        summary = {
            "best_model": best_model_name,
            "selection_metric": selection_metric,
            "selection_data": "validation",
            "test_used_for_selection": False,
            "random_state": random_state,
            "models_compared": [result.model_name for result in results],
            "model_comparison_csv": str(reports_dir / "model_comparison.csv"),
            "best_model_pipeline": str(models_dir / "best_model_pipeline.joblib"),
            "best_preprocessor": str(models_dir / "best_preprocessor.joblib"),
            "best_model_artifact": str(models_dir / "best_model.joblib"),
            "best_model_metadata": str(models_dir / "best_model_metadata.json"),
            "mlflow_enabled": mlflow_enabled,
            "mlflow_tracking_uri": mlflow.get_tracking_uri() if mlflow_enabled else None,
            "mlflow_registry_uri": mlflow.get_registry_uri() if mlflow_enabled else None,
            "mlflow_experiment_name": mlflow_experiment_name,
            "mlflow_registered_model_name": mlflow_registered_model_name,
            "mlflow_model_alias": mlflow_model_alias,
            "mlflow_model_uri": (
                f"models:/{mlflow_registered_model_name}@{mlflow_model_alias}"
                if mlflow_registered_model_name and mlflow_model_alias
                else None
            ),
            "mlflow_best_model_run_id": best_result.mlflow_run_id,
            "mlflow_best_model_uri": best_result.mlflow_model_uri,
            "mlflow_best_model_version": best_result.mlflow_registered_model_version,
            "mlflow_registry_info": mlflow_registry_info,
        }

        save_json(summary, reports_dir / "training_summary.json")

        if mlflow_enabled:
            mlflow.log_params(
                {
                    "best_model": best_model_name,
                    "best_mlflow_run_id": str(best_result.mlflow_run_id),
                    "best_mlflow_model_uri": str(best_result.mlflow_model_uri),
                    "best_mlflow_registered_model_version": str(
                        best_result.mlflow_registered_model_version
                    ),
                }
            )
            mlflow.log_metric(
                f"best.validation_{selection_metric}",
                float(comparison.iloc[0][selection_column]),
            )
            mlflow.log_dict(summary, "training_summary.json")
            mlflow.log_dict(best_metadata, "best_model_metadata.json")
            mlflow.log_artifacts(str(reports_dir), artifact_path="reports")
            mlflow.log_artifacts(str(best_output_dir), artifact_path="best_model")

            if mlflow_registry_info:
                save_json(mlflow_registry_info, reports_dir / "mlflow_model_registry.json")
                save_json(mlflow_registry_info, models_dir / "mlflow_model_registry.json")
                mlflow.log_dict(mlflow_registry_info, "mlflow_model_registry.json")

        return summary

    finally:
        if mlflow_enabled and mlflow.active_run() is not None:
            mlflow.end_run()


def load_training_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
