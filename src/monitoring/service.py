from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from monitoring.config import MonitoringConfig
from monitoring.drift import assess_data_drift
from monitoring.evidently_reports import generate_evidently_report
from monitoring.performance import compute_performance, join_predictions_with_truth
from monitoring.prediction_store import (
    PredictionRecord,
    append_ground_truth,
    append_prediction,
    new_prediction_id,
    prediction_records_to_frame,
    read_jsonl,
    safe_customer_id,
    utc_now_iso,
)
from monitoring.reference_data import load_reference_data

logger = logging.getLogger(__name__)


@dataclass
class MonitoringMetrics:
    prediction_count: int = 0
    positive_prediction_count: int = 0
    negative_prediction_count: int = 0
    error_count: int = 0
    ground_truth_count: int = 0
    probability_sum: float = 0.0
    probability_min: float | None = None
    probability_max: float | None = None
    last_prediction_timestamp: str | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        avg = self.probability_sum / self.prediction_count if self.prediction_count else None
        return {
            "prediction_count": self.prediction_count,
            "positive_prediction_count": self.positive_prediction_count,
            "negative_prediction_count": self.negative_prediction_count,
            "positive_prediction_rate": self.positive_prediction_count / self.prediction_count
            if self.prediction_count
            else None,
            "error_count": self.error_count,
            "ground_truth_count": self.ground_truth_count,
            "probability_mean": avg,
            "probability_min": self.probability_min,
            "probability_max": self.probability_max,
            "last_prediction_timestamp": self.last_prediction_timestamp,
            "last_error": self.last_error,
        }


@dataclass
class MonitoringService:
    config: MonitoringConfig = field(default_factory=MonitoringConfig.from_env)
    metrics: MonitoringMetrics = field(default_factory=MonitoringMetrics)
    baseline_metrics: dict[str, float] | None = None
    _last_report: dict[str, Any] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        # Le monitoring ne doit jamais empêcher l'inférence ni le démarrage.
        for directory in (self.config.monitoring_dir, self.config.reports_dir):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Impossible de créer %s: %s", directory, exc)
        baseline_path = self.config.monitoring_dir / "baseline_metrics.json"
        try:
            if baseline_path.exists():
                self.baseline_metrics = json.loads(baseline_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.baseline_metrics = None

    @property
    def predictions_path(self) -> Path:
        return self.config.predictions_path

    @property
    def ground_truth_path(self) -> Path:
        return self.config.ground_truth_path

    def record_prediction(
        self,
        features: dict[str, Any],
        churn_probability: float,
        churn_prediction: int,
        threshold: float,
        model_name: str,
        model_version: str | None,
        model_uri: str,
        customer_id: str | None = None,
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PredictionRecord:
        record = PredictionRecord(
            prediction_id=new_prediction_id(),
            timestamp=utc_now_iso(),
            customer_id=safe_customer_id(customer_id, self.config.hash_customer_id),
            model_name=model_name,
            model_version=model_version,
            model_uri=model_uri,
            threshold=float(threshold),
            churn_probability=float(churn_probability),
            churn_prediction=int(churn_prediction),
            features=features,
            request_id=request_id,
            metadata=metadata or {},
        )

        if self.config.enabled and self.config.log_predictions:
            append_prediction(self.predictions_path, record)

        with self._lock:
            self.metrics.prediction_count += 1
            if churn_prediction == 1:
                self.metrics.positive_prediction_count += 1
            else:
                self.metrics.negative_prediction_count += 1
            self.metrics.probability_sum += float(churn_probability)
            self.metrics.probability_min = (
                float(churn_probability)
                if self.metrics.probability_min is None
                else min(self.metrics.probability_min, float(churn_probability))
            )
            self.metrics.probability_max = (
                float(churn_probability)
                if self.metrics.probability_max is None
                else max(self.metrics.probability_max, float(churn_probability))
            )
            self.metrics.last_prediction_timestamp = record.timestamp

        logger.info(
            (
                "monitoring_prediction prediction_id=%s model=%s version=%s "
                "probability=%.6f prediction=%s"
            ),
            record.prediction_id,
            model_name,
            model_version,
            churn_probability,
            churn_prediction,
        )
        return record

    def record_error(self, error: str) -> None:
        with self._lock:
            self.metrics.error_count += 1
            self.metrics.last_error = error
        logger.warning("monitoring_error error=%s", error)

    def record_ground_truth(
        self,
        true_label: int,
        prediction_id: str | None = None,
        customer_id: str | None = None,
        timestamp: str | None = None,
        source: str = "label_store",
    ) -> dict[str, Any]:
        payload = {
            "prediction_id": prediction_id,
            "customer_id": safe_customer_id(customer_id, self.config.hash_customer_id),
            "true_label": int(true_label),
            "timestamp": timestamp or utc_now_iso(),
            "source": source,
        }
        append_ground_truth(self.ground_truth_path, payload)
        with self._lock:
            self.metrics.ground_truth_count += 1
        return payload

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snapshot = self.metrics.to_dict()
        snapshot["enabled"] = self.config.enabled
        snapshot["log_predictions"] = self.config.log_predictions
        snapshot["last_report"] = self._last_report
        return snapshot

    def current_predictions_frame(self, predictions_path: str | Path | None = None) -> pd.DataFrame:
        records = read_jsonl(predictions_path or self.predictions_path)
        return prediction_records_to_frame(records)

    def _save_current_dataset(self, current: pd.DataFrame, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        current.to_csv(output_path, index=False)
        return output_path

    def run_monitoring(
        self,
        reference_data_path: str | Path | None = None,
        current_data_path: str | Path | None = None,
        predictions_path: str | Path | None = None,
        ground_truth_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        min_current_rows: int | None = None,
        min_labels: int | None = None,
    ) -> dict[str, Any]:
        output_dir = Path(output_dir or self.config.reports_dir / "latest")
        output_dir.mkdir(parents=True, exist_ok=True)

        reference_path = reference_data_path or self.config.reference_data_path
        reference = load_reference_data(reference_path)

        if current_data_path is not None and Path(current_data_path).exists():
            current = pd.read_csv(current_data_path)
        else:
            current = self.current_predictions_frame(predictions_path or self.predictions_path)

        current_csv = self._save_current_dataset(current, output_dir / "current.csv")

        drift = assess_data_drift(
            reference=reference,
            current=current,
            psi_warning_threshold=self.config.psi_warning_threshold,
            psi_alert_threshold=self.config.psi_alert_threshold,
            ks_alpha=self.config.ks_alpha,
            categorical_alpha=self.config.categorical_alpha,
            min_drifted_feature_share=self.config.min_drifted_feature_share,
            min_reference_rows=self.config.min_reference_rows,
            min_current_rows=min_current_rows or self.config.min_current_rows,
        )

        truth_records = read_jsonl(ground_truth_path or self.ground_truth_path)
        current_with_truth = join_predictions_with_truth(current, truth_records)

        performance = compute_performance(
            current_with_truth,
            baseline_metrics=self.baseline_metrics,
            target_column="churn",
            min_labels=min_labels or self.config.min_labels_for_concept_drift,
            f1_drop_threshold=self.config.f1_drop_threshold,
            recall_drop_threshold=self.config.recall_drop_threshold,
            precision_drop_threshold=self.config.precision_drop_threshold,
            accuracy_drop_threshold=self.config.accuracy_drop_threshold,
            roc_auc_drop_threshold=self.config.roc_auc_drop_threshold,
        )

        evidently_reference = reference.copy()
        evidently_current = current.copy()

        # Evidently classification uniquement si vraies labels + predictions.
        can_classify = (
            "churn" in evidently_reference.columns
            and "churn" in evidently_current.columns
            and "prediction" in evidently_reference.columns
            and "prediction" in evidently_current.columns
        )

        # Si predictions/labels disponibles seulement après join, utiliser current_with_truth.
        if (
            not can_classify
            and "churn" in current_with_truth.columns
            and "prediction" in current_with_truth.columns
        ):
            evidently_current = current_with_truth.copy()
            can_classify = current_with_truth["churn"].notna().any()

        evidently_info = generate_evidently_report(
            reference_data=evidently_reference,
            current_data=evidently_current,
            output_html=output_dir / "evidently_report.html",
            output_json=output_dir / "evidently_report.json",
            output_dir=output_dir,
            include_classification=bool(can_classify),
            target_column="churn",
            prediction_column="prediction",
            probability_column="prediction_probability",
        )

        alerts: list[dict[str, Any]] = []
        if drift["data_drift_detected"]:
            alerts.append(
                {
                    "type": "data_drift",
                    "severity": "alert",
                    "message": "Data Drift confirmé. Pas concept drift sans vraies labels.",
                    "drift_share": drift["drift_share"],
                    "n_drifted_features": drift["n_drifted_features"],
                }
            )
        elif drift["status"] == "warning":
            alerts.append(
                {
                    "type": "data_drift_warning",
                    "severity": "warning",
                    "message": "Signaux de drift à surveiller. Pas alerte forte.",
                    "n_warning_features": drift["n_warning_features"],
                }
            )

        if performance["concept_drift_detected"]:
            alerts.append(
                {
                    "type": "concept_drift",
                    "severity": "alert",
                    "message": "Baisse réelle performance avec vraies labels.",
                    "alerts": performance["alerts"],
                    "drops": performance["drops"],
                }
            )
        elif performance["performance_status"] == "not_assessed":
            alerts.append(
                {
                    "type": "labels_unavailable",
                    "severity": "info",
                    "message": (
                        "Concept Drift non évalué. Vraies labels indisponibles ou insuffisantes."
                    ),
                    "n_labels": performance["n_labels"],
                    "min_labels": performance["min_labels"],
                }
            )

        report = {
            "timestamp": utc_now_iso(),
            "reference_data_path": str(reference_path),
            "current_data_path": str(current_csv),
            "data_drift": drift,
            "performance": performance,
            "alerts": alerts,
            "evidently": {
                "html": evidently_info["html"],
                "json": evidently_info["json"],
                "classification_included": evidently_info["classification_included"],
            },
            "retraining": self.retraining_recommendation(drift, performance),
            "metrics": self.metrics_snapshot(),
        }

        (output_dir / "monitoring_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        (output_dir / "alerts.json").write_text(
            json.dumps(alerts, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        self._last_report = {
            "timestamp": report["timestamp"],
            "data_drift_detected": drift["data_drift_detected"],
            "concept_drift_detected": performance["concept_drift_detected"],
            "n_alerts": len(alerts),
            "html": evidently_info["html"],
            "json": output_dir / "monitoring_report.json",
        }
        return report

    def retraining_recommendation(
        self, drift: dict[str, Any], performance: dict[str, Any]
    ) -> dict[str, Any]:
        concept_drift = performance["concept_drift_detected"]
        data_drift = drift["data_drift_detected"]

        if concept_drift:
            level = "recommended"
            reason = "concept_drift_confirmed_with_true_labels"
        elif data_drift:
            level = "investigate"
            reason = "data_drift_without_confirmed_performance_drop"
        elif drift["status"] == "warning":
            level = "watch"
            reason = "warning_signals_not_enough_for_retraining"
        else:
            level = "none"
            reason = "no_confirmed_drift"

        return {
            "level": level,
            "reason": reason,
            "do_not_retrain_on_data_drift_alone": True,
            "require_human_validation": True,
            "procedure": [
                "1. Confirmer scénario + échantillon taille + période.",
                "2. Distinguer data drift vs concept drift.",
                "3. Vérifier qualité données, schéma, bugs pipeline, changements métier.",
                (
                    "4. Si vraies labels suffisantes + dégradation performance confirmée, "
                    "créer nouveau dataset train/validation/test sans leakage."
                ),
                "5. Reproduire baseline + nouveau modèle avec random_state=42.",
                "6. Valider sur test held-out + seuils métier.",
                (
                    "7. Logguer MLflow + versionner DVC + promouvoir alias champion "
                    "seulement après validation."
                ),
                "8. Déployer canary + monitoring post-déploiement + rollback modèle précédent.",
            ],
        }
