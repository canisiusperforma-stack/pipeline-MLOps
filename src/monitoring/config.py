from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class MonitoringConfig:
    enabled: bool = True
    monitoring_dir: Path = Path("data/monitoring")
    reports_dir: Path = Path("reports/monitoring")
    reference_data_path: Path = Path("data/monitoring/reference.csv")
    predictions_path: Path = Path("data/monitoring/predictions.jsonl")
    ground_truth_path: Path = Path("data/monitoring/ground_truth.jsonl")
    current_data_path: Path = Path("data/monitoring/current.csv")
    log_predictions: bool = True
    hash_customer_id: bool = True

    # Seuils PSI justifiés :
    # <0.1 stable, 0.1-0.2 warning, >0.2 drift
    psi_warning_threshold: float = 0.1
    psi_alert_threshold: float = 0.2
    ks_alpha: float = 0.01
    categorical_alpha: float = 0.01
    min_drifted_feature_share: float = 0.10
    min_reference_rows: int = 100
    min_current_rows: int = 50
    min_labels_for_performance: int = 50
    min_labels_for_concept_drift: int = 50

    # Concept drift thresholds : baisse vs baseline sur données labellisées
    f1_drop_threshold: float = 0.05
    recall_drop_threshold: float = 0.05
    precision_drop_threshold: float = 0.05
    accuracy_drop_threshold: float = 0.05
    roc_auc_drop_threshold: float = 0.03

    @classmethod
    def from_env(cls) -> MonitoringConfig:
        monitoring_dir = Path(os.environ.get("MONITORING_DIR", "data/monitoring"))
        return cls(
            enabled=_env_bool("MONITORING_ENABLED", True),
            monitoring_dir=monitoring_dir,
            reports_dir=Path(os.environ.get("MONITORING_REPORTS_DIR", "reports/monitoring")),
            reference_data_path=Path(
                os.environ.get("MONITORING_REFERENCE_DATA", str(monitoring_dir / "reference.csv"))
            ),
            predictions_path=Path(
                os.environ.get(
                    "MONITORING_PREDICTIONS_PATH", str(monitoring_dir / "predictions.jsonl")
                )
            ),
            ground_truth_path=Path(
                os.environ.get(
                    "MONITORING_GROUND_TRUTH_PATH", str(monitoring_dir / "ground_truth.jsonl")
                )
            ),
            current_data_path=Path(
                os.environ.get("MONITORING_CURRENT_DATA", str(monitoring_dir / "current.csv"))
            ),
            log_predictions=_env_bool("MONITORING_LOG_PREDICTIONS", True),
            hash_customer_id=_env_bool("MONITORING_HASH_CUSTOMER_ID", True),
            psi_warning_threshold=_env_float("MONITORING_PSI_WARNING_THRESHOLD", 0.1),
            psi_alert_threshold=_env_float("MONITORING_PSI_ALERT_THRESHOLD", 0.2),
            ks_alpha=_env_float("MONITORING_KS_ALPHA", 0.01),
            categorical_alpha=_env_float("MONITORING_CATEGORICAL_ALPHA", 0.01),
            min_drifted_feature_share=_env_float("MONITORING_MIN_DRIFTED_FEATURE_SHARE", 0.10),
            min_reference_rows=_env_int("MONITORING_MIN_REFERENCE_ROWS", 100),
            min_current_rows=_env_int("MONITORING_MIN_CURRENT_ROWS", 50),
            min_labels_for_performance=_env_int("MONITORING_MIN_LABELS", 50),
            min_labels_for_concept_drift=_env_int("MONITORING_MIN_LABELS_CONCEPT_DRIFT", 50),
            f1_drop_threshold=_env_float("MONITORING_F1_DROP_THRESHOLD", 0.05),
            recall_drop_threshold=_env_float("MONITORING_RECALL_DROP_THRESHOLD", 0.05),
            precision_drop_threshold=_env_float("MONITORING_PRECISION_DROP_THRESHOLD", 0.05),
            accuracy_drop_threshold=_env_float("MONITORING_ACCURACY_DROP_THRESHOLD", 0.05),
            roc_auc_drop_threshold=_env_float("MONITORING_ROC_AUC_DROP_THRESHOLD", 0.03),
        )
