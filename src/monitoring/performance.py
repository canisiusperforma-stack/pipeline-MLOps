from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from models.metrics import compute_metrics
from monitoring.prediction_store import PREDICTION_COLUMN, PROBABILITY_COLUMN, TARGET_COLUMN

TRUE_LABEL_COLUMNS = ["true_label", "ground_truth", "actual", "actual_label", "y_true", "churn"]
PREDICTION_ID_COLUMNS = ["prediction_id", "id", "request_id"]
CUSTOMER_ID_COLUMNS = ["customer_id", "customerID"]


def normalize_binary_label(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        if int(value) in {0, 1}:
            return int(value)
        return None
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None
        if int(value) in {0, 1}:
            return int(value)
        return None
    text = str(value).strip().lower()
    mapping = {
        "1": 1,
        "0": 0,
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "churn": 1,
        "not_churn": 0,
        "non_churn": 0,
        "nonchurn": 0,
        "no_churn": 0,
        "y": 1,
        "n": 0,
    }
    return mapping.get(text)


def extract_true_label(row: pd.Series) -> int | None:
    for col in TRUE_LABEL_COLUMNS:
        if col in row.index:
            label = normalize_binary_label(row[col])
            if label is not None:
                return label
    return None


def join_predictions_with_truth(
    predictions: pd.DataFrame, truth_records: list[dict[str, Any]]
) -> pd.DataFrame:
    """Joint predictions + vraies labels sans inventer labels."""
    if predictions.empty:
        return predictions.copy()

    result = predictions.copy()

    if "true_label" not in result.columns:
        result["true_label"] = pd.NA

    for record in truth_records:
        label = normalize_binary_label(record.get("true_label"))
        if label is None:
            label = normalize_binary_label(record.get("ground_truth"))
        if label is None:
            label = normalize_binary_label(record.get("actual"))
        if label is None:
            continue

        prediction_id = record.get("prediction_id")
        customer_id = record.get("customer_id")
        timestamp = record.get("timestamp")

        mask = pd.Series(False, index=result.index)
        if prediction_id is not None:
            for col in PREDICTION_ID_COLUMNS:
                if col in result.columns:
                    mask = mask | (result[col].astype(str) == str(prediction_id))
        elif customer_id is not None:
            for col in CUSTOMER_ID_COLUMNS:
                if col in result.columns:
                    mask = mask | (result[col].astype(str) == str(customer_id))
            if timestamp is not None and "timestamp" in result.columns:
                mask = mask & (result["timestamp"].astype(str) == str(timestamp))

        result.loc[mask, "true_label"] = label

    result["label_available"] = result["true_label"].apply(normalize_binary_label).notna()
    return result


def extract_performance_frame(
    df: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    if df.empty:
        return np.array([]), np.array([]), None, 0

    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    y_score_list: list[float] = []
    n_labels = 0

    for _, row in df.iterrows():
        label = None
        if target_column in row.index:
            label = normalize_binary_label(row[target_column])
        if label is None:
            label = extract_true_label(row)
        if label is None:
            continue

        pred = normalize_binary_label(row.get(PREDICTION_COLUMN))
        if pred is None:
            continue

        n_labels += 1
        y_true_list.append(label)
        y_pred_list.append(pred)

        score = row.get(PROBABILITY_COLUMN)
        try:
            score_float = float(score)
        except (TypeError, ValueError):
            score_float = float(pred)
        y_score_list.append(score_float if np.isfinite(score_float) else float(pred))

    y_true = np.array(y_true_list, dtype=int)
    y_pred = np.array(y_pred_list, dtype=int)
    y_score = np.array(y_score_list, dtype=float) if len(y_score_list) == len(y_true_list) else None
    return y_true, y_pred, y_score, n_labels


def compute_performance(
    df: pd.DataFrame,
    baseline_metrics: dict[str, float] | None = None,
    target_column: str = TARGET_COLUMN,
    min_labels: int = 50,
    f1_drop_threshold: float = 0.05,
    recall_drop_threshold: float = 0.05,
    precision_drop_threshold: float = 0.05,
    accuracy_drop_threshold: float = 0.05,
    roc_auc_drop_threshold: float = 0.03,
) -> dict[str, Any]:
    """Métriques concept drift uniquement si vraies labels disponibles."""
    y_true, y_pred, y_score, n_labels = extract_performance_frame(df, target_column=target_column)

    if n_labels < min_labels:
        return {
            "performance_status": "not_assessed",
            "concept_drift_detected": False,
            "labels_available": bool(n_labels > 0),
            "n_labels": int(n_labels),
            "min_labels": min_labels,
            "reason": "not_enough_true_labels",
            "note": (
                "Ne pas prétendre connaître les vraies labels lorsqu'elles ne sont pas disponibles."
            ),
            "metrics": None,
            "baseline_metrics": baseline_metrics,
            "drops": None,
            "alerts": [],
        }

    metrics = compute_metrics(y_true, y_pred, y_score, threshold=0.5)
    drops: dict[str, float | None] = {}
    alerts: list[str] = []

    if baseline_metrics:
        comparisons = [
            ("f1", f1_drop_threshold, "f1_drop"),
            ("recall", recall_drop_threshold, "recall_drop"),
            ("precision", precision_drop_threshold, "precision_drop"),
            ("accuracy", accuracy_drop_threshold, "accuracy_drop"),
            ("roc_auc", roc_auc_drop_threshold, "roc_auc_drop"),
        ]
        for metric_name, threshold, alert_name in comparisons:
            current = metrics.get(metric_name)
            baseline = baseline_metrics.get(metric_name)
            if current is None or baseline is None:
                drops[alert_name] = None
                continue
            drop = float(baseline) - float(current)
            drops[alert_name] = drop
            if drop >= threshold:
                alerts.append(alert_name)

    concept_drift_detected = bool(alerts)

    return {
        "performance_status": "concept_drift" if concept_drift_detected else "ok",
        "concept_drift_detected": concept_drift_detected,
        "labels_available": True,
        "n_labels": int(n_labels),
        "min_labels": min_labels,
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "drops": drops,
        "alerts": alerts,
        "thresholds": {
            "f1_drop_threshold": f1_drop_threshold,
            "recall_drop_threshold": recall_drop_threshold,
            "precision_drop_threshold": precision_drop_threshold,
            "accuracy_drop_threshold": accuracy_drop_threshold,
            "roc_auc_drop_threshold": roc_auc_drop_threshold,
        },
    }
