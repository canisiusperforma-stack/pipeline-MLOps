from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def predict_with_threshold(y_score: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(y_score) >= threshold).astype(int)


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return None


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calcule métriques classification + seuil + ROC-AUC si possible."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "threshold": float(threshold),
        "n_samples": int(len(y_true)),
        "n_positive": int(np.sum(y_true == 1)),
        "n_predicted_positive": int(np.sum(y_pred == 1)),
    }

    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        metrics["roc_auc"] = safe_roc_auc(y_true, y_score)
        metrics["average_precision"] = float(average_precision_score(y_true, y_score))
    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None

    # Matrice de confusion TN/FP/FN/TP (accuracy seule insuffisant).
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["tn"] = int(tn)
    metrics["fp"] = int(fp)
    metrics["fn"] = int(fn)
    metrics["tp"] = int(tp)
    metrics["TN"] = int(tn)
    metrics["FP"] = int(fp)
    metrics["FN"] = int(fn)
    metrics["TP"] = int(tp)

    return metrics


def confusion_matrix_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def confusion_matrix_rows(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, int | str]]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return [
        {"actual": 0, "predicted": 0, "count": int(tn), "label": "TN"},
        {"actual": 0, "predicted": 1, "count": int(fp), "label": "FP"},
        {"actual": 1, "predicted": 0, "count": int(fn), "label": "FN"},
        {"actual": 1, "predicted": 1, "count": int(tp), "label": "TP"},
    ]


def choose_threshold_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Choisit seuil sur validation uniquement, maximise F1. Jamais sur test."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    best_idx = int(np.nanargmax(f1))
    chosen = float(thresholds[best_idx])
    # Évite le cas dégénéré score=0 + seuil=0 + '>=' qui prédit tout positif.
    return float(np.clip(chosen, 1e-6, 1.0 - 1e-6))
