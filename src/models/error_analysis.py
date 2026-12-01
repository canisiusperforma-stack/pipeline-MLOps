from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from models.metrics import confusion_matrix_dict


def error_type(y_true: int, y_pred: int) -> str:
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 0:
        return "TN"
    if y_true == 0 and y_pred == 1:
        return "FP"
    return "FN"


def analyze_errors(
    X: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Crée table d'analyse d'erreurs sans inclure cible dans les features."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    base = X.reset_index(drop=True).copy()
    base["y_true"] = y_true
    base["y_pred"] = y_pred
    base["y_score"] = y_score
    base["threshold"] = threshold
    base["error_type"] = [error_type(t, p) for t, p in zip(y_true, y_pred)]
    base["is_error"] = (y_true != y_pred).astype(int)
    base["score_margin"] = np.abs(y_score - threshold)

    return base


def error_analysis_summary(errors: pd.DataFrame) -> dict[str, Any]:
    y_true = errors["y_true"].to_numpy().astype(int)
    y_pred = errors["y_pred"].to_numpy().astype(int)

    return {
        "n_samples": int(len(errors)),
        "n_errors": int(errors["is_error"].sum()),
        "error_rate": float(errors["is_error"].mean()) if len(errors) else 0.0,
        "n_false_positives": int(((y_true == 0) & (y_pred == 1)).sum()),
        "n_false_negatives": int(((y_true == 1) & (y_pred == 0)).sum()),
        "confusion": confusion_matrix_dict(y_true, y_pred),
        "by_error_type": errors["error_type"].value_counts().to_dict(),
    }
