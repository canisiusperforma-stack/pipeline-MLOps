from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from data.schema import CLEAN_TARGET_COLUMN
from features.preprocessing import split_xy
from models.artifacts import save_csv, save_json
from models.error_analysis import analyze_errors, error_analysis_summary
from models.metrics import compute_metrics, confusion_matrix_rows, predict_with_threshold
from models.train import predict_score


def resolve_threshold(model_path: str | Path, threshold: float | None) -> float:
    if threshold is not None:
        return float(threshold)

    model_path = Path(model_path)
    candidates = [
        model_path.parent / "metadata.json",
        model_path.parent / "best_model_metadata.json",
        model_path.parent.parent / "best_model_metadata.json",
        model_path.with_suffix(".json"),
    ]

    for candidate in candidates:
        if candidate.exists():
            try:
                metadata = json.loads(candidate.read_text(encoding="utf-8"))
                if "threshold" in metadata:
                    return float(metadata["threshold"])
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    return 0.5


def evaluate_saved_model(
    model_path: str | Path,
    data_path: str | Path,
    output_dir: str | Path,
    target_column: str = CLEAN_TARGET_COLUMN,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Évaluation indépendante. Ne réentraîne pas. N'utilise pas validation."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = joblib.load(model_path)
    df = pd.read_csv(data_path)
    X, y_series = split_xy(df, target_column=target_column)
    y_true = y_series.to_numpy().astype(int)

    selected_threshold = resolve_threshold(model_path, threshold)

    y_score = predict_score(pipeline, X)
    y_pred = predict_with_threshold(y_score, selected_threshold)

    metrics = compute_metrics(y_true, y_pred, y_score, threshold=selected_threshold)

    save_json(metrics, output_dir / "evaluation_metrics.json")
    save_csv(
        pd.DataFrame(confusion_matrix_rows(y_true, y_pred)), output_dir / "confusion_matrix.csv"
    )

    errors = analyze_errors(X, y_true, y_pred, y_score, selected_threshold)
    save_csv(errors, output_dir / "error_analysis.csv")
    save_csv(errors[errors["is_error"] == 1], output_dir / "misclassified.csv")
    save_csv(
        errors[(errors["y_true"] == 0) & (errors["y_pred"] == 1)],
        output_dir / "false_positives.csv",
    )
    save_csv(
        errors[(errors["y_true"] == 1) & (errors["y_pred"] == 0)],
        output_dir / "false_negatives.csv",
    )
    save_json(error_analysis_summary(errors), output_dir / "error_analysis_summary.json")

    # Classification report sans dépendance additionnelle
    from sklearn.metrics import classification_report

    report = classification_report(y_true, y_pred, labels=[0, 1], output_dict=True, zero_division=0)
    save_json(report, output_dir / "classification_report.json")

    result = {
        "model_path": str(model_path),
        "data_path": str(data_path),
        "output_dir": str(output_dir),
        "threshold": selected_threshold,
        "metrics": metrics,
        "error_analysis_summary": error_analysis_summary(errors),
    }

    save_json(result, output_dir / "evaluation_summary.json")
    return result
