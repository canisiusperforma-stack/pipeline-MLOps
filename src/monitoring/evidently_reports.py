from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from data.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from monitoring.prediction_store import PREDICTION_COLUMN, PROBABILITY_COLUMN, TARGET_COLUMN


def _imports():
    try:
        # Evidently >=0.7
        from evidently.legacy.metric_preset import (
            ClassificationPreset,
            DataDriftPreset,
            DataQualityPreset,
        )
        from evidently.legacy.pipeline.column_mapping import ColumnMapping
        from evidently.legacy.report import Report

        return Report, DataDriftPreset, DataQualityPreset, ClassificationPreset, ColumnMapping
    except ImportError:
        # Evidently <0.7
        from evidently.metric_preset import ClassificationPreset, DataDriftPreset, DataQualityPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        from evidently.report import Report

        return Report, DataDriftPreset, DataQualityPreset, ClassificationPreset, ColumnMapping


def build_column_mapping(
    target_column: str = TARGET_COLUMN,
    prediction_column: str = PREDICTION_COLUMN,
    probability_column: str = PROBABILITY_COLUMN,
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    available_columns: set[str] | None = None,
):
    _, _, _, _, ColumnMapping = _imports()
    numerical_features = numerical_features or NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES

    if available_columns is not None:
        numerical_features = [col for col in numerical_features if col in available_columns]
        categorical_features = [col for col in categorical_features if col in available_columns]

    return ColumnMapping(
        target=target_column,
        prediction=prediction_column,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        target_names=[0, 1],
    )


def generate_evidently_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_html: str | Path,
    output_json: str | Path | None = None,
    output_dir: str | Path | None = None,
    include_classification: bool = True,
    target_column: str = TARGET_COLUMN,
    prediction_column: str = PREDICTION_COLUMN,
    probability_column: str = PROBABILITY_COLUMN,
) -> dict[str, Any]:
    """Génère rapport Evidently HTML + JSON. Data drift + quality + classification si labels."""
    Report, DataDriftPreset, DataQualityPreset, ClassificationPreset, _ = _imports()

    output_html = Path(output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)

    column_mapping = build_column_mapping(
        target_column=target_column,
        prediction_column=prediction_column,
        probability_column=probability_column,
        available_columns=set(reference_data.columns) & set(current_data.columns),
    )

    metrics: list[Any] = [DataDriftPreset(), DataQualityPreset()]
    can_classify = (
        include_classification
        and target_column in reference_data.columns
        and target_column in current_data.columns
        and prediction_column in reference_data.columns
        and prediction_column in current_data.columns
    )
    if can_classify:
        metrics.append(ClassificationPreset())

    report = Report(metrics=metrics)
    report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping,
    )

    report.save_html(str(output_html))

    try:
        report_dict = report.as_dict()
    except Exception:
        report_dict = {"error": "as_dict_unavailable"}

    json_text = json.dumps(report_dict, indent=2, ensure_ascii=False, default=str)
    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json_text, encoding="utf-8")

    return {
        "html": str(output_html),
        "json": str(output_json) if output_json else None,
        "output_dir": str(output_dir) if output_dir else None,
        "classification_included": can_classify,
        "report": report_dict,
    }
