from __future__ import annotations

import math

from models.mlflow_integration import (
    flatten_numeric_metrics,
    model_uri_for_alias,
    model_uri_for_version,
    safe_metric_name,
    safe_param_value,
)


def test_safe_metric_name():
    assert safe_metric_name("validation roc-auc") == "validation_roc_auc"


def test_flatten_numeric_metrics_ignores_none_nan_and_non_numeric():
    metrics = flatten_numeric_metrics(
        "validation",
        {
            "f1": 0.8,
            "roc_auc": None,
            "nan_metric": math.nan,
            "label": "x",
            "n": 3,
        },
    )
    assert metrics["validation.f1"] == 0.8
    assert metrics["validation.n"] == 3.0
    assert "validation.roc_auc" not in metrics
    assert "validation.nan_metric" not in metrics
    assert "validation.label" not in metrics


def test_safe_param_value():
    assert safe_param_value(None) == "None"
    assert safe_param_value({"a": 1}) == '{"a": 1}'


def test_model_uri_alias_and_version():
    assert model_uri_for_alias("customer-churn", "champion") == "models:/customer-churn@champion"
    assert model_uri_for_version("customer-churn", "1") == "models:/customer-churn/1"
