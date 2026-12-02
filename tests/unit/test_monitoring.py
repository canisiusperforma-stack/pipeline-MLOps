from __future__ import annotations

import json

import numpy as np
import pandas as pd

from monitoring.config import MonitoringConfig
from monitoring.drift import assess_data_drift
from monitoring.evidently_reports import generate_evidently_report
from monitoring.performance import compute_performance
from monitoring.prediction_store import (
    PredictionRecord,
    append_prediction,
    read_jsonl,
    safe_customer_id,
)
from monitoring.service import MonitoringService


def make_reference(n=100):
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "tenure": rng.integers(0, 72, size=n),
            "MonthlyCharges": rng.uniform(18, 118, size=n),
            "TotalCharges": rng.uniform(100, 5000, size=n),
            "SeniorCitizen": rng.integers(0, 2, size=n),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], size=n),
            "PaymentMethod": rng.choice(["Electronic check", "Mailed check"], size=n),
            "churn": rng.integers(0, 2, size=n),
            "prediction": rng.integers(0, 2, size=n),
            "prediction_probability": rng.uniform(0, 1, size=n),
        }
    )


def test_data_drift_stable():
    reference = make_reference(100)
    current = reference.sample(n=50, random_state=42).reset_index(drop=True)
    report = assess_data_drift(reference, current, min_reference_rows=50, min_current_rows=20)
    assert report["data_drift_detected"] is False
    assert report["concept_drift_assessed"] is False


def test_numeric_data_drift_detected():
    reference = make_reference(100)
    current = reference.sample(n=50, random_state=42).copy()
    current["MonthlyCharges"] = current["MonthlyCharges"] * 2 + 50
    current["tenure"] = current["tenure"] + 24
    report = assess_data_drift(
        reference,
        current,
        min_reference_rows=50,
        min_current_rows=20,
        min_drifted_feature_share=0.05,
    )
    assert report["data_drift_detected"] is True
    assert report["n_drifted_features"] >= 1
    assert report["concept_drift_assessed"] is False


def test_categorical_data_drift_detected():
    reference = make_reference(100)
    current = reference.sample(n=50, random_state=42).copy()
    current["Contract"] = "Month-to-month"
    current["PaymentMethod"] = "Electronic check"
    report = assess_data_drift(
        reference,
        current,
        min_reference_rows=50,
        min_current_rows=20,
        min_drifted_feature_share=0.05,
    )
    assert report["n_drifted_features"] >= 1


def test_insufficient_sample_no_alert():
    reference = make_reference(100)
    current = make_reference(5)
    report = assess_data_drift(reference, current, min_reference_rows=100, min_current_rows=50)
    assert report["data_drift_detected"] is False
    assert report["insufficient_data"] is True
    assert report["status"] == "insufficient_data"


def test_no_concept_drift_without_labels():
    current = make_reference(100).drop(columns=["churn"])
    performance = compute_performance(current, baseline_metrics={"f1": 1.0}, min_labels=1)
    assert performance["concept_drift_detected"] is False
    assert performance["performance_status"] == "not_assessed"
    assert performance["labels_available"] is False
    assert performance["metrics"] is None


def test_concept_drift_with_true_labels():
    current = make_reference(100)
    current["prediction"] = 1 - current["churn"]
    current["prediction_probability"] = 1 - current["prediction_probability"]
    performance = compute_performance(
        current, baseline_metrics={"f1": 1.0, "recall": 1.0, "accuracy": 1.0}, min_labels=10
    )
    assert performance["concept_drift_detected"] is True
    assert performance["labels_available"] is True
    assert "f1_drop" in performance["alerts"]


def test_prediction_store_and_ground_truth(tmp_path):
    path = tmp_path / "predictions.jsonl"
    record = PredictionRecord(
        prediction_id="p1",
        timestamp="2026-12-02T00:00:00+00:00",
        customer_id=safe_customer_id("CUST-1", hash_customer_id=True),
        model_name="customer-churn",
        model_version="1",
        model_uri="models:/customer-churn@champion",
        threshold=0.5,
        churn_probability=0.7,
        churn_prediction=1,
        features={"tenure": 12},
        true_label=None,
    )
    append_prediction(path, record)
    rows = read_jsonl(path)
    assert len(rows) == 1
    assert rows[0]["customer_id"] != "CUST-1"
    assert rows[0]["true_label"] is None


def test_evidently_report(tmp_path):
    reference = make_reference(100)
    current = reference.sample(n=50, random_state=42).copy()
    output_html = tmp_path / "evidently_report.html"
    output_json = tmp_path / "evidently_report.json"
    generate_evidently_report(
        reference_data=reference,
        current_data=current,
        output_html=output_html,
        output_json=output_json,
        include_classification=True,
    )
    assert output_html.exists()
    assert output_json.exists()
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)


def test_monitoring_service_writes_report(tmp_path):
    config = MonitoringConfig(
        monitoring_dir=tmp_path / "monitoring",
        reports_dir=tmp_path / "reports",
        reference_data_path=tmp_path / "reference.csv",
        predictions_path=tmp_path / "predictions.jsonl",
        ground_truth_path=tmp_path / "ground_truth.jsonl",
        min_reference_rows=50,
        min_current_rows=20,
        min_labels_for_concept_drift=1,
    )
    reference = make_reference(100)
    reference.to_csv(config.reference_data_path, index=False)

    service = MonitoringService(config=config)
    record = service.record_prediction(
        features={"tenure": 12, "MonthlyCharges": 29.85, "Contract": "Month-to-month"},
        churn_probability=0.7,
        churn_prediction=1,
        threshold=0.5,
        model_name="customer-churn",
        model_version="1",
        model_uri="models:/customer-churn@champion",
        customer_id="CUST-1",
    )
    service.record_ground_truth(true_label=1, prediction_id=record.prediction_id)

    output_dir = tmp_path / "out"
    current = make_reference(50)
    current.to_csv(tmp_path / "current.csv", index=False)

    report = service.run_monitoring(
        current_data_path=tmp_path / "current.csv",
        output_dir=output_dir,
        min_current_rows=20,
        min_labels=1,
    )

    assert (output_dir / "monitoring_report.json").exists()
    assert (output_dir / "alerts.json").exists()
    assert (output_dir / "evidently_report.html").exists()
    assert report["metrics"]["prediction_count"] == 1
    assert report["metrics"]["ground_truth_count"] == 1
