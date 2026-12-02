from __future__ import annotations

from monitoring.drift import assess_data_drift
from monitoring.performance import compute_performance
from scripts.generate_monitoring_scenarios import make_scenarios, make_synthetic_churn

RANDOM_STATE = 42


def test_synthetic_stable_scenario():
    reference = make_synthetic_churn(n=300, seed=RANDOM_STATE)
    scenarios = make_scenarios(reference, n=300)
    report = assess_data_drift(
        reference,
        scenarios["stable_no_drift"],
        min_reference_rows=100,
        min_current_rows=50,
        min_drifted_feature_share=0.10,
    )
    assert report["data_drift_detected"] is False


def test_synthetic_numeric_drift_scenario():
    reference = make_synthetic_churn(n=300, seed=RANDOM_STATE)
    scenarios = make_scenarios(reference, n=300)
    report = assess_data_drift(
        reference,
        scenarios["numeric_data_drift"],
        min_reference_rows=100,
        min_current_rows=50,
        min_drifted_feature_share=0.05,
    )
    assert report["data_drift_detected"] is True
    assert report["concept_drift_assessed"] is False


def test_synthetic_categorical_drift_scenario():
    reference = make_synthetic_churn(n=300, seed=RANDOM_STATE)
    scenarios = make_scenarios(reference, n=300)
    report = assess_data_drift(
        reference,
        scenarios["categorical_data_drift"],
        min_reference_rows=100,
        min_current_rows=50,
        min_drifted_feature_share=0.05,
    )
    assert report["n_drifted_features"] >= 1


def test_synthetic_missingness_drift_scenario():
    reference = make_synthetic_churn(n=300, seed=RANDOM_STATE)
    scenarios = make_scenarios(reference, n=300)
    report = assess_data_drift(
        reference,
        scenarios["missingness_drift"],
        min_reference_rows=100,
        min_current_rows=50,
        min_drifted_feature_share=0.05,
    )
    assert report["n_drifted_features"] >= 1 or report["n_warning_features"] >= 1


def test_synthetic_concept_drift_scenario():
    reference = make_synthetic_churn(n=300, seed=RANDOM_STATE)
    scenarios = make_scenarios(reference, n=300)
    current = scenarios["concept_drift_with_true_labels"]
    performance = compute_performance(
        current, baseline_metrics={"f1": 1.0, "recall": 1.0, "accuracy": 1.0}, min_labels=50
    )
    assert performance["concept_drift_detected"] is True


def test_synthetic_data_drift_without_true_labels():
    reference = make_synthetic_churn(n=300, seed=RANDOM_STATE)
    scenarios = make_scenarios(reference, n=300)
    current = scenarios["data_drift_without_true_labels"]
    performance = compute_performance(current, baseline_metrics={"f1": 1.0}, min_labels=50)
    assert performance["performance_status"] == "not_assessed"
    assert performance["concept_drift_detected"] is False


def test_synthetic_insufficient_sample_no_alert():
    reference = make_synthetic_churn(n=300, seed=RANDOM_STATE)
    scenarios = make_scenarios(reference, n=300)
    report = assess_data_drift(
        reference,
        scenarios["insufficient_sample_no_alert"],
        min_reference_rows=100,
        min_current_rows=50,
    )
    assert report["data_drift_detected"] is False
    assert report["insufficient_data"] is True
