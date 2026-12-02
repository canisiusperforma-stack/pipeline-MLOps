from __future__ import annotations

from monitoring.performance import compute_performance


def assess_concept_drift(
    current_df,
    baseline_metrics: dict[str, float] | None = None,
    target_column: str = "churn",
    min_labels: int = 50,
    **thresholds,
) -> dict:
    """Concept Drift = dégradation réelle si vraies labels. Sinon not_assessed."""
    return compute_performance(
        current_df,
        baseline_metrics=baseline_metrics,
        target_column=target_column,
        min_labels=min_labels,
        **thresholds,
    )
