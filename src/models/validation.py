"""Garde-fou validation : jamais enregistrer/promouvoir un modèle qui échoue.

La sélection utilise la métrique `f1` sur validation (jamais test). Un modèle n'est
enregistré sous `customer-churn` ni promu `champion` que s'il passe ce gate, et
n'est servi qu'après validation. `customer_id`/`churn` ne sont jamais features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ModelValidationError(RuntimeError):
    """Levée quand un modèle échoue la validation : pas de registration ni serving."""


@dataclass(frozen=True)
class ValidationGate:
    """Seuils minimaux sur les métriques de validation (jamais test)."""

    min_f1: float = 0.0
    min_recall: float = 0.0
    min_precision: float = 0.0
    min_accuracy: float = 0.0
    min_roc_auc: float = 0.0
    min_balanced_accuracy: float = 0.0
    # Exige validation_f1 > baseline_f1 (ex: dummy most-frequent) pour enregistrer.
    require_beats_baseline: bool = True


def _metric(metrics: dict[str, Any], name: str) -> float | None:
    value = metrics.get(name)
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result:  # NaN
        return None
    return result


def check_validation_gate(
    metrics: dict[str, Any],
    gate: ValidationGate,
    baseline_f1: float | None = None,
) -> list[str]:
    """Retourne la liste des échecs (vide = validation réussie). Ne touche pas test."""
    failures: list[str] = []

    checks = (
        ("f1", gate.min_f1),
        ("recall", gate.min_recall),
        ("precision", gate.min_precision),
        ("accuracy", gate.min_accuracy),
        ("roc_auc", gate.min_roc_auc),
        ("balanced_accuracy", gate.min_balanced_accuracy),
    )
    for name, minimum in checks:
        if minimum is None or minimum <= 0.0:
            continue
        value = _metric(metrics, name)
        if value is None:
            failures.append(f"{name}_missing_or_nan")
        elif value < minimum:
            failures.append(f"{name}_{value:.4f}_below_min_{minimum:.4f}")

    if gate.require_beats_baseline and baseline_f1 is not None:
        f1 = _metric(metrics, "f1")
        if f1 is None or f1 <= baseline_f1:
            failures.append(f"f1_{f1}_not_above_baseline_{baseline_f1}")

    return failures


def assert_validation_passed(
    metrics: dict[str, Any],
    gate: ValidationGate,
    baseline_f1: float | None = None,
) -> None:
    """Lève ModelValidationError si validation échoue. Pas de registration."""
    failures = check_validation_gate(metrics, gate, baseline_f1=baseline_f1)
    if failures:
        raise ModelValidationError(
            "Validation failed; not registering or promoting model: " + ", ".join(failures)
        )
