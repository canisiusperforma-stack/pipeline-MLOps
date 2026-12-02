from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from data.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from monitoring.prediction_store import FEATURE_COLUMNS


@dataclass
class FeatureDrift:
    feature: str
    kind: str
    n_reference: int
    n_current: int
    n_reference_missing: int
    n_current_missing: int
    reference_missing_rate: float
    current_missing_rate: float
    psi: float
    statistic: float | None
    p_value: float | None
    test: str
    drifted: bool
    warning: bool
    severity: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    # Quantile bins appris sur reference. On évite bins infinis.
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = ref_counts / max(len(ref), 1)
    cur_pct = cur_counts / max(len(cur), 1)

    # Smoothing pour éviter log(0).
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    ref = reference.fillna("__MISSING__").astype(str)
    cur = current.fillna("__MISSING__").astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()) | {"__MISSING__"})
    if not categories:
        return 0.0

    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)

    ref_pct = ref_counts / max(len(ref), 1)
    cur_pct = cur_counts / max(len(cur), 1)

    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _numeric_drift(
    reference: pd.Series, current: pd.Series, alpha: float
) -> tuple[float | None, float | None, bool]:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) < 2 or len(cur) < 2:
        return None, None, False
    try:
        result = stats.ks_2samp(ref, cur, alternative="two-sided", method="auto")
        statistic = _safe_float(result.statistic)
        p_value = _safe_float(result.pvalue)
        drifted = bool(p_value is not None and p_value < alpha)
        return statistic, p_value, drifted
    except ValueError:
        return None, None, False


def _categorical_drift(
    reference: pd.Series, current: pd.Series, alpha: float
) -> tuple[float | None, float | None, bool]:
    ref = reference.fillna("__MISSING__").astype(str)
    cur = current.fillna("__MISSING__").astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()) | {"__MISSING__"})
    if len(categories) < 2:
        return None, None, False

    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)

    table = np.vstack([ref_counts, cur_counts])
    # Retirer colonnes vides pour éviter warnings.
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:
        return None, None, False

    try:
        result = stats.chi2_contingency(table)
        statistic = _safe_float(result.statistic)
        p_value = _safe_float(result.pvalue)
        drifted = bool(p_value is not None and p_value < alpha)
        return statistic, p_value, drifted
    except ValueError:
        return None, None, False


def _severity(psi: float, drifted: bool, warning: bool, insufficient: bool) -> str:
    if insufficient:
        return "insufficient_data"
    if psi >= 0.2 or drifted:
        return "alert"
    if psi >= 0.1 or warning:
        return "warning"
    return "ok"


def assess_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    feature: str,
    kind: str,
    psi_warning_threshold: float = 0.1,
    psi_alert_threshold: float = 0.2,
    ks_alpha: float = 0.01,
    categorical_alpha: float = 0.01,
    min_reference_rows: int = 100,
    min_current_rows: int = 50,
) -> FeatureDrift:
    ref_series = reference[feature] if feature in reference.columns else pd.Series(dtype=object)
    cur_series = current[feature] if feature in current.columns else pd.Series(dtype=object)

    n_reference = int(ref_series.notna().sum())
    n_current = int(cur_series.notna().sum())
    n_reference_missing = int(ref_series.isna().sum())
    n_current_missing = int(cur_series.isna().sum())
    ref_missing_rate = n_reference_missing / max(len(ref_series), 1)
    cur_missing_rate = n_current_missing / max(len(cur_series), 1)

    if kind == "numeric":
        psi = _psi_numeric(ref_series, cur_series)
        statistic, p_value, test_drifted = _numeric_drift(ref_series, cur_series, ks_alpha)
        test = "ks_2samp"
    else:
        psi = _psi_categorical(ref_series, cur_series)
        statistic, p_value, test_drifted = _categorical_drift(
            ref_series, cur_series, categorical_alpha
        )
        test = "chi2_contingency"

    insufficient = n_reference < min_reference_rows or n_current < min_current_rows
    drifted = bool(not insufficient and (psi >= psi_alert_threshold or test_drifted))
    warning = bool(not insufficient and (psi >= psi_warning_threshold or test_drifted))

    details = {
        "psi_warning_threshold": psi_warning_threshold,
        "psi_alert_threshold": psi_alert_threshold,
        "alpha": ks_alpha if kind == "numeric" else categorical_alpha,
        "insufficient_data": insufficient,
        "reference_missing_rate": ref_missing_rate,
        "current_missing_rate": cur_missing_rate,
        "missing_rate_delta": cur_missing_rate - ref_missing_rate,
        "reference_categories": sorted(ref_series.dropna().astype(str).unique())[:50]
        if kind == "categorical"
        else None,
        "current_categories": sorted(cur_series.dropna().astype(str).unique())[:50]
        if kind == "categorical"
        else None,
        "new_categories": sorted(
            set(cur_series.dropna().astype(str)) - set(ref_series.dropna().astype(str))
        )
        if kind == "categorical"
        else None,
    }

    return FeatureDrift(
        feature=feature,
        kind=kind,
        n_reference=n_reference,
        n_current=n_current,
        n_reference_missing=n_reference_missing,
        n_current_missing=n_current_missing,
        reference_missing_rate=ref_missing_rate,
        current_missing_rate=cur_missing_rate,
        psi=psi,
        statistic=statistic,
        p_value=p_value,
        test=test,
        drifted=drifted,
        warning=warning,
        severity=_severity(psi, drifted, warning, insufficient),
        details=details,
    )


def assess_data_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    feature_columns: list[str] | None = None,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    psi_warning_threshold: float = 0.1,
    psi_alert_threshold: float = 0.2,
    ks_alpha: float = 0.01,
    categorical_alpha: float = 0.01,
    min_drifted_feature_share: float = 0.10,
    min_reference_rows: int = 100,
    min_current_rows: int = 50,
) -> dict[str, Any]:
    """Compare reference vs current. Data Drift seulement, pas Concept Drift."""
    numeric_features = numeric_features or NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES
    feature_columns = feature_columns or FEATURE_COLUMNS

    if feature_columns == FEATURE_COLUMNS:
        features = numeric_features + categorical_features
    else:
        features = feature_columns
        numeric_features = [c for c in features if c in numeric_features]
        categorical_features = [c for c in features if c in categorical_features]

    feature_results: list[FeatureDrift] = []

    for feature in features:
        kind = "numeric" if feature in numeric_features else "categorical"
        feature_results.append(
            assess_feature_drift(
                reference=reference,
                current=current,
                feature=feature,
                kind=kind,
                psi_warning_threshold=psi_warning_threshold,
                psi_alert_threshold=psi_alert_threshold,
                ks_alpha=ks_alpha,
                categorical_alpha=categorical_alpha,
                min_reference_rows=min_reference_rows,
                min_current_rows=min_current_rows,
            )
        )

    n_features = len(feature_results)
    n_drifted = sum(1 for result in feature_results if result.drifted)
    n_warning = sum(1 for result in feature_results if result.warning)
    drift_share = n_drifted / max(n_features, 1)
    warning_share = n_warning / max(n_features, 1)

    insufficient_global = len(reference) < min_reference_rows or len(current) < min_current_rows
    min_drifted_count = max(1, int(math.ceil(min_drifted_feature_share * n_features)))
    dataset_drift = bool(
        not insufficient_global
        and n_drifted >= min_drifted_count
        and drift_share >= min_drifted_feature_share
    )

    if insufficient_global:
        status = "insufficient_data"
    elif dataset_drift:
        status = "data_drift"
    elif n_warning > 0:
        status = "warning"
    else:
        status = "ok"

    return {
        "status": status,
        "data_drift_detected": dataset_drift,
        "concept_drift_assessed": False,
        "note": "Data Drift != Concept Drift. Concept Drift nécessite vraies labels + performance.",
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "n_features": n_features,
        "n_drifted_features": n_drifted,
        "n_warning_features": n_warning,
        "drift_share": drift_share,
        "warning_share": warning_share,
        "min_drifted_feature_share": min_drifted_feature_share,
        "min_drifted_count": min_drifted_count,
        "min_reference_rows": min_reference_rows,
        "min_current_rows": min_current_rows,
        "insufficient_data": insufficient_global,
        "features": [result.to_dict() for result in feature_results],
    }
