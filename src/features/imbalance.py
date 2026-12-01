from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from data.schema import CLEAN_TARGET_COLUMN


def class_distribution(y: pd.Series | np.ndarray) -> pd.DataFrame:
    series = pd.Series(y)
    counts = series.value_counts(dropna=False).sort_index()
    total = len(series)
    return pd.DataFrame(
        {
            "class": counts.index.astype(str),
            "count": counts.values.astype(int),
            "rate": counts.values / total if total else 0,
        }
    ).reset_index(drop=True)


def balanced_class_weights(y_train: pd.Series | np.ndarray) -> dict[int, float]:
    """Calcule class weights sur train uniquement. Ne resample pas."""
    series = pd.Series(y_train).dropna().astype(int)
    classes = np.sort(series.unique())
    if len(classes) < 2:
        raise ValueError("class_weight balanced impossible avec une seule classe en train")
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=series.to_numpy())
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def save_class_balance_outputs(
    y_train: pd.Series,
    output_dir: str | Path,
    target_column: str = CLEAN_TARGET_COLUMN,
) -> dict[int, float]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    distribution = class_distribution(y_train)
    weights = balanced_class_weights(y_train)

    distribution.to_csv(output_dir / "class_balance.csv", index=False)
    with (output_dir / "class_weights.json").open("w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)

    return weights
