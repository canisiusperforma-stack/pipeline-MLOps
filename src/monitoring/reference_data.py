from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data.schema import CLEAN_TARGET_COLUMN, IDENTIFIER_COLUMN, TARGET_COLUMN
from monitoring.prediction_store import FEATURE_COLUMNS, PREDICTION_COLUMN, PROBABILITY_COLUMN

TARGET = CLEAN_TARGET_COLUMN


def predict_score(model, X: pd.DataFrame) -> np.ndarray:
    """Local pour éviter circular import serving <-> monitoring."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    raise ValueError("Modèle sans predict_proba/decision_function")


def feature_frame(df: pd.DataFrame, feature_columns: list[str] | None = None) -> pd.DataFrame:
    feature_columns = feature_columns or FEATURE_COLUMNS
    X = pd.DataFrame(index=df.index)
    for col in feature_columns:
        X[col] = df[col] if col in df.columns else pd.NA
    return X


def load_reference_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_reference_data(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def build_reference_data(
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path | None = None,
    target_column: str = TARGET,
    random_state: int = 42,
    reference_size: int | None = None,
) -> pd.DataFrame:
    """Reference = train representative, sans customerID, avec prediction si modèle dispo."""
    df = pd.read_csv(input_path)

    if target_column not in df.columns and TARGET_COLUMN in df.columns:
        df[target_column] = (df[TARGET_COLUMN].astype(str).str.lower() == "yes").astype(int)

    if reference_size is not None and reference_size > 0 and reference_size < len(df):
        df = df.sample(n=reference_size, random_state=random_state).reset_index(drop=True)

    X = feature_frame(df)

    reference = X.copy()
    if target_column in df.columns:
        reference[target_column] = df[target_column].astype(int).to_numpy()

    if model_path is not None and Path(model_path).exists():
        pipeline = joblib.load(model_path)
        score = predict_score(pipeline, X)
        reference[PREDICTION_COLUMN] = (score >= 0.5).astype(int)
        reference[PROBABILITY_COLUMN] = score

    reference = reference.drop(columns=[IDENTIFIER_COLUMN], errors="ignore")
    save_reference_data(reference, output_path)
    return reference
