from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data.schema import (
    CATEGORICAL_FEATURES,
    CLEAN_TARGET_COLUMN,
    IDENTIFIER_COLUMN,
    NON_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


def numeric_transformer() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def categorical_transformer() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Construit le preprocessing scikit-learn. Ne fit pas les données."""
    numeric_features = numeric_features or NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer(), numeric_features),
            ("categorical", categorical_transformer(), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Colonnes features : exclut identifiant et cible."""
    return [col for col in df.columns if col not in NON_FEATURE_COLUMNS]


def split_xy(
    df: pd.DataFrame, target_column: str = CLEAN_TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare X et y, exclut customerID, Churn, churn."""
    if target_column not in df.columns:
        raise ValueError(f"Cible manquante: {target_column}")

    X = df[feature_columns(df)].copy()
    y = df[target_column].copy().astype(int)

    leaked = [
        col for col in [IDENTIFIER_COLUMN, TARGET_COLUMN, CLEAN_TARGET_COLUMN] if col in X.columns
    ]
    if leaked:
        raise ValueError(f"Colonnes de leakage dans X: {leaked}")

    return X, y


def fit_transform_train_only(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[Any, Any, Any]:
    """Fit uniquement sur train, transform val/test. Anti data leakage."""
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_validation_transformed = preprocessor.transform(X_validation)
    X_test_transformed = preprocessor.transform(X_test)
    return X_train_transformed, X_validation_transformed, X_test_transformed


def transformed_to_frame(
    transformed: Any,
    preprocessor: ColumnTransformer,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    names = preprocessor.get_feature_names_out()
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    arr = np.asarray(transformed)
    return pd.DataFrame(arr, columns=names, index=index).reset_index(drop=True)


def save_preprocessor(preprocessor: ColumnTransformer, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, path)
    return path


def save_feature_names(preprocessor: ColumnTransformer, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    path = output_dir / "feature_names.json"
    path.write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
