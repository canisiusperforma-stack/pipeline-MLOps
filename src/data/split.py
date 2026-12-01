from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from data.schema import CLEAN_TARGET_COLUMN, RANDOM_STATE


@dataclass(frozen=True)
class DatasetSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def stratified_train_validation_test_split(
    df: pd.DataFrame,
    target_column: str = CLEAN_TARGET_COLUMN,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> DatasetSplits:
    """Split stratifié 70/15/15 par défaut, sans supprimer d'observation."""
    if validation_size <= 0 or test_size <= 0:
        raise ValueError("validation_size et test_size doivent être > 0")
    if validation_size + test_size >= 1:
        raise ValueError("validation_size + test_size doit être < 1")
    if target_column not in df.columns:
        raise ValueError(f"Colonne cible manquante: {target_column}")
    if df[target_column].isna().any():
        raise ValueError("Cible manquante interdite avant split")
    if df[target_column].nunique() < 2:
        raise ValueError("Split stratifié impossible avec une seule classe")

    train_df, temp_df = train_test_split(
        df,
        test_size=validation_size + test_size,
        random_state=random_state,
        stratify=df[target_column],
    )

    validation_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / (validation_size + test_size),
        random_state=random_state,
        stratify=temp_df[target_column],
    )

    return DatasetSplits(
        train=train_df.reset_index(drop=True),
        validation=validation_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )
