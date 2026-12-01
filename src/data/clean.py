from __future__ import annotations

import numpy as np
import pandas as pd

from data.schema import (
    CATEGORICAL_FEATURES,
    CLEAN_TARGET_COLUMN,
    IDENTIFIER_COLUMN,
    NEGATIVE_TARGET,
    POSITIVE_TARGET,
    REQUIRED_RAW_COLUMNS,
    TARGET_COLUMN,
)

BLANK_REGEX = r"^\s*$"


def _strip_strings(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def clean_telco_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie et type le dataset sans supprimer d'observation."""
    missing_columns = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Colonnes obligatoires manquantes: {missing_columns}")

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    # Identifiant
    cleaned[IDENTIFIER_COLUMN] = _strip_strings(cleaned[IDENTIFIER_COLUMN])

    # Colonnes catégorielles : strip uniquement, pas de mapping arbitraire
    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = _strip_strings(cleaned[col])

    # SeniorCitizen : sémantique binaire mais valeur numérique
    cleaned["SeniorCitizen"] = pd.to_numeric(
        _strip_strings(cleaned["SeniorCitizen"]),
        errors="raise",
    ).astype("int64")

    # tenure : entier mois, 0 autorisé
    cleaned["tenure"] = pd.to_numeric(
        _strip_strings(cleaned["tenure"]),
        errors="raise",
    ).astype("int64")

    # MonthlyCharges : numérique
    cleaned["MonthlyCharges"] = pd.to_numeric(
        _strip_strings(cleaned["MonthlyCharges"]),
        errors="raise",
    ).astype("float64")

    # TotalCharges : numérique, chaîne vide -> NaN, pas de suppression
    total_charges = _strip_strings(cleaned["TotalCharges"]).replace(BLANK_REGEX, np.nan, regex=True)
    cleaned["TotalCharges"] = pd.to_numeric(total_charges, errors="coerce").astype("float64")

    # Cible
    cleaned[TARGET_COLUMN] = _strip_strings(cleaned[TARGET_COLUMN]).str.title()

    target_map = {POSITIVE_TARGET: 1, NEGATIVE_TARGET: 0}
    cleaned[CLEAN_TARGET_COLUMN] = cleaned[TARGET_COLUMN].map(target_map)

    if cleaned[TARGET_COLUMN].isna().any():
        raise ValueError("Cible Churn manquante détectée")

    if not cleaned[TARGET_COLUMN].isin([POSITIVE_TARGET, NEGATIVE_TARGET]).all():
        invalid = sorted(
            cleaned.loc[
                ~cleaned[TARGET_COLUMN].isin([POSITIVE_TARGET, NEGATIVE_TARGET]),
                TARGET_COLUMN,
            ].unique()
        )
        raise ValueError(f"Valeurs cible invalides: {invalid}")

    if cleaned[CLEAN_TARGET_COLUMN].isna().any():
        raise ValueError("Impossible de convertir Churn en churn binaire")

    cleaned[CLEAN_TARGET_COLUMN] = cleaned[CLEAN_TARGET_COLUMN].astype("int8")

    return cleaned
