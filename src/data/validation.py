from __future__ import annotations

import pandas as pd

from data.schema import (
    CATEGORICAL_DOMAINS,
    CLEAN_TARGET_COLUMN,
    IDENTIFIER_COLUMN,
    REQUIRED_RAW_COLUMNS,
    TARGET_COLUMN,
)


class DataValidationError(ValueError):
    """Erreur de validation automatique des données."""


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise DataValidationError(f"Colonnes manquantes: {missing}")


def _check_domain(df: pd.DataFrame, column: str, domain: set[str]) -> None:
    if column not in df.columns:
        return
    values = df[column].dropna().astype(str)
    invalid_mask = ~values.isin(domain)
    if invalid_mask.any():
        bad_values = sorted(values.loc[invalid_mask].unique())
        raise DataValidationError(f"Valeurs invalides dans {column}: {bad_values}")


def validate_raw_telco_churn(df: pd.DataFrame) -> None:
    """Valide le dataset brut Telco Customer Churn."""
    _require_columns(df, REQUIRED_RAW_COLUMNS)

    if df.empty:
        raise DataValidationError("Dataset vide")

    if df[TARGET_COLUMN].isna().any():
        raise DataValidationError("Cible Churn manquante")

    if df[IDENTIFIER_COLUMN].isna().any():
        raise DataValidationError("customerID manquant")

    if df[IDENTIFIER_COLUMN].duplicated().any():
        raise DataValidationError("customerID dupliqué")

    for column, domain in CATEGORICAL_DOMAINS.items():
        _check_domain(df, column, domain)

    # Conversions strictes : échec rapide si types invalides
    try:
        numeric_senior = pd.to_numeric(df["SeniorCitizen"], errors="raise")
        numeric_tenure = pd.to_numeric(df["tenure"], errors="raise")
        numeric_monthly = pd.to_numeric(df["MonthlyCharges"], errors="raise")
    except ValueError as exc:
        raise DataValidationError(f"Type numérique invalide: {exc}") from exc

    if not numeric_senior.isin([0, 1]).all():
        raise DataValidationError("SeniorCitizen hors domaine 0/1")

    if (numeric_tenure < 0).any():
        raise DataValidationError("tenure négative")

    if (numeric_monthly < 0).any():
        raise DataValidationError("MonthlyCharges négatif")


def validate_cleaned_telco_churn(df: pd.DataFrame) -> None:
    """Valide le dataset nettoyé avant split et preprocessing."""
    _require_columns(df, REQUIRED_RAW_COLUMNS + [CLEAN_TARGET_COLUMN])

    if df.empty:
        raise DataValidationError("Dataset propre vide")

    if df[TARGET_COLUMN].isna().any():
        raise DataValidationError("Cible Churn manquante")

    if not df[TARGET_COLUMN].isin(["Yes", "No"]).all():
        raise DataValidationError("Cible Churn invalide")

    if df[CLEAN_TARGET_COLUMN].isna().any():
        raise DataValidationError("Cible churn manquante")

    if not df[CLEAN_TARGET_COLUMN].isin([0, 1]).all():
        raise DataValidationError("Cible churn non binaire")

    if df[IDENTIFIER_COLUMN].isna().any():
        raise DataValidationError("customerID manquant")

    if df[IDENTIFIER_COLUMN].duplicated().any():
        raise DataValidationError("customerID dupliqué")

    if not df["SeniorCitizen"].isin([0, 1]).all():
        raise DataValidationError("SeniorCitizen hors domaine 0/1")

    if (df["tenure"] < 0).any():
        raise DataValidationError("tenure négative")

    if (df["MonthlyCharges"] < 0).any():
        raise DataValidationError("MonthlyCharges négatif")

    if df["TotalCharges"].notna().any() and (df["TotalCharges"].dropna() < 0).any():
        raise DataValidationError("TotalCharges négatif")

    for column, domain in CATEGORICAL_DOMAINS.items():
        _check_domain(df, column, domain)
