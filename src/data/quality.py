from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.schema import CLEAN_TARGET_COLUMN, IDENTIFIER_COLUMN, NUMERIC_FEATURES


def missing_values_report(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    missing = df.isna().sum()
    return (
        pd.DataFrame(
            {
                "column": missing.index,
                "n_missing": missing.values.astype(int),
                "missing_rate": missing.values / total if total else 0,
                "n_present": (total - missing.values).astype(int),
            }
        )
        .sort_values("n_missing", ascending=False)
        .reset_index(drop=True)
    )


def duplicates_report(
    df: pd.DataFrame, identifier_column: str | None = IDENTIFIER_COLUMN
) -> pd.DataFrame:
    exact_duplicate_mask = df.duplicated(keep=False)
    exact_duplicates = df.loc[exact_duplicate_mask].copy()
    exact_duplicates["duplicate_type"] = "exact_duplicate"

    frames = [exact_duplicates]

    if identifier_column and identifier_column in df.columns:
        id_duplicate_mask = df[identifier_column].notna() & df[identifier_column].duplicated(
            keep=False
        )
        id_duplicates = df.loc[id_duplicate_mask].copy()
        id_duplicates["duplicate_type"] = "duplicate_identifier"
        frames.append(id_duplicates)

    if not any(len(frame) for frame in frames):
        return pd.DataFrame(columns=list(df.columns) + ["duplicate_type"])

    return pd.concat(frames, ignore_index=True)


def numeric_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        rows.append(
            {
                "column": col,
                "count": int(series.notna().sum()),
                "n_missing": int(series.isna().sum()),
                "mean": float(series.mean()) if series.notna().any() else None,
                "std": float(series.std()) if series.notna().any() else None,
                "min": float(series.min()) if series.notna().any() else None,
                "p25": float(series.quantile(0.25)) if series.notna().any() else None,
                "p50": float(series.quantile(0.50)) if series.notna().any() else None,
                "p75": float(series.quantile(0.75)) if series.notna().any() else None,
                "max": float(series.max()) if series.notna().any() else None,
            }
        )
    return pd.DataFrame(rows)


def categorical_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total = len(df)
    for col in columns:
        if col not in df.columns:
            continue
        counts = df[col].value_counts(dropna=False)
        for value, count in counts.items():
            rows.append(
                {
                    "column": col,
                    "value": "<NA>" if pd.isna(value) else str(value),
                    "count": int(count),
                    "rate": float(count / total) if total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def outliers_iqr_report(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (series < lower) | (series > upper)
        rows.append(
            {
                "column": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower,
                "upper_bound": upper,
                "n_outliers": int(mask.sum()),
                "outlier_rate": float(mask.mean()),
                "action": "report_only_no_removal_no_clipping",
            }
        )
    return pd.DataFrame(rows)


def class_balance_report(
    df: pd.DataFrame, target_column: str = CLEAN_TARGET_COLUMN
) -> pd.DataFrame:
    counts = df[target_column].value_counts(dropna=False).sort_index()
    total = len(df)
    return pd.DataFrame(
        {
            "class": counts.index.astype(str),
            "count": counts.values.astype(int),
            "rate": counts.values / total if total else 0,
        }
    ).reset_index(drop=True)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    return value


def generate_quality_report(
    df: pd.DataFrame,
    output_dir: str | Path,
    target_column: str = CLEAN_TARGET_COLUMN,
    identifier_column: str = IDENTIFIER_COLUMN,
    numeric_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Génère un rapport qualité JSON + CSV, sans modifier les données."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    numeric_columns = numeric_columns or NUMERIC_FEATURES
    categorical_columns = categorical_columns or [
        col for col in df.columns if col not in numeric_columns + [identifier_column, target_column]
    ]

    missing = missing_values_report(df)
    duplicates = duplicates_report(df, identifier_column)
    numeric = numeric_summary(df, numeric_columns)
    categorical = categorical_summary(df, categorical_columns)
    outliers = outliers_iqr_report(df, numeric_columns)
    balance = (
        class_balance_report(df, target_column) if target_column in df.columns else pd.DataFrame()
    )

    missing.to_csv(output_dir / "missing_values.csv", index=False)
    duplicates.to_csv(output_dir / "duplicates_report.csv", index=False)
    numeric.to_csv(output_dir / "numeric_summary.csv", index=False)
    categorical.to_csv(output_dir / "categorical_summary.csv", index=False)
    outliers.to_csv(output_dir / "outliers_report.csv", index=False)
    balance.to_csv(output_dir / "class_balance.csv", index=False)

    report: dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "n_missing_total": int(df.isna().sum().sum()),
        "n_duplicated_rows_exact": int(df.duplicated(keep=False).sum()),
        "n_duplicated_identifiers": int(df[identifier_column].duplicated(keep=False).sum())
        if identifier_column in df.columns
        else 0,
        "n_outliers_reported": int(outliers["n_outliers"].sum()) if not outliers.empty else 0,
        "target_column": target_column,
        "class_balance": balance.to_dict(orient="records"),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "policy": {
            "no_arbitrary_row_removal": True,
            "no_silent_deduplication": True,
            "no_outlier_removal": True,
            "no_target_imputation": True,
            "numeric_imputation": "median_learned_on_train_only",
            "categorical_imputation": "most_frequent_learned_on_train_only",
        },
    }

    with (output_dir / "data_quality_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=_json_safe)

    return report
