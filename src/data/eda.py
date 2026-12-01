from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from data.quality import categorical_summary, class_balance_report, numeric_summary
from data.schema import CATEGORICAL_FEATURES, CLEAN_TARGET_COLUMN, NUMERIC_FEATURES


def churn_rate_by_category(
    df: pd.DataFrame, target_column: str = CLEAN_TARGET_COLUMN
) -> pd.DataFrame:
    rows = []
    total_target_mean = float(df[target_column].mean()) if len(df) else 0.0
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        grouped = df.groupby(col, dropna=False)[target_column].agg(["count", "mean"]).reset_index()
        grouped.columns = ["value", "count", "churn_rate"]
        grouped["column"] = col
        grouped["value"] = grouped["value"].astype(str)
        grouped["churn_rate"] = grouped["churn_rate"].fillna(0.0)
        grouped["global_churn_rate"] = total_target_mean
        rows.append(grouped[["column", "value", "count", "churn_rate", "global_churn_rate"]])
    if not rows:
        return pd.DataFrame(columns=["column", "value", "count", "churn_rate", "global_churn_rate"])
    return pd.concat(rows, ignore_index=True)


def run_eda(
    df: pd.DataFrame, output_dir: str | Path, target_column: str = CLEAN_TARGET_COLUMN
) -> dict:
    """EDA diagnostique reproductible, sans apprendre de transformation."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    numeric_cols = [c for c in NUMERIC_FEATURES + [target_column] if c in df.columns]
    numeric = numeric_summary(df, numeric_cols)
    categorical = categorical_summary(df, [c for c in CATEGORICAL_FEATURES if c in df.columns])
    churn_by_category = churn_rate_by_category(df, target_column)
    balance = class_balance_report(df, target_column)
    correlation = df[numeric_cols].corr(numeric_only=True).round(6)

    numeric.to_csv(output_dir / "eda_numeric_summary.csv", index=False)
    categorical.to_csv(output_dir / "eda_categorical_summary.csv", index=False)
    churn_by_category.to_csv(output_dir / "eda_churn_rate_by_category.csv", index=False)
    balance.to_csv(output_dir / "eda_class_balance.csv", index=False)
    correlation.to_csv(output_dir / "eda_correlation_matrix.csv")

    summary = {
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "global_churn_rate": float(df[target_column].mean()) if len(df) else 0.0,
        "numeric_columns": numeric_cols,
        "categorical_columns": [c for c in CATEGORICAL_FEATURES if c in df.columns],
        "note": (
            "EDA diagnostique uniquement. "
            "Les transformations apprises sont fittées sur train uniquement."
        ),
    }

    with (output_dir / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
