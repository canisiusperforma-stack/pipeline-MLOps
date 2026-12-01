from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from data.clean import clean_telco_churn
from data.eda import run_eda
from data.ingest import read_raw_csv
from data.quality import generate_quality_report
from data.schema import CLEAN_TARGET_COLUMN, RANDOM_STATE
from data.split import stratified_train_validation_test_split
from data.validation import validate_cleaned_telco_churn, validate_raw_telco_churn
from features.imbalance import save_class_balance_outputs
from features.preprocessing import (
    build_preprocessor,
    fit_transform_train_only,
    save_feature_names,
    save_preprocessor,
    split_xy,
    transformed_to_frame,
)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def prepare_dataset(
    raw_path: str | Path,
    interim_dir: str | Path,
    processed_dir: str | Path,
    reports_dir: str | Path,
    models_dir: str | Path,
    random_state: int = RANDOM_STATE,
    validation_size: float = 0.15,
    test_size: float = 0.15,
) -> dict[str, Any]:
    raw_path = Path(raw_path)
    interim_dir = Path(interim_dir)
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    models_dir = Path(models_dir)

    for directory in [interim_dir, processed_dir, reports_dir, models_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # 1. Lire brut sans modifier data/raw
    raw = read_raw_csv(raw_path)

    # 2. Valider schéma brut
    validate_raw_telco_churn(raw)

    # 3. Nettoyer/typer sans suppression
    cleaned = clean_telco_churn(raw)

    # 4. Valider schéma propre
    validate_cleaned_telco_churn(cleaned)

    # 5. Sauvegarder dataset intermédiaire propre
    cleaned_path = interim_dir / "cleaned_telco_customer_churn.csv"
    _write_csv(cleaned, cleaned_path)

    # 6. Rapports diagnostics, sans apprendre preprocessing
    quality_report = generate_quality_report(cleaned, reports_dir)
    eda_summary = run_eda(cleaned, reports_dir)

    # 7. Split stratifié
    splits = stratified_train_validation_test_split(
        cleaned,
        target_column=CLEAN_TARGET_COLUMN,
        validation_size=validation_size,
        test_size=test_size,
        random_state=random_state,
    )

    # 8. Sauvegarder splits bruts non transformés
    _write_csv(splits.train, processed_dir / "train.csv")
    _write_csv(splits.validation, processed_dir / "validation.csv")
    _write_csv(splits.test, processed_dir / "test.csv")

    # 9. X/y sans leakage
    X_train, y_train = split_xy(splits.train)
    X_validation, y_validation = split_xy(splits.validation)
    X_test, y_test = split_xy(splits.test)

    # 10. Fit preprocessor sur train uniquement
    preprocessor = build_preprocessor()
    X_train_t, X_validation_t, X_test_t = fit_transform_train_only(
        preprocessor,
        X_train,
        X_validation,
        X_test,
    )

    # 11. Sauvegarder transformés + target séparée pour phase training
    _write_csv(
        transformed_to_frame(X_train_t, preprocessor, X_train.index),
        processed_dir / "train_transformed.csv",
    )
    _write_csv(
        transformed_to_frame(X_validation_t, preprocessor, X_validation.index),
        processed_dir / "validation_transformed.csv",
    )
    _write_csv(
        transformed_to_frame(X_test_t, preprocessor, X_test.index),
        processed_dir / "test_transformed.csv",
    )

    y_train.to_frame(CLEAN_TARGET_COLUMN).reset_index(drop=True).to_csv(
        processed_dir / "y_train.csv", index=False
    )
    y_validation.to_frame(CLEAN_TARGET_COLUMN).reset_index(drop=True).to_csv(
        processed_dir / "y_validation.csv",
        index=False,
    )
    y_test.to_frame(CLEAN_TARGET_COLUMN).reset_index(drop=True).to_csv(
        processed_dir / "y_test.csv", index=False
    )

    # 12. Sauvegarder preprocessor + feature names
    preprocessor_path = save_preprocessor(preprocessor, models_dir)
    feature_names_path = save_feature_names(preprocessor, models_dir)

    # 13. Déséquilibre : diagnostic + poids train only
    class_weights = save_class_balance_outputs(y_train, reports_dir)

    split_summary = {
        "random_state": random_state,
        "n_rows_raw": int(len(raw)),
        "n_rows_cleaned": int(len(cleaned)),
        "n_rows_train": int(len(splits.train)),
        "n_rows_validation": int(len(splits.validation)),
        "n_rows_test": int(len(splits.test)),
        "n_features_input": int(len(X_train.columns)),
        "n_features_transformed": int(len(preprocessor.get_feature_names_out())),
        "target_column": CLEAN_TARGET_COLUMN,
        "stratified": True,
        "split": {
            "train": 1 - validation_size - test_size,
            "validation": validation_size,
            "test": test_size,
        },
        "no_arbitrary_row_removal": True,
        "no_data_leakage": "preprocessor.fit called on X_train only",
        "class_weights_train_only": class_weights,
        "outputs": {
            "cleaned": str(cleaned_path),
            "train": str(processed_dir / "train.csv"),
            "validation": str(processed_dir / "validation.csv"),
            "test": str(processed_dir / "test.csv"),
            "train_transformed": str(processed_dir / "train_transformed.csv"),
            "validation_transformed": str(processed_dir / "validation_transformed.csv"),
            "test_transformed": str(processed_dir / "test_transformed.csv"),
            "preprocessor": str(preprocessor_path),
            "feature_names": str(feature_names_path),
        },
    }

    with (processed_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2, ensure_ascii=False)

    return {
        "split_summary": split_summary,
        "quality_report": quality_report,
        "eda_summary": eda_summary,
        "class_weights": class_weights,
    }
