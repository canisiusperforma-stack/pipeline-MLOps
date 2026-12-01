from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline


def json_safe(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value):
        return None
    return value


def save_json(payload: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_safe),
        encoding="utf-8",
    )
    return path


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def save_model_artifacts(
    pipeline: Pipeline,
    output_dir: str | Path,
    model_name: str,
    metadata: dict[str, Any],
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = output_dir / "pipeline.joblib"
    preprocessor_path = output_dir / "preprocessor.joblib"
    classifier_path = output_dir / "classifier.joblib"

    joblib.dump(pipeline, pipeline_path)
    joblib.dump(pipeline.named_steps["preprocessor"], preprocessor_path)
    joblib.dump(pipeline.named_steps["classifier"], classifier_path)

    metadata = {
        **metadata,
        "model_name": model_name,
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "artifacts": {
            "pipeline": str(pipeline_path),
            "preprocessor": str(preprocessor_path),
            "classifier": str(classifier_path),
        },
    }

    save_json(metadata, output_dir / "metadata.json")
    save_json(metadata, output_dir / "model_card.json")

    return pipeline_path
