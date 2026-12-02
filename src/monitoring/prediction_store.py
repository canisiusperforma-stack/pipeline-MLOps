from __future__ import annotations

import hashlib
import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from data.schema import (
    CATEGORICAL_FEATURES,
    CLEAN_TARGET_COLUMN,
    IDENTIFIER_COLUMN,
    NUMERIC_FEATURES,
)

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = CLEAN_TARGET_COLUMN
PREDICTION_COLUMN = "prediction"
PROBABILITY_COLUMN = "prediction_probability"

_LOCK = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def safe_customer_id(customer_id: str | None, hash_customer_id: bool = True) -> str | None:
    if customer_id is None:
        return None
    if not hash_customer_id:
        return customer_id
    return sha256_text(customer_id)


@dataclass
class PredictionRecord:
    prediction_id: str
    timestamp: str
    customer_id: str | None
    model_name: str
    model_version: str | None
    model_uri: str
    threshold: float
    churn_probability: float
    churn_prediction: int
    features: dict[str, Any]
    request_id: str | None = None
    true_label: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # On ne bloque pas monitoring sur une ligne corrompue.
                continue
    return rows


def append_prediction(path: str | Path, record: PredictionRecord) -> None:
    append_jsonl(path, record.to_dict())


def append_ground_truth(path: str | Path, payload: dict[str, Any]) -> None:
    append_jsonl(path, payload)


def prediction_records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convertit predictions.jsonl en DataFrame monitoring features + prediction."""
    rows: list[dict[str, Any]] = []
    for record in records:
        features = record.get("features", {}) or {}
        row = {col: features.get(col) for col in FEATURE_COLUMNS}
        row[IDENTIFIER_COLUMN] = record.get("customer_id")
        row["prediction_id"] = record.get("prediction_id")
        row["timestamp"] = record.get("timestamp")
        row["model_name"] = record.get("model_name")
        row["model_version"] = record.get("model_version")
        row["model_uri"] = record.get("model_uri")
        row[PREDICTION_COLUMN] = record.get("churn_prediction")
        row[PROBABILITY_COLUMN] = record.get("churn_probability")
        row["threshold"] = record.get("threshold")
        if record.get("true_label") is not None:
            row[TARGET_COLUMN] = record.get("true_label")
        rows.append(row)
    return pd.DataFrame(rows)


def new_prediction_id() -> str:
    return str(uuid.uuid4())
