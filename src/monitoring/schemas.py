from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class GroundTruth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: str | None = None
    customer_id: str | None = None
    true_label: int = Field(ge=0, le=1)
    timestamp: str | None = None
    source: str = "label_store"


class MonitoringRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_data_path: str | None = None
    reference_data_path: str | None = None
    ground_truth_path: str | None = None
    predictions_path: str | None = None
    output_dir: str | None = None
    min_current_rows: int | None = Field(default=None, ge=1)
    min_labels: int | None = Field(default=None, ge=1)
