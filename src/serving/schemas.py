from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Gender = Literal["Male", "Female"]
YesNo = Literal["Yes", "No"]
MultipleLines = Literal["Yes", "No", "No phone service"]
InternetService = Literal["DSL", "Fiber optic", "No"]
InternetServiceFeature = Literal["Yes", "No", "No internet service"]
Contract = Literal["Month-to-month", "One year", "Two year"]
PaymentMethod = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


class CustomerChurnFeatures(BaseModel):
    """Features exactement attendues par le pipeline scikit-learn."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    gender: Gender
    SeniorCitizen: int = Field(ge=0, le=1, description="0 = non senior, 1 = senior")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, description="Ancienneté en mois")
    PhoneService: YesNo
    MultipleLines: MultipleLines
    InternetService: InternetService
    OnlineSecurity: InternetServiceFeature
    OnlineBackup: InternetServiceFeature
    DeviceProtection: InternetServiceFeature
    TechSupport: InternetServiceFeature
    StreamingTV: InternetServiceFeature
    StreamingMovies: InternetServiceFeature
    Contract: Contract
    PaperlessBilling: YesNo
    PaymentMethod: PaymentMethod
    MonthlyCharges: float = Field(ge=0, allow_inf_nan=False, description="Facturation mensuelle")
    TotalCharges: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Facturation totale ; null autorisé et imputé par le pipeline",
    )


class PredictionRequest(BaseModel):
    """Requête POST /predict."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str | None = Field(
        default=None, description="Identifiant de suivi, exclu des features ML"
    )
    features: CustomerChurnFeatures
    threshold: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Seuil optionnel ; sinon metadata modèle"
    )


class PredictionResponse(BaseModel):
    """Réponse POST /predict."""

    customer_id: str | None
    prediction_id: str | None = None
    churn_probability: float = Field(ge=0.0, le=1.0)
    churn_prediction: int = Field(ge=0, le=1)
    threshold: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str | None
    model_uri: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None
    model_version: str | None
    model_uri: str | None


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str | None
    model_uri: str
    model_source: str
    threshold: float


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None
