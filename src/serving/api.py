from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from monitoring.config import MonitoringConfig
from monitoring.schemas import GroundTruth, MonitoringRunRequest
from monitoring.service import MonitoringService
from serving.config import ServingConfig, api_key_value
from serving.model_loader import LoadedModel, ModelLoadingError, load_model
from serving.predictor import PredictionError, predict_churn
from serving.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

config = ServingConfig.from_env()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Charge modèle une seule fois au démarrage. Ne réentraîne jamais."""
    try:
        app.state.model = load_model(config)
    except ModelLoadingError as exc:
        logger.exception("Échec chargement modèle au démarrage: %s", exc)
        raise

    app.state.ready = True
    app.state.monitoring = MonitoringService(config=MonitoringConfig.from_env())
    try:
        yield
    finally:
        app.state.ready = False
        app.state.model = None


app = FastAPI(
    title=config.app_name,
    version=config.app_version,
    description=(
        "API REST Customer Churn Prediction. "
        "Charge modèle MLflow Registry ou joblib local au démarrage. "
        "POST /predict valide features avec Pydantic. "
        "GET /health vérifie état. Swagger /docs."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    responses={
        422: {"model": ErrorResponse, "description": "Validation input"},
        500: {"model": ErrorResponse, "description": "Erreur interne"},
        503: {"model": ErrorResponse, "description": "Modèle indisponible"},
    },
)

if config.cors_allow_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_allow_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        start = time.perf_counter()

        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000

        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response


app.add_middleware(RequestLoggingMiddleware)


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Protection simple optionnelle. Secret via API_KEY, jamais commité."""

    async def dispatch(self, request: Request, call_next):
        secret = api_key_value(config)
        if not secret:
            return await call_next(request)

        public_paths = {"/health", "/docs", "/redoc", "/openapi.json"}
        if request.url.path in public_paths:
            return await call_next(request)

        if request.headers.get("X-API-Key") != secret:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": "unauthorized", "detail": "X-API-Key invalide"},
            )

        return await call_next(request)


app.add_middleware(APIKeyMiddleware)


def get_loaded_model(request: Request) -> LoadedModel:
    model = getattr(request.app.state, "model", None)
    ready = getattr(request.app.state, "ready", False)

    if not ready or model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modèle non chargé ou service non prêt",
        )

    return model


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "validation_error",
            "detail": jsonable_encoder(exc.errors()),
            "request_id": request_id,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "http_error",
            "detail": exc.detail,
            "request_id": request_id,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    logger.exception("request_id=%s unhandled_error=%s", request_id, exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_server_error",
            "detail": "Une erreur interne est survenue",
            "request_id": request_id,
        },
    )


@app.get("/", tags=["system"])
def root() -> dict:
    return {
        "name": config.app_name,
        "version": config.app_version,
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["system"],
    summary="Health check",
)
def health(request: Request) -> HealthResponse:
    model: LoadedModel | None = getattr(request.app.state, "model", None)
    ready = getattr(request.app.state, "ready", False)
    model_loaded = ready and model is not None

    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_name=model.model_name if model else None,
        model_version=model.model_version if model else None,
        model_uri=model.model_uri if model else None,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["model"],
    summary="Modèle chargé",
)
def model_info(model: LoadedModel = Depends(get_loaded_model)) -> ModelInfoResponse:
    return ModelInfoResponse(
        model_name=model.model_name,
        model_version=model.model_version,
        model_uri=model.model_uri,
        model_source=model.model_source,
        threshold=model.threshold,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["prediction"],
    summary="Predict churn",
    responses={
        422: {"model": ErrorResponse, "description": "Données invalides"},
        500: {"model": ErrorResponse, "description": "Erreur inférence"},
        503: {"model": ErrorResponse, "description": "Modèle indisponible"},
    },
)
def predict(
    payload: PredictionRequest,
    request: Request,
    model: LoadedModel = Depends(get_loaded_model),
) -> PredictionResponse:
    """Prédit churn. `customer_id` est traçant, exclu des features. `features` validées Pydantic."""
    try:
        result = predict_churn(model, payload)
    except PredictionError as exc:
        monitoring = getattr(request.app.state, "monitoring", None)
        if monitoring is not None:
            monitoring.record_error(str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Erreur inférence")
        monitoring = getattr(request.app.state, "monitoring", None)
        if monitoring is not None:
            monitoring.record_error("prediction_error")
        raise HTTPException(status_code=500, detail="Erreur inférence modèle") from exc

    request_id = request.headers.get("X-Request-ID")
    prediction_id = None

    monitoring = getattr(request.app.state, "monitoring", None)
    if monitoring is not None:
        try:
            record = monitoring.record_prediction(
                features=payload.features.model_dump(),
                churn_probability=result["churn_probability"],
                churn_prediction=result["churn_prediction"],
                threshold=result["threshold"],
                model_name=result["model_name"],
                model_version=result["model_version"],
                model_uri=result["model_uri"],
                customer_id=payload.customer_id,
                request_id=request_id,
                metadata={"endpoint": "/predict"},
            )
            prediction_id = record.prediction_id
        except Exception as exc:  # noqa: BLE001
            # Monitoring ne doit pas casser l'inférence.
            logger.warning("monitoring_logging_failed error=%s", exc)

    return PredictionResponse(**result, prediction_id=prediction_id)


@app.get("/monitoring/metrics", tags=["monitoring"], summary="Métriques monitoring")
def monitoring_metrics(request: Request) -> dict:
    monitoring = getattr(request.app.state, "monitoring", None)
    if monitoring is None:
        raise HTTPException(status_code=503, detail="Monitoring non initialisé")
    return monitoring.metrics_snapshot()


@app.get("/metrics", tags=["monitoring"], summary="Métriques monitoring alias")
def metrics(request: Request) -> dict:
    return monitoring_metrics(request)


@app.post("/monitoring/ground-truth", tags=["monitoring"], summary="Ajouter vraie label")
def monitoring_ground_truth(payload: GroundTruth, request: Request) -> dict:
    monitoring = getattr(request.app.state, "monitoring", None)
    if monitoring is None:
        raise HTTPException(status_code=503, detail="Monitoring non initialisé")
    recorded = monitoring.record_ground_truth(
        true_label=payload.true_label,
        prediction_id=payload.prediction_id,
        customer_id=payload.customer_id,
        timestamp=payload.timestamp,
        source=payload.source,
    )
    return {"status": "ok", "recorded": recorded}


@app.post("/monitoring/run", tags=["monitoring"], summary="Exécuter monitoring drift + performance")
def monitoring_run(payload: MonitoringRunRequest, request: Request) -> dict:
    monitoring = getattr(request.app.state, "monitoring", None)
    if monitoring is None:
        raise HTTPException(status_code=503, detail="Monitoring non initialisé")
    report = monitoring.run_monitoring(
        current_data_path=payload.current_data_path,
        reference_data_path=payload.reference_data_path,
        predictions_path=payload.predictions_path,
        ground_truth_path=payload.ground_truth_path,
        output_dir=payload.output_dir,
        min_current_rows=payload.min_current_rows,
        min_labels=payload.min_labels,
    )
    return report


@app.get("/monitoring/reports/latest", tags=["monitoring"], summary="Dernier rapport monitoring")
def monitoring_latest_report(request: Request) -> dict:
    monitoring = getattr(request.app.state, "monitoring", None)
    if monitoring is None or monitoring._last_report is None:
        raise HTTPException(status_code=404, detail="Aucun rapport monitoring")
    return monitoring._last_report
