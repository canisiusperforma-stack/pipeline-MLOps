# syntax=docker/dockerfile:1

FROM python:3.11-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=8000 \
    MODEL_SOURCE=mlflow \
    MLFLOW_TRACKING_URI=sqlite:///mlflow.db \
    MLFLOW_REGISTRY_URI=sqlite:///mlflow.db \
    MLFLOW_REGISTERED_MODEL_NAME=customer-churn \
    MLFLOW_MODEL_ALIAS=champion \
    MODEL_PATH=/app/models/best_model_pipeline.joblib \
    MODEL_THRESHOLD_PATH=/app/models/best_model_metadata.json

WORKDIR /app

# Runtime system deps minimal. No build tools in final image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

FROM base AS builder
COPY requirements-api.txt ./requirements-api.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-api.txt

FROM base AS runtime
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Source. Modèle local fallback NON requis au build : `models` est un output DVC (non tracké Git).
# `MODEL_SOURCE=mlflow` charge `customer-churn@champion` au runtime.
# `MODEL_SOURCE=local` + `models` monté read-only ou `dvc pull` + volume runtime.
# Ne pas `COPY models ./models` : `models/` peut être absent du build context (Docker Publish).
COPY src ./src
COPY pyproject.toml ./pyproject.toml

# Non-root user. `mkdir` garantit /app/models même sans `models/` dans le contexte.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/models \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
