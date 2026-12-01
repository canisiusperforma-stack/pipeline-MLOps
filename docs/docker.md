# Docker + Docker Compose

## Build optimized image

`Dockerfile` multi-stage :

- `python:3.11-slim-bookworm`.
- builder installs requirements.
- runtime copies site-packages + app, no build tools.
- `PYTHONPATH=/app/src`.
- `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `PIP_NO_CACHE_DIR=1`.
- `apt-get` cleaned.
- non-root `appuser`.
- `EXPOSE 8000`.
- `HEALTHCHECK`.
- no tests, `.git`, `.dvc`, `.dvc-storage`, `mlflow`, `mlruns`, `__pycache__`, `.venv`, secrets in final image.
- minimal `requirements-api.txt`, no DVC in image.
- `models/` copied for local fallback, mounted read-only in Compose.

```bash
docker build -t end-to-end-mlops-pipeline-api:latest .
docker images end-to-end-mlops-pipeline-api
```

`make docker-build`.

## Run container

```bash
docker run --rm -p 8000:8000 \
  -v "$PWD/models:/app/models:ro" \
  -e MODEL_SOURCE=local \
  -e MODEL_PATH=/app/models/best_model_pipeline.joblib \
  -e MODEL_THRESHOLD_PATH=/app/models/best_model_metadata.json \
  end-to-end-mlops-pipeline-api:latest
```

MLflow service :

```bash
docker run --rm -p 8000:8000 \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/mlflow-data:/mlflow:ro" \
  -e MODEL_SOURCE=mlflow \
  -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  -e MLFLOW_REGISTRY_URI=http://host.docker.internal:5000 \
  end-to-end-mlops-pipeline-api:latest
```

## Docker Compose

```bash
cp .env.example .env
docker compose up --build -d
docker compose ps
docker compose logs -f
```

`docker-compose.yml` services :

- `mlflow` `mlflow/mlflow:v3.18.0`, `5000`, `mlflow server`, SQLite `/mlflow/mlflow.db`, artifacts `/mlflow/mlartifacts`, volume `./mlflow-data:/mlflow`.
- `api` built `Dockerfile`, `8000`, `MLFLOW_TRACKING_URI=http://mlflow:5000`, `MLFLOW_REGISTRY_URI=http://mlflow:5000`, `MODEL_SOURCE=mlflow`, `models:/app/models:ro`, `mlflow-data:/mlflow:ro`, `env_file .env`, `read_only`, `tmpfs`, `no-new-privileges`, `cap_drop`.
- `api-local` profile `local-model`, `MODEL_SOURCE=local`, no MLflow dependency.

API `http://127.0.0.1:8000`. Swagger `http://127.0.0.1:8000/docs`. MLflow `http://127.0.0.1:5000`.

`make docker-up`, `make docker-down`, `make docker-logs`.

## Local model profile

```bash
docker compose --profile local-model up --build api-local
```

## Env

```text
API_KEY=
MLFLOW_REGISTERED_MODEL_NAME=customer-churn
MLFLOW_MODEL_ALIAS=champion
MLFLOW_MODEL_VERSION=
MODEL_SOURCE=mlflow
MODEL_URI=
DEFAULT_THRESHOLD=0.5
CORS_ALLOW_ORIGINS=
```

No secrets committed. `.env` ignored Git and Docker. `.dockerignore` excludes `.git`, `.dvc`, `.dvc-storage`, `.env`, `mlflow.db`, `mlartifacts`, `mlflow-data`, caches, data generated.

## Tests in Docker build context

```bash
docker compose up --build
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d @examples/predict_request.json
```

Pytest outside container `PYTHONPATH=src python -m pytest ...`. No tests copied in runtime image.

## Stop

```bash
docker compose down
```

Remove volumes :

```bash
docker compose down -v
```

`dvc` not needed inside API container. Models arrive via DVC `dvc pull`, MLflow Registry, or mounted `models/`.
