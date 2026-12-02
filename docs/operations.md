# Opérations

## Runtime

Ubuntu WSL2 / Linux, Python 3.11/3.12 `.venv`, 8 Go. `n_jobs=1`. `PYTHONHASHSEED=42`. `.env`. `API_KEY`. `MLFLOW_*`. `MODEL_*`. `MONITORING_*`. `MLFLOW_DISABLE_AGENT_HINT=1`. `CORS`. `LOG_LEVEL=INFO`. `LOG_LEVEL=DEBUG`. structured logs. `X-Request-ID`. no secrets. `GET /health`. `GET /model-info`. `GET /metrics`. `GET /monitoring/metrics`. `GET /monitoring/reports/latest`. `GET /openapi.json`. `GET /docs`. `GET /redoc`. `GET /`. `POST /predict`. `POST /monitoring/ground-truth`. `POST /monitoring/run`. `GET /monitoring/reports/latest`. 

## Serveur MLflow

`mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000`. `make mlflow-server`. `make mlflow-ui`. `http://127.0.0.1:5000`. `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI`. sqlite not multi-writer. no `mlflow.db` commit. `mlflow-data`. `docker compose`. `mlflow/mlflow:v3.18.0`. `http://mlflow:5000`. `MODEL_SOURCE=mlflow`. `customer-churn@champion`. `MODEL_VERSION`. `MODEL_URI`. `MODEL_SOURCE=local`. `MODEL_PATH`. `MODEL_THRESHOLD_PATH`. `DEFAULT_THRESHOLD`. 

## Serveur API

`make api-run`. `PYTHONPATH=src python -m uvicorn serving.api:app --host 0.0.0.0 --port 8000`. `MODEL_SOURCE`. `PORT`. `HOST`. `GET /health`. `GET /openapi.json`. `POST /predict`. `make api-test`. `http://127.0.0.1:8000/docs`. 

## `dvc pull`

```bash
git pull
dvc pull
dvc checkout
dvc repro   # si changement
```

`dvc status`. `dvc doctor`. `dvc params diff`. `dvc dag`. `.dvc-storage`. `make dvc-pull`. `make dvc-status`. `make dvc-version-restore`. **`dvc pull` avant model load.** `MODEL_SOURCE=local`. `dvc repro`. `dvc push`. 

## Pipeline réentraînement

`docs/retraining.md`. `docs/end-to-end-demo.md`. 

```bash
make download-data
dvc add data/raw/telco_customer_churn.csv
dvc push
dvc repro
make monitoring-reference
make monitoring-scenarios
make monitoring-run
```

**Validation gate.** `champion`. `dvc`. `mlflow`. canary. `make predict-mlflow`. smoke `POST /predict`. `GET /health`. monitoring. `POST /monitoring/ground-truth`. `POST /monitoring/run`. 

## Rollback

- MLflow : `MODEL_VERSION=<N-1>` / `MLFLOW_MODEL_VERSION`, `MODEL_URI=models:/customer-churn/<N-1>`, `MlflowClient.set_registered_model_alias('customer-churn','champion',<N-1>)`, `mlflow.model_version`. previous. 
- `MODEL_SOURCE=local` + previous `models/best_model_pipeline.joblib`. 
- DVC : `git checkout <commit> -- ...dvc params.yaml dvc.yaml dvc.lock; dvc pull; dvc checkout; dvc repro`. `make dvc-version-restore`. 
- Docker : `docker pull ghcr.io/...:sha-<prev>` + `docker compose up -d --no-build`. 
- restart API after model change (loaded once). no auto. 

## Data/Concept Drift

`docs/drift.md`, `docs/monitoring.md`. Data Drift not Concept Drift. `POST /monitoring/run`. `make monitoring-run`. `POST /monitoring/ground-truth`. `min_labels`. `not_assessed`. no auto retrain. human. 

## Backup

`mlflow.db`, `mlartifacts`, `mlflow-data`, `.dvc-storage`, `models`, `data`, `reports`. no secrets. 

## Logs

`request_id`, `duration_ms`, `model`, `version`, `monitoring`. no `API_KEY`, no `GITHUB_TOKEN`, no `DEPLOY_SSH_KEY`, no `.env`. 

## Limites

single-process. sqlite. no TLS. no rate limit built-in. no `mlflow` auth. no Prometheus `GET /metrics` format. no auto-rollback. no auto-retrain. no Concept Drift no labels. 8 Go. Docker daemon. no public cloud. `docs/security.md`, `docs/deployment.md`, `docs/runbook.md`.
