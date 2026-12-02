# Procédure de déploiement

Gratuit, **sans cloud payant**. **Docker daemon requis** pour construire/serveur. **Pas de Kubernetes/Spark/GPU.** `MODEL_SOURCE=mlflow|local`. `customer-churn@champion`. `MODEL_VERSION`. `MODEL_PATH`. `MODEL_THRESHOLD_PATH`. `dvc pull`. `mlflow`. 

## 1. Prérequis

- Ubuntu WSL2 / Linux, Python 3.11/3.12 `.venv`, 8 Go. 
- **Docker Engine / Docker Desktop** + `docker compose`. (Local PowerShell `docker compose config` passe, mais `docker ps` `npipe` si daemon off.) 
- `git`, `make`. `dvc`, `mlflow`, `ruff`, `pytest`. `PYTHONPATH=src`. `PYTHONHASHSEED=42`. 
- `.env` local non commité. `.env.example`. `API_KEY`. `MLFLOW_*`. `MODEL_*`. `MONITORING_*`. `CORS`. 
- Artefacts : `dvc pull` + `dvc checkout`, ou `MODEL_SOURCE=local` + `models/best_model_pipeline.joblib`. **`dvc pull` avant model load.** Pas `.dvc-storage` dans image. Pas `mlflow.db`. 
- **Docker daemon + réseau** pour `docker compose up`. 

## 2. Build image

```bash
docker build -t end-to-end-mlops-pipeline-api:latest .
# make docker-build
```

`python:3.11-slim-bookworm`, multi-stage, non-root, `requirements-api.txt`, `mlflow-skinny`, `mlflow-skinny==3.18.0`, `numpy==2.4.6`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `HEALTHCHECK`, `.dockerignore`, `read_only`. 

**Pas `.env`, pas `.dvc-storage`, pas `mlflow.db`, pas raw data, pas `mlruns`.** `COPY models`. `models` + `src`. `mlflow-data`. 

## 3. Compose (recommandé)

```bash
cp .env.example .env
docker compose config
docker compose up --build -d
# make docker-up
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/openapi.json
curl -fsS -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d @examples/predict_request.json
curl -fsS http://127.0.0.1:8000/metrics
# MLflow UI http://127.0.0.1:5000
docker compose down   # make docker-down
```

Services `mlflow`, `api`, `api-local`. `mlflow/mlflow:v3.18.0`. `sqlite:////mlflow/mlflow.db`. `./mlflow-data`. `api` `MODEL_SOURCE=mlflow`, `MLFLOW_TRACKING_URI=http://mlflow:5000`, `customer-churn`, `champion`, `MODEL_VERSION`. `depends_on`. `api-local` `docker compose --profile local-model up --build api-local`. `MODEL_SOURCE=local`. `models:ro`. `read_only`. `tmpfs`. `no-new-privileges`. `cap_drop`. monitoring volumes. `env_file` optional. 

**`api` `MODEL_SOURCE=mlflow` requires `mlflow` server + `champion`.** `dvc pull`. `dvc repro`. `make predict-mlflow`. `GET /health`. 

## 4. `MODEL_SOURCE=local` (lightweight public)

```bash
make dvc-pull
make train   # ou dvc repro
docker compose --profile local-model up --build api-local
```

`MODEL_PATH=/app/models/best_model_pipeline.joblib`, `MODEL_THRESHOLD_PATH`, `DEFAULT_THRESHOLD=0.5`, `MODEL_SOURCE=local`. `models` mount. `MONITORING_ENABLED`. `API_KEY`. 

## 5. GHCR (CI/CD)

`.github/workflows/ci.yml`. `.github/workflows/docker-publish.yml`. Python 3.11. `Ruff + package sanity`, `unit-tests`, `preprocessing-tests`, `model-performance`, `docker`. `workflow_run` CI `success`. `publish-ghcr`. `GITHUB_TOKEN` `packages: write`. `ghcr.io/<owner>/<repo>`. `latest` + `sha-<sha>`. `environment: production`. `no deployment unless publish-ghcr succeeds`. `no model published on failed tests`. `docs/ci-cd.md`. 

```bash
docker login ghcr.io -u USER --password-stdin   # PAT read:packages
docker pull ghcr.io/<owner>/<repo>:latest
docker run --rm -p 8000:8000 -e MODEL_SOURCE=local -e MODEL_PATH=/app/models/best_model_pipeline.joblib ghcr.io/<owner>/<repo>:latest
```

**`GITHUB_TOKEN` not stored.** no `.env`. 

## 6. `deploy` (SSH, concret, non-placeholder)

`deploy` `needs publish-ghcr`. `if success() && vars.DEPLOY_ENABLED=='true'`. `environment: production`. `scripts/deploy_ghcr.sh`. 

GitHub Environment `production` :
- secrets `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY`
- vars `DEPLOY_ENABLED=true`, `DEPLOY_PATH`, `DEPLOY_MODEL_SOURCE`
- `GITHUB_TOKEN` auto `packages: read`.

Cible SSH (Ubuntu) : `docker`, `docker compose`, `mkdir DEPLOY_PATH`, **`docker-compose.yml`** + `.env` provider. `docker login ghcr.io --password-stdin`. `docker pull IMAGE_REF`. `docker compose up -d --no-build`. `docker compose ps`. `mktemp`, `chmod 600`, `trap`, `BatchMode`, `StrictHostKeyChecking=accept-new`, **aucun secret loggé.** `IMAGE_REF`. `DEPLOY_MODEL_SOURCE`. 

**Pas `echo placeholder`.** `deploy` ne s'exécute pas si `DEPLOY_ENABLED` false. 

## 7. Publication légère gratuite (`render.yaml`)

`render.yaml` Render `runtime: docker`, `plan: free`, `dockerfilePath`, `dockerContext`, `healthCheckPath=/health`, `autoDeploy=false`, `MODEL_SOURCE=local`, `MODEL_PATH`, `MODEL_THRESHOLD_PATH`, `DEFAULT_THRESHOLD`, `MONITORING_*`, `API_KEY sync=false`, `preDeployCommand: PYTHONPATH=src dvc pull`. 

**Nécessite compte Render (gratuit), repo public/GitHub, artefacts DVC/`dvc pull`, image/disque suffisant. `MODEL_SOURCE=mlflow` requires MLflow géré. `MODEL_SOURCE=local` + `dvc pull`. `API_KEY`. no paid.** **Non vérifié ici.** Pas public URL inventée. `docs/operations.md`. 

## 8. Smoke post-déploiement

```bash
curl -fsS $URL/health
curl -fsS $URL/model-info
curl -fsS $URL/openapi.json
curl -fsS $URL/metrics
curl -fsS -X POST $URL/predict -H 'Content-Type: application/json' -d @examples/predict_request.json
```

`GET /docs`, `/redoc`. `X-Request-ID`. `API_KEY`. `X-API-Key`. `GET /monitoring/reports/latest`. `POST /monitoring/run`. `POST /monitoring/ground-truth`. 

**GET /health `degraded`.** **GET /predict 503.** no model. `MODEL_SOURCE`. `mlflow`. `MODEL_VERSION`. `MODEL_PATH`. 

## 9. Rollback

**Model:** `MODEL_VERSION=N-1`, `MODEL_URI`, `champion` réassigné `set_registered_model_alias`, `MODEL_SOURCE=local`, restart (loaded once). **Docker:** image `sha-`. **DVC:** `git checkout + dvc pull + dvc checkout + dvc repro`. `make dvc-version-restore`. **No auto.** `docs/runbook.md`. `docs/retraining.md`. 

## 10. Limites

Local single-process. `sqlite`. no TLS. no auth built-in beyond `API_KEY`. no rate limit. no `mlflow` auth. no Prometheus `GET /metrics` format. `read_only` + volumes. no Concept Drift no labels. `not guarantee cross-platform bitwise`. **Docker daemon.** **Pas de public URL vérifiée sans provider.** **Pas de cloud payant.** `docs/security.md`. `docs/operations.md`. `docs/ci-cd.md`. 

## 11. `git` hygiene

`.gitignore`, `.dockerignore`, `.dvcignore`, `.dvc`. `mlflow.db`, `mlruns`, `mlartifacts`, `mlflow-data`, `.dvc-storage`, `.dvc/cache`, `.dvc/tmp`, `.env`, `.venv`, `models/*`, `data`, `reports`. `.env.example`. `git rm --cached`. `dvc.lock`, `*.dvc`. `mlflow.db`. no `mlflow`. `git push origin main`. `https://github.com/canisiusperforma-stack/pipeline-MLOps.git`. 
