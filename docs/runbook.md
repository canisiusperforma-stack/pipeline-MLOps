# Runbook

## Démarrage rapide (Ubuntu WSL2)

```bash
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv make git curl docker.io docker-compose-v2
cd /mnt/d/Projet\ Cani/End-to-End\ MLOps\ Pipeline
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-api.txt
python -m pip check
cp .env.example .env   # éditer API_KEY etc ; ne pas committer
export PYTHONHASHSEED=42
export MLFLOW_DISABLE_AGENT_HINT=1
```

Si Python 3.12 : `python3.12`. CI Python 3.11. Pas Python 3.14 CI. `numpy==2.4.6`. 

## Données

```bash
make download-data
dvc add data/raw/telco_customer_churn.csv
dvc push
```

## Qualité

```bash
make check   # lint + test + pip check
ruff check src tests scripts
ruff format --check src tests scripts
python -m pip check
PYTHONPATH=src python -m pytest tests/unit -v
dvc doctor && dvc status && dvc dag && dvc params diff
```

## Pipeline `dvc repro`

```bash
source .venv/bin/activate
export PYTHONPATH=src
export PYTHONHASHSEED=42
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db   # ou http://127.0.0.1:5000
export MLFLOW_REGISTRY_URI=$MLFLOW_TRACKING_URI
dvc pull
dvc repro
dvc push
```

`preprocess -> train -> evaluate`. `make dvc-repro`. `make train`. `make evaluate`. `make dvc-dag`. `make dvc-status`. `make dvc-params`. 

## MLflow

```bash
make mlflow-server &   # 127.0.0.1:5000 sqlite + mlartifacts
make train
make predict-mlflow
make mlflow-ui
```

`MODEL_SOURCE=mlflow`. `customer-churn@champion`. `MODEL_VERSION`. `MODEL_URI`. `MODEL_SOURCE=local`. `make api-run`. 

## API

```bash
make api-run &
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/model-info
curl -sS http://127.0.0.1:8000/openapi.json
curl -sS -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -H 'X-API-Key: '"$API_KEY" -d @examples/predict_request.json
curl -sS http://127.0.0.1:8000/metrics
```

`X-Request-ID`. `API_KEY`. `X-API-Key`. `422`, `401`, `500`, `503`. `TotalCharges` null. unknown category. `extra=forbid`. invalid JSON. no model. `MODEL_SOURCE`. 

## Docker

```bash
# Docker daemon Docker Desktop / systemctl start docker
docker compose config
make docker-build
make docker-up
make docker-down
make docker-logs
# local model:
docker compose --profile local-model up --build api-local
```

`MODEL_SOURCE=mlflow`, `MLFLOW_TRACKING_URI=http://mlflow:5000`, `mlflow`. `MODEL_SOURCE=local`. `dvc pull`. `make docker-up`. `docker compose ps`. `GET /health`. `GET /openapi.json`. `GET /metrics`. no `.env`. no `.dvc-storage`. `models:ro`. `read_only`. `tmpfs`. non-root. `no-new-privileges`. `cap_drop`. `tmpfs`. 

## Monitoring

```bash
make monitoring-reference
make monitoring-scenarios
make monitoring-run
# ou API POST /monitoring/run, POST /monitoring/ground-truth
```

`data/monitoring`. `reports/monitoring/latest`. `POST /monitoring/ground-truth`. `min_labels`. `MONITORING_*`. `MONITORING_HASH_CUSTOMER_ID=true`. no Concept Drift no labels. no auto. `docs/drift.md`, `docs/retraining.md`. 

## `numpy` conflict CI `Ruff + package sanity`

```text
Cannot install numpy==2.4.6 and numpy==2.5.4 ...
No matching distribution found for numpy==2.5.4
```

**Python 3.11 + `numpy==2.5.4`.** réconcilié `numpy==2.4.6`. `pandas==2.3.3`. `scikit-learn==1.9.1`. `mlflow`. `mlflow-skinny`. `pip check`. `.venv`. `docs/ci-cd.md`. 

## Docker daemon

```text
failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine
Cannot connect to the Docker daemon at unix:///var/run/docker.sock
```

`docker info`. `docker ps`. **Démarrer Docker Desktop / `sudo systemctl start docker`.** `docker compose config` ne requiert pas daemon mais `build`/`up` si. 

## `make` PowerShell

`make` pas installé Windows PowerShell. **Ubuntu WSL2.** PowerShell : `$env:PYTHONPATH='src'; ...`, `;`, `.venv\Scripts`. Original `PYTHONPATH=src python`. Pas `&&`. 

## `dvc repro` PowerShell

`PYTHONPATH=src python`. Windows `PYTHONPATH=src python`. `dvc.yaml` `python`. `PYTHONPATH=src`. `PATH .venv`. **Ubuntu WSL2.** `git rm --cached` `.gitkeep` DVC output. 

## `gh` / `GITHUB_TOKEN`

`gh` CLI local pas requis. CI `GITHUB_TOKEN`. `packages`. `git push origin main`. `https://github.com/canisiusperforma-stack/pipeline-MLOps.git`. 

## `Node 20`

`Node.js 20 deprecated forced Node 24`. non bloquant. `@v5`+. 

## `mlflow` `safe pickle`

`mlflow.sklearn`. `cloudpickle`. `mlflow-skinny`. safe artifacts. `mlflow.db` no secret. 

## `TotalCharges`, unknown, missing

`TotalCharges` blank→NaN. `null`. `SimpleImputer`. unknown category `handle_unknown=ignore`. `422`. `customer_id` not feature. 

## Pas de secrets

`.env`. `.env.example`. `API_KEY`. `GITHUB_TOKEN`. `DEPLOY_*`. `mlflow`. `no secrets logs`. 

## Contacts

owner. `docs`. `README`. `docs/operations.md`, `docs/security.md`, `docs/retraining.md`, `docs/deployment.md`.
