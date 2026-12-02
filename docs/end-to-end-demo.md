# Scénario de démonstration de bout en bout

`download → DVC → dvc repro → MLflow → validate → GHCR → Compose → predict → monitoring → label → retrain.`

Ubuntu WSL2. Python 3.11 `.venv`. `PYTHONHASHSEED=42`. `PYTHONPATH=src`. `random_state=42`. `n_jobs=1`. `MLFLOW_DISABLE_AGENT_HINT=1`. `make`. `.env`. 

## 0. Setup

```bash
cd /mnt/d/Projet\ Cani/End-to-End\ MLOps\ Pipeline
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-api.txt
python -m pip check
ruff check src tests scripts && ruff format --check src tests scripts
PYTHONPATH=src python -m pytest tests/unit -v
cp .env.example .env
export PYTHONPATH=src PYTHONHASHSEED=42 MLFLOW_DISABLE_AGENT_HINT=1
```

## 1. `download-data`

```bash
make download-data
# PYTHONPATH=src python scripts/download_dataset.py --destination data/raw/telco_customer_churn.csv
```

IBM Telco. 7043×21. raw immuable. 

## 2. `DVC`

```bash
dvc init
dvc config core.autostage true
dvc remote add -d localstorage .dvc-storage
dvc add data/raw/telco_customer_churn.csv
dvc push
dvc doctor && dvc dag && dvc status
```

`data/raw/...dvc`. `.dvc-storage`. git. `data/raw` not Git. `dvc.lock`. `params.yaml`. `dvc.yaml`. `dvc params diff`. 

## 3. `dvc repro`

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
export MLFLOW_REGISTRY_URI=$MLFLOW_TRACKING_URI
dvc pull
dvc repro   # preprocess -> train -> evaluate
dvc push
```

**preprocess** `scripts/run_data_pipeline.py`. **train** `scripts/train.py`. **evaluate** `scripts/evaluate.py`. `PYTHONPATH=src`. `python`. `dvc`. 

**No leakage. 70/15/15 stratified. `preprocessor.fit` train. `handle_unknown=ignore`. `TotalCharges` NaN. no arbitrary row removal. no target imputation. `customer_id` not feature. `f1`. validation. threshold validation. test independent. `model.*`.** 

## 4. `MLflow`

```bash
# optionnel serveur
make mlflow-server &
# http://127.0.0.1:5000
```

Expérience `customer-churn-prediction`. Modèle `customer-churn`. `mlflow.sklearn.log_model`. `mlflow.register_model`. **`champion`.** `models:/customer-churn@champion`. `models:/customer-churn/N`. `mlflow.sklearn.load_model`. `mlflow.pyfunc.load_model`. `scripts/predict_from_mlflow.py`. `make predict-mlflow`. 

**Mesuré localement `dvc repro` : `random_forest`, `customer-churn`, `champion`, `threshold=0.5172443443293515`, test `f1=0.6042003231017771`, `roc_auc=0.83457001871079`, `accuracy=0.7682119205298014`, `precision=0.5532544378698225`, `recall=0.6654804270462633`, `average_precision=0.6574448191848676`, `balanced_accuracy=0.735446399090142`, `n=1057`, `TP=187 FP=151 FN=94 TN=625`. Pas de metrics inventées.** 

## 5. `validate`

`src/models/validation.py`. **Pas register/promote si validation échoue.** `ModelValidationError`. `champion`. `model-performance`. `evaluate`. `mlflow`. **No serving on failed validation.** 

```bash
make evaluate
# reports/metrics/evaluation/evaluation_metrics.json
```

`mlflow` `mlflow_registry_info`. `docs/model_card.md`. 

## 6. `GHCR`

CI `CI` success → `Docker Publish` → `publish-ghcr` → `GITHUB_TOKEN`. `ghcr.io/<owner>/<repo>`. `latest`, `sha-`. `dvc pull`. `docker compose`. `docs/ci-cd.md`. 

**Docker daemon requis.** `docker compose config` ne requiert pas daemon. **Pas public URL vérifiée.** 

## 7. `Compose`

```bash
dvc pull && dvc checkout
docker compose up --build -d
docker compose ps
```

`mlflow` + `api`. `MODEL_SOURCE=mlflow`. `http://mlflow:5000`. `customer-churn@champion`. `MODEL_VERSION`. `MODEL_SOURCE=local`. `api-local`. `read_only`. `models:ro`. no `.dvc-storage`. 

## 8. `predict`

```bash
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: '"$API_KEY" \
  -d @examples/predict_request.json
```

Réponse `P(churn=1)`. `churn_prediction`. `threshold`. `model_name`, `model_version`, `model_uri`, `customer_id`, `prediction_id`. `X-Request-ID`. `GET /health`, `/model-info`, `/docs`, `/openapi.json`. `GET /metrics`. 

**Errors `422`, `401`, `500`, `503`.** `extra=forbid`. `allow_inf_nan=false`. `TotalCharges` null. unknown category. `customer_id` not feature. `API_KEY`. 

## 9. `monitoring`

```bash
make monitoring-reference
make monitoring-scenarios
make monitoring-run
# GET /monitoring/metrics GET /metrics GET /monitoring/reports/latest
# POST /monitoring/ground-truth POST /monitoring/run
```

Evidently. `reports/monitoring/latest`. `monitoring_report.json`, `alerts.json`, `evidently_report.html`, `evidently_report.json`, `current.csv`. `MONITORING_*`. `MONITORING_HASH_CUSTOMER_ID=true`. **No sensitive. No break inference.** 

**Data Drift** KS/chi2/PSI/missing/new. **Concept Drift** real labels + baseline + min labels. `not_assessed`. `min_labels`. 

## 10. `label`

```bash
curl -sS -X POST http://127.0.0.1:8000/monitoring/ground-truth \
  -H 'Content-Type: application/json' \
  -d '{"prediction_id":"<id>","customer_id":"<id>","true_label":1,"source":"label_store"}'
```

`true_label` `0/1`. **Jamais claim true labels si indisponibles.** `prediction_id`. `customer_id`. `timestamp`. `source`. `GET /monitoring/reports/latest`. 

```bash
curl -sS -X POST http://127.0.0.1:8000/monitoring/run -H 'Content-Type: application/json' -d '{}'
# ou make monitoring-run
```

`min_labels`. 

## 11. `retrain`

`docs/retraining.md`. 

**Data Drift seul → pas retraining automatique.** Concept Drift + vraies labels + dégradation + validation humaine. `retraining_recommendation` `none/watch/investigate/recommended`. 

```bash
# confirmer données, schéma, métier, labels, qualité, pas leakage
dvc pull
dvc add data/raw/telco_customer_churn.csv   # ou nouvelle version data/raw + *.dvc
dvc push
dvc repro
dvc push
```

`random_state=42`, `n_jobs=1`, `PYTHONHASHSEED=42`, `f1`, `StratifiedKFold`, train-only, held-out test, no leakage. `models`. `mlflow`. `champion` **après validation**. `MODEL_VERSION`. `MODEL_SOURCE=mlflow`. restart loaded once. `make predict-mlflow`. smoke. `POST /monitoring/run`. `monitoring-reference`. 

**canary + smoke + rollback + post-deployment monitoring.** `MODEL_VERSION=N-1`, `MODEL_URI`, `champion`, `MODEL_SOURCE=local`, `dvc checkout`, `dvc repro`, `dvc pull`, `MODEL_PATH`, Docker `sha-`. `docs/retraining.md`, `docs/runbook.md`, `docs/operations.md`, `docs/deployment.md`, `docs/security.md`, `docs/reproducibility.md`, `docs/model_card.md`. 

## Demo courte (5 min)

```bash
dvc repro
make predict-mlflow
docker compose up --build -d
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d @examples/predict_request.json
make monitoring-reference && make monitoring-scenarios && make monitoring-run
```

**GitHub Actions. GHCR. `docs/architecture-integrated.md`.** 
