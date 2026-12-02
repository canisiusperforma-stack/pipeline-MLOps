# Sécurité

## Secrets

- **Jamais** de secret dans le code, `dvc.yaml`, `params.yaml`, `requirements*`, Dockerfile, logs, commits, images, `mlflow.db`, `.dvc-storage`, artefacts.
- **`.env` jamais commité.** `.gitignore` `.env`, `.env.local`, `.env.*.local`, `!.env.example`. `.dockerignore`. **`.env.example` commité sans secret.**
- Secrets via **environnement** / `.env` local (jamais partagé) / **GitHub Secrets** / secret manager. `API_KEY`, `GITHUB_TOKEN`, `DEPLOY_*`, `MLFLOW_*`, `MONITORING_*`. `ServingConfig` `SecretStr`. `api_key_value`. `mktemp`+`chmod 600`+`trap`. `docker login --password-stdin`. `no-new-privileges`. `cap_drop`. `read_only`. `models:ro`.
- **`API_KEY` optionnel** `X-API-Key`. `/health`, `/docs`, `/redoc`, `/openapi.json` publics. `401`. **API_KEY != CORS.** `CORS_ALLOW_ORIGINS`. `allow_credentials=false`. Rate-limit + TLS si exposé. `CORS` pas auth.
- **Aucun secret dans `mlflow` params/metrics.** `MLFLOW_DISABLE_AGENT_HINT=1`. Pas `mlflow.db` dans image. `safe_param_value`.

## Données

- `customerID`, `Churn`, `churn`, `customer_id` **exclus features**. `features_to_frame`. `split_xy`. `remainder=drop`. `extra=forbid`.
- **`customer_id` hashé par défaut monitoring** `MONITORING_HASH_CUSTOMER_ID=true`. `safe_customer_id`. `prediction_id`. Pas sensitive data exposure. `customer_id` traçant API. Monitoring ne bloque pas inference. `__MISSING__`.
- Raw data immuable. `data/raw`. `data/interim`. `data/processed`. `data/preprocessing`. `data/monitoring` git/docker-ignorés. `mlflow` artefacts. `.dvc-storage` `.dvc/cache` `.dvc/tmp`. `models` git-ignoré + DVC. `reports` git-ignoré. `.pytest_cache` `.ruff_cache`. `.venv`.
- No `Pandera`. custom schema/domain/target validation.

## Conteneur

`python:3.11-slim-bookworm`. non-root `appuser`. `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `PIP_NO_CACHE_DIR=1`. `read_only`, `tmpfs`, `no-new-privileges`, `cap_drop`, `models:ro`. `mlflow-data` `monitoring` volumes. `.dockerignore`. **Pas `.env`, `.dvc-storage`, `mlflow.db`, `mlruns`, raw data, `.git`.** `HEALTHCHECK`. `mlflow-skinny`. `mlflow.mlflow:v3.18.0`. `MODEL_SOURCE=mlflow` `mlflow:5000`. `MODEL_SOURCE=local`. `DVC pull` avant image. `mlflow` local `sqlite` → pas commit.

## Input

Pydantic `extra=forbid`, `Literal`, `Field`, `allow_inf_nan=False`, `str_strip_whitespace`. `TotalCharges` nullable. `422`. `handle_unknown=ignore`. `tenure>=0`, `MonthlyCharges>=0`, `SeniorCitizen 0/1`, `threshold 0..1`. `X-Request-ID`. `500` generic. `503`. `401`. Logs no secrets. `model_uri`. **no silent label injection.** Concept Drift only real labels.

## Modèle

`mlflow.sklearn` `cloudpickle`. **scikit-learn pickle/joblib n'est pas safe deserialization.** Charger artefacts de confiance. `models:/customer-churn@champion`. `MODEL_VERSION`. `champion` après validation. `MODEL_PATH`. **No serving on failed validation.** `ModelValidationError`. `MODEL_SOURCE=mlflow` + `mlflow` server sécurisé. `MLFLOW_REGISTRY_URI`. Pas `mlflow.db` commité. `MLFLOW_TRACKING_URI`. `API_KEY`. 

## Monitoring

`MONITORING_ENABLED`, `MONITORING_LOG_PREDICTIONS`, `MONITORING_HASH_CUSTOMER_ID`, `MONITORING_DIR`. **Data Drift ≠ Concept Drift.** pas Concept Drift sans vraies labels. pas retraining auto data drift. `reports`. `read_only`. `mkdir` non bloquant. `POST /monitoring/*` + `API_KEY`. 

## CI/CD

`GITHUB_TOKEN`, `packages: write`, `production`, `DEPLOY_*`, `no-new-privileges`, checkout commit validé. `no secret logs`. `pip check`, `ruff`, `pytest`, smoke, `publish-ghcr`, `needs`. 

## MLflow hard line / oversight

Pas de tampering `mlflow.db`, `mlruns`, `mlartifacts`, `.dvc-storage`, logs, `dvc.lock`, `dvc.yaml`, `params.yaml`, `.github`. `git`. `mlflow` `champion`. `mlflow` server local. Human validation. `docs/retraining.md`. canary + rollback. 

## `git` / DVC hygiene

`.gitignore`, `.dockerignore`, `.dvcignore`, `.dvc/config` `localstorage` `.dvc-storage`, `.dvc-storage` ignored, `mlflow-data` ignored. **`git rm --cached`** `.gitkeep` DVC output. `data/raw` not Git. `data/raw/*.dvc` + `*.dvc` versionned. `dvc.lock`. `dvc pull`. 

## `scikit-learn` `handle_unknown=ignore`, `TotalCharges`, `random_state=42`, `n_jobs=1`, `PYTHONHASHSEED=42`, `numpy==2.4.6`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `mlflow-skinny==3.18.0`, `evidently==0.7.23`. 

**Limites :** local single-process, no TLS auth out of box, no rate-limit built-in, `read_only` + volumes, no external secret manager, no `mlflow` auth production, `sqlite` local not multi-writer, `evidently` heavy 8Go, no Concept Drift w/o labels, `not guarantee cross-platform bitwise`, Docker daemon needed. `docs/deployment.md`.
