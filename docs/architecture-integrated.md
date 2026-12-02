# Architecture intégrée — End-to-End MLOps Customer Churn

Projet **Customer Churn Prediction** (classification binaire, `churn=1` si `Churn=Yes`, `churn=0` si `Churn=No`).
Objectif : probabilité `P(churn=1)` + prédiction binaire avec seuil explicite. `accuracy` seule n'est jamais suffisante.
Stack **gratuite/open-source**, **Python ≥ 3.11** (3.11 en CI, 3.11/3.12 Ubuntu WSL2), **8 Go RAM**, `n_jobs=1`, `random_state=42`, `PYTHONHASHSEED=42`. Pas de cloud payant, Kubernetes, Spark, GPU, service inutile. `customer_id` n'est **jamais** une feature ML.

## Vue d'ensemble

```
                         ┌──────────────────────────────────────────────────────────┐
                         │                       SOURCE                               │
                         │  data/raw/telco_customer_churn.csv (IBM Telco, immuable)  │
                         └───────────────────────────────┬──────────────────────────┘
                                                         │ scripts/download_dataset.py
                                                         ▼
                         ┌──────────────────────────────────────────────────────────┐
                         │                        DVC (local remote)                 │
                         │  dvc add data/raw/... ; dvc push ; dvc pull ; dvc checkout│
                         │  remote `localstorage` = .dvc-storage (git-ignoré)        │
                         └───────────────────────────────┬──────────────────────────┘
                                                         │ dvc repro  (dvc.yaml)
                                                         ▼
   preprocess ──────────────► train ──────────────► evaluate
   scripts/run_data_pipeline.py   scripts/train.py     scripts/evaluate.py
   src/data + src/features        src/models           src/models.evaluate
```

`dvc.yaml` : **preprocess → train → evaluate**. `dvc repro`. `dvc.lock`. `params.yaml`. `dvc params diff`. `dvc dag`. `dvc doctor`. `dvc status`. `dvc push/pull`. `dvc checkout`. Variables `PYTHONPATH=src`, `python`. Environnement `.venv` (Python 3.11/3.12 WSL2).

## Phase 1 — Données (sans fuite)

- `data/raw` **brut immuable**. Schéma/domaine/cible validés (`src/data/validation.py`, `schema.py`). `Churn=Yes→1`, `No→0`. `TotalCharges` vide → `NaN`. `customerID`, `Churn`, `churn` exclus des features.
- **Aucune suppression arbitraire de lignes**, pas de déduplication silencieuse, pas de retrait d'outliers, pas d'imputation de la cible.
- `data/interim` (nettoyé typé), diagnostics EDA/qualité, **split stratifié 70/15/15** train/validation/test. `random_state=42`. Test **jamais** utilisé pour sélection.
- `data/processed`, `data/preprocessing`. `preprocessor.fit` **X_train uniquement**. Numériques `SimpleImputer(median)` + `StandardScaler`. Catégorielles `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. `remainder="drop"`. `class_weight="balanced"` (train only). Pas de SMOTE/resampling. Pipeline `scikit-learn` `Pipeline(ColumnTransformer + classifier)`.

## Phase 2 — Entraînement + MLflow + validation

`scripts/train.py` → `src/models/train.py:train_all_models`. `GridSearchCV(scoring="f1", cv=StratifiedKFold(3, shuffle=True, random_state=42), refit=True, n_jobs=1, error_score="raise")`. Modèles : `DummyClassifier(most_frequent)`, `LogisticRegression(liblinear, balanced, max_iter=1000)`, `RandomForestClassifier(200, balanced, n_jobs=1)`, `HistGradientBoosting`. Sélection `f1` validation. **Seuil choisi sur validation uniquement**, F1 max, clippé `[1e-6, 1-1e-6]`, défaut `0.5`. `class_weight` train-only.

**Artefacts :** `models/best_model_pipeline.joblib`, `models/best_preprocessor.joblib`, `models/best_model.joblib`, `models/best_model_metadata.json`, `models/best/...`, `reports/metrics/training/model_comparison.{csv,json}`, `training_summary.json`. `feature_names`. `misclassified/FP/FN`. `confusion_matrix`. `TN/FP/FN/TP`.

**MLflow local** (`mlflow==3.18.0`) : `sqlite:///mlflow.db`, `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI`, expérience `customer-churn-prediction`, modèle enregistré `customer-churn`, alias **`champion`**. `mlflow.sklearn.log_model`, `mlflow.register_model`, `mlflow.sklearn.load_model`, `mlflow.pyfunc.load_model`. `MlflowClient.set_registered_model_alias`. `models:/customer-churn@champion`, `models:/customer-churn/N`. `mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000`. `mlruns/`, `mlflow.db`, `mlartifacts/`, `mlflow-data/` git-ignorés. `mlflow-skinny` API. **`MLFLOW_DISABLE_AGENT_HINT=1`.** `scripts/predict_from_mlflow.py`. `make mlflow-server`, `make predict-mlflow`.

### Garde-fou validation (jamais enregistrer/promouvoir un modèle qui échoue)

`src/models/validation.py`. On n'enregistre **pas chaque candidat**. `mlflow.sklearn.log_model(registered_model_name=None)`. Après sélection sur validation, `assert_validation_passed(...)` : `min_f1/recall/precision/accuracy/roc_auc/balanced_accuracy` (`model.validation_*`, défauts `0`, `roc_auc` `0.5` si demandé) + `validation_require_beats_baseline=true` (`validation_f1 > baseline_dummy_f1`). **Échec → `ModelValidationError`, pas de `mlflow.register_model`, pas de `champion`, pas de serving.** `champion` seulement après validation. `evaluate` indépendant test **ne sert pas à sélection**. `model-performance` CI. `no serving on failed validation`.

## Phase 3 — Serving FastAPI (modèle chargé UNE FOIS)

`serving.api:app`. `lifespan` `load_model(config)` **une fois**. Pas de réentraînement par requête. **`MODEL_SOURCE=mlflow|local`.**
- `mlflow` : `models:/customer-churn@champion`, ou `MLFLOW_MODEL_VERSION`/`MODEL_VERSION` (version explicite, **défaut alias `champion`**), `MODEL_URI`, `MLFLOW_REGISTERED_MODEL_NAME=customer-churn`, `MLFLOW_MODEL_ALIAS=champion`, `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI`.
- `local` : `MODEL_PATH=/app/models/best_model_pipeline.joblib`, `MODEL_THRESHOLD_PATH=/app/models/best_model_metadata.json`, `DEFAULT_THRESHOLD=0.5`.
Seuil `model.threshold` (metadata `best_model_metadata.json`) ; `threshold` optionnel `PredictionRequest` (`0..1`) ; `probability >= threshold → churn_prediction=1`. `P(churn=1)` + `prediction`. `customer_id` traçant exclu features. `prediction_id`.

**Endpoints :** `POST /predict`, `GET /health`, `GET /model-info`, `GET /`, `GET /docs`, `GET /redoc`, `GET /openapi.json`, `GET /monitoring/metrics`, `GET /metrics`, `POST /monitoring/ground-truth`, `POST /monitoring/run`, `GET /monitoring/reports/latest`. Schemas `CustomerChurnFeatures`, `PredictionRequest`, `PredictionResponse`, `GroundTruth`, `MonitoringRunRequest`. `extra="forbid"`, `Literal`, `Field`, `allow_inf_nan=False`, `str_strip_whitespace`. `TotalCharges` nullable → imputé. Unknown category → `handle_unknown=ignore`. `422`, `401`, `500`, `503`. `X-Request-ID`. `API_KEY` + `X-API-Key` optionnel (secret env). Logs JSON structurés. `CORS`. French/English `Pydantic`. `PredictionRequest` `customer_id`. **CORS not security.** Rate-limit si exposé. `mlflow-skinny`.

## Phase 4 — Monitoring Evidently (jamais bloque inference)

`src/monitoring`, `evidently==0.7.23`. `data/monitoring/reference.csv`, `predictions.jsonl`, `ground_truth.jsonl`, `current.csv`, `baseline_metrics.json`, `data/monitoring/scenarios`. `scripts/build_monitoring_reference.py`, `scripts/run_monitoring.py`, `scripts/generate_monitoring_scenarios.py`. `make monitoring-reference`, `monitoring-scenarios`, `monitoring-run`. `reports/monitoring/latest/{monitoring_report.json,alerts.json,evidently_report.html,evidently_report.json,current.csv}`.

**Data Drift** vs **Concept Drift distincts.** `assess_data_drift` : numériques KS, catégorielles `chi2_contingency`, PSI, missingness, `__MISSING__`, nouvelles catégories. `psi_warning=0.1`, `psi_alert=0.2`, `ks_alpha=0.01`, `categorical_alpha=0.01`, `min_drifted_feature_share=0.10`, `min_reference_rows=100`, `min_current_rows=50`, `min_labels=50`, `insufficient_data`, `warning`, `alert`, `info`. Evidently `DataDriftPreset`, `DataQualityPreset`, `ClassificationPreset`, `ColumnMapping`, `target_names=[0,1]`. `customer_id` hashé par défaut. **Pas sensitive data.**
**Concept Drift** **seulement** avec vraies labels réelles jointes `prediction_id`/`customer_id`, baseline, `min_labels_for_concept_drift=50`, `f1/recall/precision/accuracy drop=0.05`, `roc_auc drop=0.03`. **Jamais claim Concept Drift sans vraies labels**. **Jamais claim true labels si indisponibles.** `not_assessed`. **Data Drift seul → pas retraining automatique**. `retraining_recommendation` `none/watch/investigate/recommended`. Validation humaine. `docs/retraining.md`. `MONITORING_*`. **Monitoring ne casse pas inference.** `GET /metrics` JSON (pas Prometheus pour l'instant).

## Docker / Compose

`Dockerfile` `python:3.11-slim-bookworm`, multi-stage, non-root `appuser`, `PYTHONPATH=/app/src`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `PIP_NO_CACHE_DIR=1`, `EXPOSE 8000`, `HEALTHCHECK`, `uvicorn serving.api:app --host 0.0.0.0 --port 8000`. `.dockerignore`. `requirements-api.txt`. `COPY models`. `mlflow-skinny`. **`dvc pull` avant container/model load.** Pas `.dvc-storage` dans image. Pas `.env`. `mlflow.db`/`mlruns`/`mlartifacts` exclus. `read_only`, `tmpfs`, `no-new-privileges`, `cap_drop`, `models:ro`. Volumes monitoring. `docker-compose.yml` `mlflow` (`mlflow/mlflow:v3.18.0`, `http://mlflow:5000`, `sqlite`, `./mlflow-data`), `api`, `api-local` (`local-model`, `MODEL_SOURCE=local`). `docker compose up --build`. `docker compose --profile local-model up --build api-local`. **Daemon Docker requis.** `docker compose config` vérifié. `make docker-build/up/down/logs`.

## CI/CD GitHub Actions (gratuit)

`.github/workflows/ci.yml` `CI` `push main`/`pull_request`/`workflow_dispatch`. Python **3.11**. `quality` (**Ruff + package sanity**: `ruff check`, `ruff format --check`, `pip check`), `unit-tests`, `preprocessing-tests`, `model-performance`, `docker` (smoke `scripts/create_smoke_model.py`, `/health`, `/openapi.json`, `MODEL_SOURCE=local`). `PYTHONHASHSEED=42`. `PYTHONPATH=src`.
`.github/workflows/docker-publish.yml` `Docker Publish`. `workflow_run` **après CI `success`** + `workflow_dispatch`. `needs`. `publish-ghcr`. **`GITHUB_TOKEN`** `packages: write`. `GHCR`. `ghcr.io/<owner>/<repo>`. `environment: production`. **No paid registry. No model published on failed tests. No deployment unless publish-ghcr succeeds.** `deploy` `if success() && vars.DEPLOY_ENABLED=='true'`. `scripts/deploy_ghcr.sh`. `docs/ci-cd.md`. `docs/deployment.md`.
**`numpy==2.4.6` + `pandas==2.3.3` + `scikit-learn==1.9.1`, Python 3.11.** (`numpy==2.5.4` requires Python ≥3.12.)

## Versions / sécurité

`mlflow==3.18.0`, `dvc==3.67.1`, `evidently==0.7.23`, `fastapi==0.162.0`, `uvicorn==0.54.0`, `pydantic==2.14.4`, `numpy==2.4.6`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `PyYAML`, `pytest`, `ruff`, `mlflow-skinny==3.18.0`. `mlflow/mlflow:v3.18.0`. **No secrets in code/logs.** `.env` jamais commité. `.env.example`. `GITHUB_TOKEN`, `DEPLOY_*` secrets. `API_KEY`. `mlflow.db`, `mlruns`, `mlartifacts`, `mlflow-data`, `.dvc-storage`, `.dvc/cache`, `.dvc/tmp`, raw data, models, reports git/docker-ignored. `docs/security.md`.

## MLflow precedence (reconciled)

`MLFLOW_TRACKING_URI` env > `params.yaml mlflow.tracking_uri` > défaut `sqlite:///mlflow.db`. `MLFLOW_REGISTRY_URI` env > tracking. `MLFLOW_*`. `MODEL_SOURCE`, `MODEL_URI`, `MODEL_VERSION`/`MLFLOW_MODEL_VERSION`, `MODEL_PATH`, `MODEL_THRESHOLD_PATH`. **`dvc repro` `sqlite`. `make` `sqlite`. Serveur `http://127.0.0.1:5000`. Compose `http://mlflow:5000`.** `make train`. `make dvc-repro`. `dvc pull` + `dvc checkout`. `MODEL_SOURCE=mlflow` charge `customer-churn@champion` une fois. `MODEL_VERSION` pin. `MODEL_SOURCE=local`. `.dvc-storage` restauration `git checkout ... && dvc pull && dvc checkout && dvc repro`. `make dvc-version-restore`.

## Cycle complet

`download-data` → `dvc add data/raw/...` → `dvc push` → **`dvc repro`** (preprocess→train→evaluate; **MLflow log + validation gate + champion**) → `make monitoring-reference` → `make predict-mlflow` / API `POST /predict` → `make monitoring-scenarios` → `make monitoring-run` → `POST /monitoring/ground-truth` + `POST /monitoring/run` → **distinguer Data/Concept Drift** → validation humaine → `docs/retraining.md` (nouveau dataset sans leakage, `random_state=42`, `n_jobs=1`, held-out test, `champion` après validation, canary + rollback) → **`dvc repro`** → nouvelle version MLflow → `champion` → `dvc push`. **`docs/end-to-end-demo.md`. `docs/deployment.md`. `docs/operations.md`. `docs/runbook.md`.**

## Sources données

IBM Telco Customer Churn CSV : `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`. `data/raw/telco_customer_churn.csv`. ~7043 lignes, 21 colonnes brutes. Pas de Pandera. `scripts/download_dataset.py`.
