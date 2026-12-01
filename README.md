# End-to-End MLOps Pipeline — Customer Churn Prediction

Projet portfolio MLOps pour prédire le désabonnement client (`Customer Churn Prediction`) avec un pipeline reproductible, testé et documenté.

## Objectif

Construire une plateforme d'industrialisation d'un modèle de Machine Learning tabulaire :

- ingestion de données ;
- validation qualité ;
- feature engineering ;
- entraînement reproductible ;
- évaluation ;
- tracking ;
- modèle versionné ;
- API d'inférence ;
- tests ;
- CI/CD ;
- monitoring.

Version actuelle : **Phase 8 — FastAPI + Docker + MLflow serving**.

## Dataset

IBM Telco Customer Churn, format CSV, 7 043 clients, 21 colonnes, cible `Churn`, identifiant `customerID`, `TotalCharges` parfois vide en brut.

## Contraintes projet

- Ubuntu sous WSL2.
- 8 Go de RAM.
- Python 3.11 recommandé.
- Outils gratuits et open source.
- Pas de technologie inutile.
- Pas de Spark, Kubernetes, GPU ni cloud payant au départ.
- `n_jobs=1` par défaut pour limiter la mémoire.
- `random_state=42`.
- Git et GitHub dès le début.

## Structure

```text
.
├── .github/workflows/      # CI/CD
├── configs/                # configuration versionnée
├── data/raw/               # données brutes, jamais modifiées
├── data/interim/           # données nettoyées non transformées ML
├── data/processed/         # splits + datasets transformés
├── data/external/          # données externes
├── docs/                   # architecture, data dictionary, data pipeline
├── models/                 # artefacts modèle locaux
├── notebooks/              # exploration
├── reports/metrics/        # métriques qualité, EDA, split
├── scripts/                # CLI utilitaires
├── src/data/               # ingestion, validation, qualité, split
├── src/features/           # preprocessing scikit-learn, déséquilibre
├── tests/unit/             # tests unitaires
├── .env.example
├── .gitignore
├── Makefile
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Environnement isolé

Ubuntu WSL2 :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Télécharger le dataset brut

```bash
PYTHONPATH=src python scripts/download_dataset.py --destination data/raw/telco_customer_churn.csv
```

Ou manuellement :

```bash
curl -L --fail --retry 3 -o data/raw/telco_customer_churn.csv "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
```

`data/raw` ne doit pas être modifié.

## Construire les datasets préparés

```bash
PYTHONPATH=src python scripts/run_data_pipeline.py --raw-path data/raw/telco_customer_churn.csv --random-state 42
```

ou :

```bash
make data
```

## Entraîner et comparer les modèles

```bash
PYTHONPATH=src python scripts/train.py --train-path data/processed/train.csv --validation-path data/processed/validation.csv --models-dir models --reports-dir reports/metrics/training --config configs/training.json
```

ou :

```bash
make train
```

## MLflow local

Installer `mlflow` via `requirements.txt`.

Mode local sans serveur :

```bash
PYTHONPATH=src python scripts/train.py --mlflow-tracking-uri sqlite:///mlflow.db --mlflow-registry-uri sqlite:///mlflow.db
```

Serveur tracking + registry local :

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

Dans un autre terminal :

```bash
make train
```

Interface :

```text
http://127.0.0.1:5000
```

Charger meilleur modèle :

```bash
PYTHONPATH=src python scripts/predict_from_mlflow.py --model-name customer-churn --alias champion --tracking-uri http://127.0.0.1:5000 --input-csv data/processed/test.csv --output-csv reports/metrics/mlflow_predictions.csv
```

## Évaluation indépendante

```bash
PYTHONPATH=src python scripts/evaluate.py --model-path models/best_model_pipeline.joblib --data-path data/processed/test.csv --output-dir reports/metrics/evaluation
```

ou :

```bash
make evaluate
```

## DVC data versioning + reproducibility

Installer `dvc` via `requirements.txt`. DVC utilise Git + stockage local `.dvc-storage`, sans cloud payant.

Initialisation :

```bash
dvc init
dvc remote add -d localstorage .dvc-storage
dvc config core.autostage true
```

Versionner dataset brut :

```bash
dvc add data/raw/telco_customer_churn.csv
git add data/raw/telco_customer_churn.csv.dvc .gitignore
dvc push
```

Pipeline :

```bash
dvc repro
make dvc-repro
dvc dag
```

`dvc.yaml` stages : `preprocess` → `train` → `evaluate`. Paramètres dans `params.yaml`. `preprocess` outputs `data/interim`, `data/processed`, `data/preprocessing`, `reports/metrics/preprocessing`. `train` outputs `models`, `reports/metrics/training`. `evaluate` outputs `reports/metrics/evaluation`. MLflow `mlflow.db`, `mlartifacts`, `mlruns` séparés et ignorés Git. `dvc.lock`, `dvc.yaml`, `params.yaml`, `.dvc/config`, `*.dvc` versionnés Git. `.dvc-storage`, `.dvc/cache`, `.dvc/tmp`, `mlflow.db`, `mlartifacts`, `mlruns` ignorés.

Restaurer ancienne version :

```bash
git checkout <commit> -- data/raw/telco_customer_churn.csv.dvc params.yaml dvc.yaml dvc.lock
dvc pull
dvc checkout
dvc repro
```

## FastAPI + Docker serving

API FastAPI `POST /predict`, `GET /health`, Swagger `/docs`, `/redoc`, `/openapi.json`. Modèle chargé une seule fois au démarrage depuis MLflow Registry (`models:/customer-churn@champion`) ou fallback local `MODEL_SOURCE=local`. Pas de réentraînement. Pydantic valide input. Secrets `.env` ignoré. `API_KEY` optionnel.

Local :

```bash
PYTHONPATH=src uvicorn serving.api:app --host 0.0.0.0 --port 8000
```

Docker Compose + MLflow local :

```bash
cp .env.example .env
docker compose up --build -d
```

API `http://127.0.0.1:8000`, Swagger `http://127.0.0.1:8000/docs`, MLflow `http://127.0.0.1:5000`. `models/` monté read-only. `mlflow-data/` local. `.dvc`, `.dvc-storage`, `mlflow.db`, `mlartifacts`, caches secrets exclus `.dockerignore`.

Docker image optimisée multi-stage `python:3.11-slim-bookworm`, non-root, `PIP_NO_CACHE_DIR`, `PYTHONDONTWRITEBYTECODE`, healthcheck, pas DVC/tests/sources inutiles runtime.

Tests API :

```bash
PYTHONPATH=src python -m pytest tests/unit/test_serving_api.py tests/unit/test_model_loader.py -v
```

Curl :

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d @examples/predict_request.json
```

Voir `docs/api.md`, `docs/docker.md`.

## Vérification

```bash
python -m pip check
PYTHONPATH=src python -m pytest -v
ruff check src tests scripts
ruff format --check src tests scripts
```

ou :

```bash
make check
```

## Sorties

```text
data/interim/cleaned_telco_customer_churn.csv

data/processed/train.csv
data/processed/validation.csv
data/processed/test.csv

data/processed/train_transformed.csv
data/processed/validation_transformed.csv
data/processed/test_transformed.csv

data/processed/y_train.csv
data/processed/y_validation.csv
data/processed/y_test.csv

data/processed/split_summary.json

models/preprocessor.joblib
models/feature_names.json

reports/metrics/data_quality_report.json
reports/metrics/missing_values.csv
reports/metrics/duplicates_report.csv
reports/metrics/numeric_summary.csv
reports/metrics/categorical_summary.csv
reports/metrics/outliers_report.csv
reports/metrics/class_balance.csv
reports/metrics/class_weights.json

reports/metrics/eda_summary.json
reports/metrics/eda_numeric_summary.csv
reports/metrics/eda_categorical_summary.csv
reports/metrics/eda_churn_rate_by_category.csv
reports/metrics/eda_class_balance.csv
reports/metrics/eda_correlation_matrix.csv
```

## Secrets

Copie `.env.example` en `.env` seulement si nécessaire. `.env` n'est jamais commité.
