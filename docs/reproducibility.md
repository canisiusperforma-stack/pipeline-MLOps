# Procédure complète de reproduction

## Prérequis

- Git + DVC remote local `.dvc-storage`.
- Python venv.
- MLflow local `sqlite:///mlflow.db`.
- raw dataset versionné `data/raw/telco_customer_churn.csv.dvc`.
- `params.yaml`, `dvc.yaml`, `dvc.lock`, `configs/training.json`.
- `mlflow` history `mlflow.db` ou backup artifacts + `mlartifacts`.
- `random_state=42`, `n_jobs=1`.

## Nouveau clone

```bash
git clone <repo-url>
cd end-to-end-mlops-pipeline

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

dvc pull
dvc checkout

# MLflow local si nécessaire
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

## Reproduire entraînement

```bash
dvc repro
```

ou :

```bash
make dvc-repro
```

Étapes :

1. `preprocess`.
2. `train`.
3. `evaluate`.

## Vérifier cache + DAG

```bash
dvc dag
dvc status
dvc params diff
dvc params diff
dvc diff
```

## Changer paramètre

```bash
# edit params.yaml
dvc repro
```

DVC ne réexécute que stage concernée + downstream.

## Ancienne version

```bash
git checkout <commit> -- data/raw/telco_customer_churn.csv.dvc params.yaml dvc.yaml dvc.lock
dvc pull
dvc checkout
dvc repro
```

## Vérifier MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
mlflow.sklearn.load_model("models:/customer-churn@champion")
```

UI `http://127.0.0.1:5000`.

## Sorties

```text
dvc.lock
models/best_model_pipeline.joblib
models/best_model_metadata.json
models/best_model_pipeline.joblib
reports/metrics/training/model_comparison.csv
reports/metrics/evaluation/evaluation_metrics.json
mlflow.db
mlartifacts/
mlruns/
```

DVC track `models`, `data`, `reports`, not `mlflow.db` / `mlartifacts` / `mlruns`. Git not track grosses données. `dvc.lock` est source of truth data reproducibility.
