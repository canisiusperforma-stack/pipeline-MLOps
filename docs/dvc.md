# DVC — Data Versioning + reproducible pipeline

## Concepts

- **Git metadata** : code, `dvc.yaml`, `params.yaml`, `.dvc/config`, `dvc.lock`, `*.dvc`.
- **DVC data** : datasets, transformés, artefacts lourds.
- **DVC cache** : `.dvc/cache`, local, ignoré Git.
- **DVC remote** : `.dvc-storage`, local, ignoré Git.
- **Stage** : `preprocess`, `train`, `evaluate`.
- **DAG** : `dvc dag`.
- **Reproduction** : `dvc repro`.
- **Lock** : `dvc.lock`.
- **Params** : `params.yaml`.
- **Outputs** : `outs`.
- **Dependencies** : `deps`.
- **`dvc checkout`** : restaure fichiers depuis cache.
- **`dvc pull` / `dvc push`** : synchronise remote local.
- **`dvc add`** : versionne dataset brut.
- **`dvc status`** : voit ce qui est dirty.
- **`dvc diff`** : compare data versions.
- **MLflow séparé** : `mlflow.db`, `mlartifacts`, `mlruns`, expériences MLflow préservées. DVC ne versionne pas `mlflow.db`.

## Installer + init

```bash
python -m pip install dvc==3.67.1
dvc init
mkdir -p .dvc-storage
dvc remote add -d localstorage .dvc-storage
dvc config core.autostage true
```

`.dvc/config` créé :

```ini
[core]
    remote = localstorage
    autostage = true
[remote "localstorage"]
    url = ../.dvc-storage
```

## Versionner dataset brut

Place `telco_customer_churn.csv` dans `data/raw`.

```bash
dvc add data/raw/telco_customer_churn.csv
git add data/raw/telco_customer_churn.csv.dvc .gitignore
dvc push
git commit -m "Add versioned raw Telco Customer Churn dataset"
```

`data/raw/telco_customer_churn.csv` n'est pas commité Git. `data/raw/telco_customer_churn.csv.dvc` l'est. Le fichier réel est dans `.dvc-storage`.

Pas de gros fichier inutile dans Git.

## `dvc.yaml`

```yaml
stages:
  preprocess:
    cmd: PYTHONPATH=src python scripts/run_data_pipeline.py --params-file params.yaml
    deps:
      - data/raw/telco_customer_churn.csv
      - scripts/run_data_pipeline.py
      - src/data
      - src/features
      - params.yaml
    params:
      - data.random_state
      - data.validation_size
      - data.test_size
      - data.raw_path
      - data.interim_dir
      - data.processed_dir
      - data.preprocessing_dir
      - data.reports_dir
      - data.models_dir
    outs:
      - data/interim
      - data/processed
      - data/preprocessing
      - reports/metrics/preprocessing

  train:
    cmd: PYTHONPATH=src python scripts/train.py --config params.yaml
    deps:
      - data/processed/train.csv
      - data/processed/validation.csv
      - scripts/train.py
      - src/models
      - src/features
      - src/data
      - params.yaml
      - configs/training.json
    params:
      - model.random_state
      - model.cv_folds
      - model.scoring
      - model.selection_metric
      - model.n_jobs
      - model.class_weight
      - model.threshold
      - model.include_baseline
      - model.include_gradient_boosting
      - model.train_path
      - model.validation_path
      - model.models_dir
      - model.reports_dir
      - model.config_path
      - mlflow.enabled
      - mlflow.tracking_uri
      - mlflow.registry_uri
      - mlflow.experiment_name
      - mlflow.registered_model_name
      - mlflow.model_alias
    outs:
      - models
      - reports/metrics/training

  evaluate:
    cmd: PYTHONPATH=src python scripts/evaluate.py --params-file params.yaml
    deps:
      - models/best_model_pipeline.joblib
      - data/processed/test.csv
      - scripts/evaluate.py
      - src/models
      - src/features
      - src/data
      - params.yaml
    params:
      - evaluation.model_path
      - evaluation.data_path
      - evaluation.output_dir
      - evaluation.target_column
      - evaluation.threshold
    outs:
      - reports/metrics/evaluation
```

## Params

```yaml
data:
  random_state: 42
  validation_size: 0.15
  test_size: 0.15

model:
  random_state: 42
  cv_folds: 3
  scoring: f1
  selection_metric: f1
  n_jobs: 1
  class_weight: balanced

mlflow:
  enabled: true
  tracking_uri: sqlite:///mlflow.db
  registry_uri: sqlite:///mlflow.db
  experiment_name: customer-churn-prediction
  registered_model_name: customer-churn
  model_alias: champion

evaluation:
  threshold: null
```

Changements `data.*` → `preprocess` + downstream. Changements `model.*` → `train` + `evaluate`. Changements `mlflow.*` → `train`. Changements `evaluation.*` → `evaluate`. Code dépendances → stage correspondante + downstream. `params` déclarés → DVC invalide stage. `dvc.lock` hash → `dvc repro`.

## Pipeline automatisé

`preprocess` : `scripts/run_data_pipeline.py`, reads `params.yaml`, no leakage, `random_state`, outputs raw+transformed.
`train` : `scripts/train.py`, uses `params.yaml`, `mlflow_enabled`, `mlflow_tracking_uri`, `mlflow_registry_uri`, `mlflow_experiment_name`, `mlflow_registered_model_name`, `mlflow_model_alias`, saves local joblib + MLflow.
`evaluate` : `scripts/evaluate.py`, independent, no retrain, saves metrics.

## MLflow preservation

DVC `dvc repro` ne supprime pas `mlflow.db`, `mlartifacts`, `mlruns`. `mlflow` `mlflow_registered_model_name`, alias `champion`, `mlflow` version history preserved. DVC `dvc.lock` preserves data/model artifact versions. Reproduce MLflow runs require tracking backend persistent local `mlflow.db` or artifacts `.dvc` separately.

## Commands

```bash
dvc repro
dvc repro preprocess
dvc repro train
dvc repro evaluate
dvc repro --force
dvc repro --no-commit
dvc repro --pull
dvc repro --single-item train
dvc dag
dvc status
dvc diff
dvc params diff
dvc params diff
dvc pull
dvc push
dvc checkout
dvc commit
dvc cache dir
dvc doctor
```

## Restauration ancienne version

```bash
git checkout <commit> -- data/raw/telco_customer_churn.csv.dvc params.yaml dvc.yaml dvc.lock
dvc pull
dvc checkout
dvc repro
```

Si `dvc.lock` n'existe pas à ancien commit, restaurer `dvc.yaml`, `params.yaml`, `*.dvc`, puis `dvc pull`, `dvc checkout`, `dvc repro`.

## Vérification

```bash
dvc doctor
dvc dag
dvc status
python -m pytest tests/unit -v
```
