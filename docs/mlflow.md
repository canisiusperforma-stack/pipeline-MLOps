# MLflow expert — tracking + Model Registry local

## Concepts

- **Tracking server** : service HTTP local pour stocker expériences, params, métriques, tags, artefacts.
- **Backend store** : métadonnées. Ici SQLite `mlflow.db`. Pas cloud payant.
- **Artifact store** : artefacts. Ici `./mlartifacts`. Pas S3 obligatoire.
- **Experiment** : regroupe runs. `customer-churn-prediction`.
- **Run** : un entraînement. `logistic_regression`, `random_forest`, `hist_gradient_boosting`, `dummy_most_frequent`, `training-session`.
- **Params** : hyperparams, random_state, cv, scoring, class_weight, n_features, chemins.
- **Metrics** : `cv.best_score`, `train.*`, `validation.*`, `best.validation_f1`.
- **Artifacts** : `model/`, `metadata/`, `local_artifacts/`, `reports/`, `best_model/`, CSV, JSON.
- **Model Registry** : versions de modèle. `customer-churn`.
- **Alias** : `champion`, `challenger`, `production`, `archived`. Champion = meilleur validation.
- **Model URI** : `models:/customer-churn@champion`, `models:/customer-churn/1`, `runs:/<run_id>/model`.

## Stockage local

```text
mlflow.db
mlartifacts/
mlruns/
```

`mlflow.db`, `mlartifacts`, `mlruns` sont ignorés Git. Aucun service cloud payant.

## Installer

```bash
python -m pip install -r requirements.txt
```

ou :

```bash
python -m pip install mlflow
```

## Serveur

```bash
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts \
  --host 127.0.0.1 \
  --port 5000
```

ou :

```bash
make mlflow-server
```

Interface : `http://127.0.0.1:5000`.

## UI sans registry server

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

`mlflow ui` affiche tracking. Model Registry requiert backend store SQLAlchemy ; préférer `mlflow server`.

## Entraînement automatique

`make train` appelle `scripts/train.py`, qui appelle `train_all_models`.

Chaque `train_single_model` crée un run MLflow :

- `mlflow.set_experiment`.
- `mlflow.start_run`.
- `mlflow.set_tags`.
- `mlflow.log_params`.
- `mlflow.log_metric`.
- `mlflow.log_metrics`.
- `mlflow.log_dict`.
- `mlflow.log_artifacts`.
- `mlflow.sklearn.log_model`.
- `mlflow.register_model` via `registered_model_name`.
- `mlflow.end_run`.
- `mlflow.models.infer_signature`.
- `input_example`.
- `mlflow.sklearn.load_model`.

## Mode local sans serveur

```bash
PYTHONPATH=src python scripts/train.py \
  --mlflow-tracking-uri sqlite:///mlflow.db \
  --mlflow-registry-uri sqlite:///mlflow.db
```

## Mode serveur

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make train
```

ou :

```bash
PYTHONPATH=src python scripts/train.py \
  --mlflow-tracking-uri http://127.0.0.1:5000 \
  --mlflow-registry-uri http://127.0.0.1:5000
```

## Variables

```text
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_REGISTRY_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=customer-churn-prediction
MLFLOW_REGISTERED_MODEL_NAME=customer-churn
MLFLOW_MODEL_ALIAS=champion
```

## Sélection meilleur modèle

1. chaque run log modèle enregistré ;
2. `model_comparison.csv` trie `validation_f1` ;
3. `training-session` choisit `best_model` ;
4. `mlflow_registered_model_version` récupéré ;
5. `promote_model_version(... alias="champion")` ;
6. artifact `models/best_model_pipeline.joblib` conservé pour compatibilité phases précédentes ;
7. `models/mlflow_model_registry.json` + `reports/metrics/training/mlflow_model_registry.json`.

## Charger pour prédiction

```bash
PYTHONPATH=src python scripts/predict_from_mlflow.py \
  --model-name customer-churn \
  --alias champion \
  --tracking-uri http://127.0.0.1:5000 \
  --input-csv data/processed/test.csv \
  --output-csv reports/metrics/mlflow_predictions.csv
```

Version explicite :

```bash
--version 1
```

Python :

```python
from models.mlflow_integration import load_registered_model
model = load_registered_model("customer-churn", alias="champion", tracking_uri="http://127.0.0.1:5000")
```

ou :

```python
import mlflow
model = mlflow.sklearn.load_model("models:/customer-churn@champion")
pred = model.predict(X)
```
