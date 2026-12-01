# MLflow Model Registry

## Registered model

```text
customer-churn
```

## Versions

Chaque `mlflow.sklearn.log_model(... registered_model_name="customer-churn")` crée une nouvelle version. `mlflow_registered_model_version` est sauvegardé dans metadata.

## Aliases

```python
from models.mlflow_integration import promote_model_version

promote_model_version("customer-churn", "1", alias="champion")
promote_model_version("customer-churn", "2", alias="challenger")
```

- `champion` : meilleur validation.
- `challenger` : candidat.
- `production` : alias possible.
- `archived` : alias possible.

## Load

```python
mlflow.sklearn.load_model("models:/customer-churn@champion")
mlflow.sklearn.load_model("models:/customer-churn/1")
```

## Compatibilité

Local joblib reste disponible :

```text
models/best_model_pipeline.joblib
```

MLflow reste source of truth pour expériences + versions.

## Ne pas sélectionner test

`test_used_for_selection=false`. Selection `validation`. Test pour `scripts/evaluate.py`. Si test utilisé pour réajuster, il devient validation.
