# FastAPI Customer Churn API

## Architecture backend

```text
src/serving/
├── api.py            # routes, lifespan, middleware, exception handlers, Swagger
├── config.py         # env config + SecretStr API key
├── model_loader.py   # load once at startup MLflow Registry or local joblib
├── predictor.py      # inference, no training
└── schemas.py        # Pydantic request/response validation
```

Responsibilities :

- `api.py`: HTTP, DI `get_loaded_model`, health, errors, logs.
- `config.py`: `ServingConfig.from_env`, no hardcoded secrets.
- `model_loader.py`: `mlflow.sklearn.load_model`, `mlflow.set_tracking_uri`, `mlflow.set_registry_uri`, `MlflowClient`, threshold metadata.
- `predictor.py`: `predict_proba`, `predict_score`, no `fit`, no retraining.
- `schemas.py`: strict Pydantic, `extra="forbid"`, `allow_inf_nan=False`, `Literal`, ranges.

## Model loading

Startup `lifespan`:

```python
app.state.model = load_model(config)
```

`MODEL_SOURCE=mlflow` default:

```text
MODEL_URI=models:/customer-churn@champion
```

or generated:

```text
models:/customer-churn@champion
models:/customer-churn/1
```

with `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI`, `MLFLOW_REGISTERED_MODEL_NAME`, `MLFLOW_MODEL_ALIAS`, `MLFLOW_MODEL_VERSION`. Not loaded per request. No retraining.

`MODEL_SOURCE=local`:

```text
MODEL_PATH=models/best_model_pipeline.joblib
```

Threshold read `models/best_model_metadata.json`. `DEFAULT_THRESHOLD=0.5`. Request `threshold` optional override.

## Endpoints

### GET `/health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "customer-churn",
  "model_version": "1",
  "model_uri": "models:/customer-churn@champion"
}
```

### GET `/model-info`

```json
{
  "model_name": "customer-churn",
  "model_version": "1",
  "model_uri": "models:/customer-churn@champion",
  "model_source": "mlflow",
  "threshold": 0.5
}
```

### POST `/predict`

Request :

```json
{
  "customer_id": "CUST-001",
  "features": {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 358.2
  },
  "threshold": 0.5
}
```

`customer_id` optional traçant, excluded from ML. `features` strict. `TotalCharges` nullable and imputed by pipeline. Unknown fields rejected. `Churn`, `churn`, `customerID` rejected.

Response :

```json
{
  "customer_id": "CUST-001",
  "churn_probability": 0.73,
  "churn_prediction": 1,
  "threshold": 0.5,
  "model_name": "customer-churn",
  "model_version": "1",
  "model_uri": "models:/customer-churn@champion"
}
```

### Swagger

- `GET /docs`
- `GET /redoc`
- `GET /openapi.json`

## Errors

- `422` Pydantic `RequestValidationError`.
- `401` optional `API_KEY` invalid.
- `503` model not loaded.
- `500` inference error.
- global handler no stack trace to client.
- `X-Request-ID` accepted and returned.
- logs request method path status duration request_id.

## Secrets

`.env` ignored. `.env.example`. `API_KEY` `SecretStr`. No secrets in image. No `.env` in Docker. `mlflow` local. `CORS_ALLOW_ORIGINS`. `no-new-privileges`, `cap_drop`, read-only, non-root.

## Run local

```bash
PYTHONPATH=src python -m uvicorn serving.api:app --host 0.0.0.0 --port 8000
```

or `make api-run`.

## Tests

```bash
PYTHONPATH=src python -m pytest tests/unit/test_serving_api.py tests/unit/test_model_loader.py -v
```

or `make api-test`. `TestClient`, mock `load_model`, no MLflow server needed.

## Curl

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d @examples/predict_request.json
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/openapi.json
```

If `API_KEY`:

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -H 'X-API-Key: ...' -d @examples/predict_request.json
```
