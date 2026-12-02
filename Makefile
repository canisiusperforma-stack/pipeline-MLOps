PYTHON ?= python
PYTHONPATH := src
MLFLOW_TRACKING_URI ?= sqlite:///mlflow.db
MLFLOW_REGISTRY_URI ?= $(MLFLOW_TRACKING_URI)
MLFLOW_BACKEND_STORE_URI ?= sqlite:///mlflow.db
MLFLOW_ARTIFACTS_DESTINATION ?= ./mlartifacts

.PHONY: check test lint format download-data data train evaluate mlflow-server mlflow-ui predict-mlflow dvc-repro dvc-dag dvc-pull dvc-push dvc-status dvc-version-restore api-run api-test docker-build docker-up docker-down docker-logs dvc-params monitoring-reference monitoring-scenarios monitoring-run clean

check: lint test
	$(PYTHON) -m pip check

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -v

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff check --fix src tests scripts
	ruff format src tests scripts

download-data:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/download_dataset.py --destination data/raw/telco_customer_churn.csv

data:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_data_pipeline.py --raw-path data/raw/telco_customer_churn.csv --random-state 42

train:
	PYTHONPATH=$(PYTHONPATH) MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) MLFLOW_REGISTRY_URI=$(MLFLOW_REGISTRY_URI) $(PYTHON) scripts/train.py --train-path data/processed/train.csv --validation-path data/processed/validation.csv --models-dir models --reports-dir reports/metrics/training --config params.yaml

evaluate:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/evaluate.py --model-path models/best_model_pipeline.joblib --data-path data/processed/test.csv --output-dir reports/metrics/evaluation

mlflow-server:
	mlflow server --backend-store-uri $(MLFLOW_BACKEND_STORE_URI) --artifacts-destination $(MLFLOW_ARTIFACTS_DESTINATION) --host 127.0.0.1 --port 5000

mlflow-ui:
	mlflow ui --backend-store-uri $(MLFLOW_BACKEND_STORE_URI) --port 5000

predict-mlflow:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/predict_from_mlflow.py --model-name customer-churn --alias champion --tracking-uri $(MLFLOW_TRACKING_URI) --input-csv data/processed/test.csv --output-csv reports/metrics/mlflow_predictions.csv

dvc-repro:
	dvc repro

dvc-dag:
	dvc dag

dvc-pull:
	dvc pull

dvc-push:
	dvc push

dvc-status:
	dvc status

dvc-params:
	dvc params diff

dvc-version-restore:
	@echo "Usage: make dvc-version-restore COMMIT=<git-commit> TARGET=data/raw/telco_customer_churn.csv.dvc"
	git checkout $(COMMIT) -- $(TARGET) params.yaml dvc.yaml dvc.lock
	dvc checkout
	dvc pull
	dvc repro

api-run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m uvicorn serving.api:app --host 0.0.0.0 --port 8000

api-test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest tests/unit/test_serving_api.py tests/unit/test_model_loader.py -v

docker-build:
	docker build -t end-to-end-mlops-pipeline-api:latest .

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

monitoring-reference:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/build_monitoring_reference.py --input data/processed/train.csv --output data/monitoring/reference.csv --model-path models/best_model_pipeline.joblib

monitoring-scenarios:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/generate_monitoring_scenarios.py --output-dir data/monitoring/scenarios

monitoring-run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_monitoring.py --reference-data data/monitoring/reference.csv --output-dir reports/monitoring/latest

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
	find . -type d -name .ruff_cache -prune -exec rm -rf {} +

