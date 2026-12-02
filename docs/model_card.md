# Model card — Customer Churn `customer-churn`

## Identité

- **Nom enregistré MLflow :** `customer-churn`. **Alias :** `champion`. **Expérience :** `customer-churn-prediction`. **Version :** voir `mlflow`. `models:/customer-churn@champion`, `models:/customer-churn/N`. `MODEL_VERSION`. 
- **`model_name`.** `best_model_metadata.json`. `best_model`. `mlflow_registered_model_version`. `mlflow_model_uri`. 
- **Artefact local :** `models/best_model_pipeline.joblib` + `models/best_model_metadata.json`. `mlflow.sklearn`. `mlflow-skinny`. `MODEL_SOURCE=mlflow|local`. 

## Tâche

**Customer Churn Prediction** binaire. `churn=1` `Churn=Yes`, `churn=0` `Churn=No`. **`P(churn=1)`**. Prédiction binaire `churn_prediction=int(probability >= threshold)`. **Seuil explicite** défaut `0.5`, metadata `threshold`, choisi validation F1, `threshold` request. **`accuracy` non suffisante.** `f1`, `precision`, `recall`, `roc_auc`, `average_precision`, `balanced_accuracy`, `TN/FP/FN/TP`, `classification_report`. 

## Données

- Source IBM Telco Customer Churn `data/raw/telco_customer_churn.csv`. ~7043 lignes, 21 colonnes brutes. `customerID` identifiant exclu. `Churn` cible. 
- Split stratifié **70/15/15** `random_state=42`. train 4930 / validation 1056 / test 1057. `n_features_input=19`. transformé 45. 
- `TotalCharges` blank→NaN. numériques `SimpleImputer(median)` + `StandardScaler`. catégorielles `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown=ignore, sparse_output=false)`. `remainder=drop`. `preprocessor.fit` X_train. **No leakage.** No arbitrary row removal. No silent dedup. No outlier removal. No target imputation. `class_weight=balanced`. No SMOTE. `customer_id` not feature. `customerID`. `churn`. `Churn`. 
- `customer_id` monitoring hashed. **No sensitive data.** 

## Modèle

- `scikit-learn` `Pipeline(ColumnTransformer + classifier)`. `GridSearchCV(f1, StratifiedKFold(3), refit, n_jobs=1, error_score=raise)`. `random_state=42`, `n_jobs=1`, `PYTHONHASHSEED=42`. `class_weight=balanced`. `scoring=f1`, `selection_metric=f1`, `selection_data=validation`, `test_used_for_selection=false`. `no_data_leakage=true`. 
- Candidats `dummy`, `logistic_regression`, `random_forest`, `hist_gradient_boosting`. **Choisi `random_forest`.** `n_estimators=200`. 
- **Validation gate** `models.validation`. Pas register/champion si échec. `champion` après validation. `evaluate` independent test. 

## Performance mesurée

Ce qui suit est **mesuré localement** par `dvc repro` + `scripts/evaluate.py` sur test held-out `n=1057` (n_positive=281). **Pas de metrics inventées.** Reproducible `random_state=42`. Env Python 3.14 Windows `.venv` ici ; cible Python 3.11 WSL2. Peut varier selon `scikit-learn`, `numpy`, `pandas`, `mlflow`, `evidently`, `dvc`, `joblib`, OS, CPU, BLAS. `n_jobs=1`. 

| Métrique | Valeur test |
|---|---|
| model | random_forest |
| threshold | 0.5172443443293515 |
| accuracy | 0.7682119205298014 |
| precision | 0.5532544378698225 |
| recall | 0.6654804270462633 |
| f1 | 0.6042003231017771 |
| roc_auc | 0.83457001871079 |
| average_precision | 0.6574448191848676 |
| balanced_accuracy | 0.735446399090142 |
| n_samples | 1057 |
| n_predicted_positive | 338 |
| TN | 625 |
| FP | 151 |
| FN | 94 |
| TP | 187 |

`model_comparison.*`, `evaluation_metrics.json`, `confusion_matrix.csv`, `classification_report.json`, `misclassified.csv`, `false_positives.csv`, `false_negatives.csv`. 

## Serving

FastAPI `POST /predict`. `PredictionRequest`. `extra=forbid`. `Literal`. `allow_inf_nan=false`. `TotalCharges` null. unknown category ignore. `PredictionResponse`. `customer_id`. `prediction_id`. `GET /health`, `/model-info`, `/`, `/docs`, `/redoc`, `/openapi.json`. `GET /metrics`, `/monitoring/metrics`, `POST /monitoring/ground-truth`, `POST /monitoring/run`, `GET /monitoring/reports/latest`. `API_KEY`. `X-Request-ID`. `422/401/500/503`. `MODEL_*`. `MODEL_SOURCE`. `DEFAULT_THRESHOLD`. `model loaded once`. no retraining. monitoring no break. 

## Monitoring

Evidently `0.7.23`. `reference`. `baseline`. **Data Drift** KS/chi2/PSI/missing/new. **Concept Drift** only real labels + baseline + min labels. `not_assessed`. No Concept Drift without labels. No auto retrain on data drift. human. `MONITORING_*`. `docs/drift.md`, `docs/retraining.md`. 

## Limites / usage

- `customer_id` not feature; excluded. `customer_id` tracking. hashed monitoring. 
- `TotalCharges` missing imputed train. unknown categories ignore. `SeniorCitizen` 0/1. `tenure>=0`. `MonthlyCharges>=0`. 
- `scikit-learn` `TotalCharges` null. `TotalCharges` `None`. 
- **Not a causal model.** **No fairness audit yet.** `gender`, `SeniorCitizen`, etc. protected attributes considered but not a complete bias audit. **No guarantee of future performance.** Data drift/concept drift. labels. 
- `P(churn=1)` probability calibration not separately verified. threshold validation F1. 
- `mlflow` `cloudpickle`. safe artifacts. 
- 8 Go. `n_jobs=1`. no GPU. no Kubernetes. no Spark. no paid. 
- `mlflow` `sqlite` local. `mlflow` `champion`. `mlflow.db` ignored. `dvc`. 

## Versionning

`mlflow`. `dvc`. `dvc.lock`. `random_state=42`. `mlflow_registered_model_version`. `mlflow_model_uri`. `models:/customer-churn@champion`. `docs/reproducibility.md`. `docs/retraining.md`. canary + rollback. previous version. `MODEL_VERSION`. 
