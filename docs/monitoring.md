# Monitoring — Data Drift + Concept Drift

## Objectif

Surveiller Customer Churn en production sans prétendre connaître les vraies labels lorsqu'elles ne sont pas disponibles.

## Data Drift vs Concept Drift

### Data Drift

Changement de distribution des **features** entrées par rapport aux données de référence.

Exemples :

- `MonthlyCharges` augmente ;
- `tenure` change ;
- `Contract=Month-to-month` augmente ;
- `PaymentMethod` change ;
- nouvelles catégories ;
- valeurs manquantes augmentent ;
- schéma change ;
- population change ;
- bug pipeline.

Data Drift **ne prouve pas** baisse performance. Il faut vérifier contexte et, si possible, performance avec vraies labels.

### Concept Drift

Changement de relation `P(churn | features)`. Les features peuvent être stables mais modèle se tromper.

Exemples :

- comportement client change ;
- pricing change ;
- métier change ;
- labels changent ;
- définition churn change ;
- `F1`, `recall`, `precision`, `accuracy`, `ROC-AUC` dégradent avec vraies labels.

Concept Drift **ne peut pas être mesuré sans vraies labels**. Sans labels : `performance_status=not_assessed`, `concept_drift_detected=false`, `labels_available=false`, pas de `roc_auc`, pas de `f1`. Data Drift peut être détecté sans labels.

## Données de référence

`data/monitoring/reference.csv`.

Référence = train représentatif après preprocessing source, sans `customerID`, sans leakage, avec :

- features ;
- `churn` si connu ;
- `prediction` si modèle dispo ;
- `prediction_probability` si modèle dispo.

Construit :

```bash
make monitoring-reference
```

ou :

```bash
PYTHONPATH=src python scripts/build_monitoring_reference.py --input data/processed/train.csv --output data/monitoring/reference.csv --model-path models/best_model_pipeline.joblib --random-state 42
```

Référence stable versionnée DVC/Git selon politique. Pas de secrets, pas de `customerID`.

## Collecte données utilisées pour prédictions

FastAPI `POST /predict` appelle `MonitoringService.record_prediction`.

`customer_id` **n'est pas feature ML**. `customerID`, `Churn`, `churn` exclus du preprocessing. `customer_id` traçant. `MONITORING_HASH_CUSTOMER_ID=true` hashe SHA-256. Pas de secrets logs. Pas `PII`. `request_id`. `prediction_id`. `timestamp`. `model_name`, `model_version`, `model_uri`. `threshold`. `churn_probability`, `churn_prediction`. `features`. `metadata`. `true_label` initialement `null`. 

## Enregistrer prédictions

`data/monitoring/predictions.jsonl`.

Chaque ligne JSON. Logging séparé. `prediction_id`. `customer_id`. `timestamp`. `model`. `probability`. `prediction`. `features`. `request_id`. `true_label`. 
POST `/predict` retourne `prediction_id`. `POST /monitoring/ground-truth`. `GET /monitoring/metrics`. `POST /monitoring/run`. `GET /monitoring/reports/latest`. `GET /health`. `GET /metrics`. 

`mlflow`. 

## Vraies labels

`data/monitoring/ground_truth.jsonl`.

POST :

```json
{
  "prediction_id": "...",
  "true_label": 1,
  "source": "crm"
}
```

`true_label` 1 churn, 0 no churn. `Yes/No`, `true/false`, `1/0`. `prediction_id`. `customer_id`. `timestamp`. `source`. 
Join `join_predictions_with_truth`. Pas de labels inventés. `labels_available`. `n_labels`. `min_labels`. 

## Organisation données monitoring

```text
data/monitoring/reference.csv
data/monitoring/predictions.jsonl
data/monitoring/ground_truth.jsonl
data/monitoring/current.csv
data/monitoring/baseline_metrics.json
data/monitoring/scenarios/...
reports/monitoring/latest/monitoring_report.json
reports/monitoring/latest/alerts.json
reports/monitoring/latest/evidently_report.html
reports/monitoring/latest/evidently_report.json
reports/monitoring/latest/current.csv
```

## Evidently

`src/monitoring/evidently_reports.py`.

Evidently `0.7.23`. `Report`. `DataDriftPreset`. `DataQualityPreset`. `ClassificationPreset`. `ColumnMapping`. `target="churn"`, `prediction="prediction"`, numeric/categorical features. `prediction_probability` conservée dans les données. `save_html`. `as_dict`. `report.json`. 
Data Drift + Data Quality. Classification inclus uniquement si `churn` + `prediction`. 

HTML `evidently_report.html`. JSON `evidently_report.json`. `monitoring_report.json`. `alerts.json`. `current.csv`. 

## Comparaison reference vs current

`src/monitoring/drift.py`.

Numériques : `tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`. Catégorielles. `__MISSING__`. 
Métriques `PSI`, `KS`, `chi2`. `n_reference`, `n_current`, missing rates, new categories, `kind`, `drifted`, `warning`, `severity`. 

PSI : `<0.1` stable, `0.1-0.2` warning, `>0.2` drift. 
KS `alpha=0.01`. `chi2` `alpha=0.01`. `numpy`, `pandas`, `scipy`. 

## Performance qualité modèle

`src/monitoring/performance.py`.

`Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `Average Precision`, `Balanced Accuracy`. `TP`, `TN`, `FP`, `FN`. `baseline_metrics`. `drops`. `alerts`. 
No labels => `not_assessed`. `min_labels`. 
Concept drift alerts `f1_drop`, `recall_drop`, `precision_drop`, `accuracy_drop`, `roc_auc_drop`. 

## Seuils alerte justifiés

`src/monitoring/config.py`. `MONITORING_*`. 

PSI `0.1` warning, `0.2` alert. KS/chi2 `0.01`. `min_drifted_feature_share=0.10`. `min_reference_rows=100`, `min_current_rows=50`, `min_labels=50`. 
F1 drop `0.05`, recall drop `0.05`, precision drop `0.05`, accuracy drop `0.05`, ROC-AUC drop `0.03`. 
Min sample. No arbitrary alerts. `insufficient_data`. No concept drift without labels. No retraining on data drift alone. 

## Script monitoring automatisé

`scripts/run_monitoring.py`. 

```bash
PYTHONPATH=src python scripts/run_monitoring.py --reference-data data/monitoring/reference.csv --current-data data/monitoring/scenarios/numeric_data_drift.csv --output-dir reports/monitoring/numeric_data_drift
PYTHONPATH=src python scripts/run_monitoring.py --reference-data data/monitoring/reference.csv --predictions-path data/monitoring/predictions.jsonl --ground-truth-path data/monitoring/ground_truth.jsonl --output-dir reports/monitoring/production
make monitoring-run
```

`--min-current-rows`, `--min-labels`. `MONITORING_*`. 

## API monitoring

`GET /monitoring/metrics`. `POST /monitoring/ground-truth`. `POST /monitoring/run`. `GET /monitoring/reports/latest`. `GET /health`. `GET /metrics`. No Prometheus paid. JSON. 
`POST /monitoring/run`. 

## Hardware limited

Pandas chunk/read CSV, pas Spark. Pas GPU. `n_jobs=1`. Batch. Sample `reference_size`. `random_state=42`. No full huge history. JSONL append. `MONITORING_ENABLED`, `MONITORING_LOG_PREDICTIONS`. `PYTHONDONTWRITEBYTECODE`. `n_jobs`. 
Evidently `matplotlib`, `plotly`. 

## MLflow

Les modèles restent versionnés dans MLflow Model Registry (`customer-churn`, alias `champion`). Les runs de monitoring peuvent être journalisés séparément ; ne pas modifier `champion` sans validation.
