# Data Pipeline

1. Read raw CSV.
2. Validate raw schema.
3. Clean and type data.
4. Validate cleaned schema.
5. Save `data/interim/cleaned_telco_customer_churn.csv`.
6. Generate data quality report.
7. Run diagnostic EDA.
8. Stratified split 70/15/15 random_state=42.
9. Split X/y.
10. Fit preprocessor on X_train only.
11. Transform train/validation/test.
12. Save splits, transformed splits, y files, preprocessor, feature names.
13. Save class balance and train-only class weights.
14. Run `pytest`.
15. Do not train model in this phase.

## Commands

```bash
PYTHONPATH=src python scripts/download_dataset.py --destination data/raw/telco_customer_churn.csv
PYTHONPATH=src python scripts/run_data_pipeline.py --raw-path data/raw/telco_customer_churn.csv --random-state 42
PYTHONPATH=src python -m pytest tests/unit -v
```
