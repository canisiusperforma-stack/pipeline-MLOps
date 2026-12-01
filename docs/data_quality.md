# Data Quality

Reports :

- `data_quality_report.json`
- `missing_values.csv`
- `duplicates_report.csv`
- `numeric_summary.csv`
- `categorical_summary.csv`
- `outliers_report.csv`
- `class_balance.csv`
- `class_weights.json`

Rules :

- no target imputation
- no arbitrary row removal
- no silent deduplication
- no silent outlier removal
- invalid schema fails fast
- invalid target fails fast
- duplicate customerID fails fast
- unknown categories handled at inference
