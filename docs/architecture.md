# Architecture — End-to-End MLOps Pipeline

## Objectif

Pipeline reproductible pour **Customer Churn Prediction**, sans fuite de données, sans technologies inutiles, compatible Ubuntu WSL2, 8 Go RAM, outils gratuits open source.

## Flux

```text
data/raw
   ↓ ingestion CSV
validation schéma brut
   ↓ clean + type
data/interim
   ↓ rapport qualité + EDA diagnostique
split stratifié train/validation/test
   ↓ X/y sans leakage
preprocessor.fit(X_train)
   ↓ transform train/validation/test
data/processed + models/preprocessor.joblib
   ↓ déséquilibre diagnostic + class weights train-only
reports/metrics + tests + docs
```

## Principes

- raw data never modified ;
- no arbitrary row removal ;
- no silent deduplication ;
- no outlier removal ;
- no target imputation ;
- preprocessing fitted on train only ;
- fixed random_state=42 ;
- tests reproducible ;
- no paid tech.
