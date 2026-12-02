# Drift détaillée

## Data Drift

Distribution `P(X)` change. Reference vs current. `DataDriftPreset`, `DataQualityPreset`, custom PSI. 
No concept drift inference. No true labels needed for feature drift. 

## Concept Drift

`P(Y|X)` change. Performance drop with true labels. `ClassificationPreset`. `compute_performance`. `labels_available`. `n_labels`. `baseline_metrics`. `drops`. 
No labels => `not_assessed`. 

## Qualité données

Missingness, schema, new categories, invalid values, duplicates, null target, prediction missing. `DataQualityPreset`. `n_reference_missing`, `n_current_missing`, `missing_rate`. `new_categories`. 

## Seuils

`psi_warning_threshold=0.1`, `psi_alert_threshold=0.2`, `ks_alpha=0.01`, `categorical_alpha=0.01`, `min_drifted_feature_share=0.10`, `min_reference_rows=100`, `min_current_rows=50`, `min_labels=50`, `f1_drop_threshold=0.05`, `recall_drop_threshold=0.05`, `precision_drop_threshold=0.05`, `accuracy_drop_threshold=0.05`, `roc_auc_drop_threshold=0.03`. 

## Faux positifs

Seasonality, population shift bénign, sampling noise, reference non représentative, small sample, missing data pipeline, label delay, model input schema change. Min sample + human validation + persistence + business context. `warning` vs `alert`. 

## MLflow

Conserver `model_name`, `model_version`, `model_uri` dans `predictions.jsonl`. Comparer drift par version modèle. `champion` alias stable.
