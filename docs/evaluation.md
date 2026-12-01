# Evaluation indépendante

`scripts/evaluate.py` ne réentraîne pas. Charge `pipeline.joblib`, lit CSV, `split_xy`, `predict_proba`, seuil, métriques, artefacts.

## Commande

```bash
PYTHONPATH=src python scripts/evaluate.py --model-path models/best_model_pipeline.joblib --data-path data/processed/test.csv --output-dir reports/metrics/evaluation
```

`--threshold` optionnel. Sinon `metadata.json` / `best_model_metadata.json`. Sinon `0.5`.

## Sorties

```text
evaluation_metrics.json
confusion_matrix.csv
classification_report.json
error_analysis.csv
misclassified.csv
false_positives.csv
false_negatives.csv
error_analysis_summary.json
evaluation_summary.json
```

## Métriques

Accuracy, Precision, Recall, F1, ROC-AUC, Balanced Accuracy, Average Precision, threshold, TN/FP/FN/TP.
