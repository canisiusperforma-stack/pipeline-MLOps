# Model selection

## Règle

Ne jamais sélectionner le modèle uniquement sur test. Ne jamais entraîner sur test. Ne jamais choisir hyperparamètres sur test.

## Process

1. `GridSearchCV` sur `X_train`, CV stratifié.
2. Évaluer sur `X_validation`.
3. Choisir seuil sur `X_validation`.
4. Trier `model_comparison.csv` par `selection_metric`.
5. Sauvegarder `best_model_pipeline.joblib`.
6. Évaluer indépendamment sur `X_test` avec `scripts/evaluate.py`.

## Métrique par défaut

`f1`. Justification Customer Churn : données déséquilibrées, besoin équilibre precision/recall, pas accuracy seule. `roc_auc` disponible. Pour usage métier, ajuster selon coût FP vs FN et seuil.

## Ce qui n'est pas utilisé

- test pour sélection ;
- test pour CV ;
- test pour seuil ;
- MLflow activé par défaut, `--no-mlflow` possible ;
- cloud payant ;
- GPU ;
- Spark.
