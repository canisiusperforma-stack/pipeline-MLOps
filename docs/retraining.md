# Procédure réentraînement si drift confirmé

1. **Distinguer Data Drift vs Concept Drift**. Data Drift seul => investigate, pas retraining automatique. Concept Drift confirmé avec vraies labels + baisse performance => `recommended`. 
2. **Vérifier cause**. Bug pipeline, schema, missingness, invalid values, `customerID`, target leakage, model threshold, business change, labels delay, seasonality. 
3. **Confirmer persistance**. Pas alerte sur petit échantillon. `min_current_rows`, `min_labels`, plusieurs fenêtres, human review. 
4. **Vraies labels suffisantes**. `ground_truth.jsonl`, `n_labels >= min_labels`, labels jointes `prediction_id`. Pas labels inventés. 
5. **Construire nouveau dataset**. `data/raw`, `data/interim`, `data/processed`. Pas `dvc repro` si données changent. `dvc add`, `dvc push`. 
6. **Éviter leakage**. `preprocessor.fit` train only. Validation/test held-out. Pas test pour choix modèle. `customerID`, `Churn`, `churn` exclus. 
7. **Baseline**. Comparer ancien modèle + baseline + nouveau. `random_state=42`. `n_jobs=1`. `mlflow`. 
8. **Métriques**. `F1`, `recall`, `precision`, `accuracy`, `ROC-AUC`, `PR-AUC`, `balanced_accuracy`, seuils métier. Pas accuracy seule. 
9. **Training reproductible**. `PYTHONHASHSEED=42`, `random_state=42`, DVC, requirements, configs, `MLflow`. `make train`. `mlflow.sklearn.log_model`. 
10. **Registry**. Nouvelle version `customer-churn`. `champion` alias seulement après validation. `mlflow` `MlflowClient.set_registered_model_alias`. 
11. **Déploiement sûr**. Canary, smoke tests `/health`, `/predict`, Swagger, Docker, CI. 
12. **Rollback**. Ancien `models:best_model_pipeline.joblib`, MLflow version/alias `champion`, `MODEL_VERSION`, `MODEL_URI`, `dvc checkout`, `git checkout`. 
13. **Monitoring après déploiement**. `make monitoring-run`, comparer baseline. `alerts`. `labels_unavailable`. 

## MLflow

`make train`, `mlflow.sklearn.log_model`, nouvelle version `customer-churn`, `mlflow` `MlflowClient`, alias `champion`, rollback version précédente.
