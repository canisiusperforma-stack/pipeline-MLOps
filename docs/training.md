# Entraînement ML reproductible

## Objectif

Comparer plusieurs modèles `scikit-learn` complets (`Pipeline` = preprocessing + classifier), choisir le meilleur sur **validation**, jamais sur test.

## Données

Utilise les sorties du pipeline data prep :

```text
data/processed/train.csv
data/processed/validation.csv
data/processed/test.csv
```

- `train.csv` : fit modèle + preprocessing + CV.
- `validation.csv` : sélection hyperparamètres + seuil.
- `test.csv` : évaluation indépendante finale uniquement.

## Modèles

- `DummyClassifier(strategy="most_frequent")` baseline.
- `LogisticRegression`.
- `RandomForestClassifier`.
- `HistGradientBoostingClassifier` optionnel.

## Pipeline

```python
Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", classifier),
])
```

Preprocessing :

- numériques : `SimpleImputer(median)` + `StandardScaler`.
- catégorielles : `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`.
- `remainder="drop"`.
- exclusion `customerID`, `Churn`, `churn`.

## Hyperparamètres

`GridSearchCV` :

- `cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`.
- `scoring="f1"`.
- `n_jobs=1`.
- `refit=True`.
- `error_score="raise"`.
- paramètres préfixés `classifier__`.

## Déséquilibre

`class_weight="balanced"` pour `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`. Calculé dans chaque fold train par scikit-learn. Pas de resampling. Pas de SMOTE. Baseline sans poids.

## Seuil

Seuil par défaut `0.5`. Seuil final choisi sur validation uniquement en maximisant F1. Test n'est pas utilisé. `predict_with_threshold(score, threshold)`.

## Métriques

- Accuracy.
- Precision.
- Recall.
- F1.
- ROC-AUC.
- Balanced accuracy.
- Average precision.
- Matrice confusion TN/FP/FN/TP.
- Classification report.
- Analyse erreurs FP/FN.

## Artefacts

```text
models/<model_name>/pipeline.joblib
models/<model_name>/preprocessor.joblib
models/<model_name>/classifier.joblib
models/<model_name>/metadata.json
models/<model_name>/confusion_matrix_validation.csv
models/<model_name>/error_analysis_validation.csv

models/best_model_pipeline.joblib
models/best_preprocessor.joblib
models/best_model.joblib
models/best_model_metadata.json
models/best/...

reports/metrics/training/model_comparison.csv
reports/metrics/training/model_comparison.json
reports/metrics/training/training_summary.json
```

## Commandes

```bash
PYTHONPATH=src python scripts/train.py --train-path data/processed/train.csv --validation-path data/processed/validation.csv --models-dir models --reports-dir reports/metrics/training --config configs/training.json
make train
```
