# Reproducibilité

## Seeds

- `random_state=42` everywhere. `RANDOM_STATE=42`. `set_global_seed`. `PYTHONHASHSEED=42`. `np.random.seed`. `random.seed`. `random_state=42`. `n_jobs=1`. `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`. `GridSearchCV(refit=True, error_score='raise', scoring='f1', n_jobs=1)`. `RandomForestClassifier(n_estimators=200, n_jobs=1, class_weight='balanced')`. `LogisticRegression(solver='liblinear', class_weight='balanced', max_iter=1000)`. `HistGradientBoostingClassifier(early_stopping=False, class_weight='balanced')`. `DummyClassifier(most_frequent)`. `train_test_split(stratify=y, random_state=42)`. No SMOTE. No resampling. No arbitrary row removal. No silent dedup. No outlier removal. No target imputation. `TotalCharges` blank→NaN→train impute. `handle_unknown=ignore`. **No `customer_id` feature.** `numpy==2.4.6`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `mlflow==3.18.0`, `evidently==0.7.23`, `dvc==3.67.1`, Python 3.11 CI / 3.11-3.12 WSL2, `PYTHONHASHSEED=42`. **Not guaranteed bitwise identical across CPU/OS/BLAS versions.** 

## Environnement isolé

```bash
python3.11 -m venv .venv   # ou python3.12
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-api.txt
python -m pip check
```

WSL2 Ubuntu. `.venv`. `PYTHONPATH=src`. `.env`. `PYTHONHASHSEED=42`. `MLFLOW_DISABLE_AGENT_HINT=1`.

## Données immuables + schéma

Raw `data/raw/telco_customer_churn.csv`. `download_dataset.py`. `validate_raw_telco_churn`, `validate_cleaned_telco_churn`. `churn=1` `Churn=Yes`, `0` `No`. `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`. `numpy`. 

## Preprocessing train-only

`build_preprocessor`. `preprocessor.fit` `X_train`. `fit_transform_train_only`. `preprocessor.transform` val/test. `train.csv` `validation.csv` `test.csv`. `test_used_for_selection=false`. `data.preprocessing`. `preprocessor.joblib`, `feature_names.json`. `class_weight` train-only. 

## Split stratifié 70/15/15

`stratified_train_validation_test_split`. 7043 → 4930/1056/1057. `n_features_input=19`, transformed 45. `no_arbitrary_row_removal`. 

## Modèle + seuil

`Pipeline(ColumnTransformer + classifier)`. `f1`. `choose_threshold_f1` validation. `np.clip(1e-6,1-1e-6)`. `model.threshold`. `evaluation.threshold`. `evaluate_saved_model`. `models/best_model_pipeline.joblib`, `best_model_metadata.json`. `mlflow`. `models:/customer-churn@champion`. `MODEL_VERSION`. 

## DVC restauration exacte

```bash
dvc config core.autostage true
dvc remote add -d localstorage .dvc-storage
dvc add data/raw/telco_customer_churn.csv
dvc push
dvc pull
dvc checkout
dvc repro
# restaurer une version
git checkout <commit> -- data/raw/telco_customer_churn.csv.dvc params.yaml dvc.yaml dvc.lock
dvc pull
dvc checkout
dvc repro
# make dvc-version-restore COMMIT=<sha> TARGET=data/raw/telco_customer_churn.csv.dvc
```

`dvc.lock`. `params.yaml`. `*.dvc`. `dvc.yaml`. `dvc.lock`. `dvc params diff`. `dvc status`. `dvc dag`. `dvc doctor`. `.dvc/cache`, `.dvc/tmp`, `.dvc-storage`. `.dvc-storage`. `.dvc/config`. **raw data not Git.** `git rm --cached` `.gitkeep` DVC output. `PYTHONPATH=src python`. `dvc` `cmd python`. `PYTHONPATH=src`. 

## MLflow

`sqlite:///mlflow.db`. `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI`. `customer-churn-prediction`. `customer-churn`. `champion`. `mlflow.sklearn.log_model`, `mlflow.register_model`. `mlflow.sklearn.load_model`. `mlflow.pyfunc.load_model`. `mlflow server`. `mlartifacts`. `mlflow-skinny`. `mlflow.db`, `mlruns`, `mlartifacts`, `mlflow-data`. 

## `dvc repro` reproduction

```bash
PYTHONHASHSEED=42 dvc repro
```

Résultat mesuré localement (Python 3.14/Windows `.venv` ici ; cible Python 3.11 WSL2) : `random_forest`, `customer-churn` v2 `champion`, `threshold=0.5172443443293515`, test `accuracy=0.7682`, `precision=0.5533`, `recall=0.6655`, `f1=0.6042`, `roc_auc=0.8346`, `average_precision=0.6574`, `balanced_accuracy=0.7354`, `n=1057`, `TP=187 FP=151 FN=94 TN=625`. **Pas de metrics inventées.** 

## Déterminisme non garanti

`scikit-learn` version, `numpy`, `pandas`, `joblib`, `mlflow`, `evidently`, `dvc`, `Python`, OS, CPU, BLAS, threads. `n_jobs=1`. `numpy` `pandas` pinned API. `mlflow` `mlflow-skinny`. `requirements*.txt`. `dvc.lock`. 

## `PYTHONPATH=src` Windows PowerShell vs Ubuntu WSL2

Production Ubuntu WSL2 : `PYTHONPATH=src python ...`, `source .venv/bin/activate`, `make`. `dvc.yaml` `python`. `PYTHONPATH=src`. Windows PowerShell : `$env:PYTHONPATH='src'; .venv\Scripts\python ...`, `;` not `&&`, `Set-Location`, `mkdir`. `make` pas installé PowerShell. `.venv\Scripts`. `dvc`. Original `PYTHONPATH=src python ...`. `dvc repro`. `make` `PYTHONPATH=src`. 

## `PYTHONHASHSEED=42` + `n_jobs=1` + `random_state=42`. 
