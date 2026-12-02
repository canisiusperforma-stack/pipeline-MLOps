# CI/CD — GitHub Actions + GHCR + déploiement

Gratuit. Python **3.11** en CI. Pas de cloud payant, pas de registry payant, pas de Kubernetes. `GITHUB_TOKEN`. Aucun secret dans le dépôt.

## Workflows

### `.github/workflows/ci.yml` — `CI`

- Déclencheurs : `push` `main`, `pull_request`, `workflow_dispatch`.
- `permissions: contents: read`. `concurrency`.
- `PYTHONHASHSEED=42`, `PYTHONPATH=src`. Python `3.11`. `pip install -r requirements.txt -r requirements-api.txt`.
- Jobs :
  - **`quality`** `Ruff + package sanity` : `ruff check src tests scripts`, `ruff format --check src tests scripts`, `python -m pip check`.
  - **`unit-tests`** `python -m pytest tests/unit -v`.
  - **`preprocessing-tests`** `test_preprocessing test_cleaning test_validation test_split`.
  - **`model-performance`** `test_model_performance test_reproducibility test_metrics`.
  - **`docker`** `needs: [unit-tests, preprocessing-tests, model-performance]` : `scripts/create_smoke_model.py`, `docker/setup-buildx-action`, `docker/build-push-action`, `docker run -e MODEL_SOURCE=local ...`, `curl /health`, `/openapi.json`. `MODEL_SOURCE=local`.
- **`needs`** : pas d'étape suivante avant validation.

### `.github/workflows/docker-publish.yml` — `Docker Publish`

- Déclencheurs : `workflow_run` `workflows: ["CI"]` `types: [completed]` `branches: [main]`, `workflow_dispatch`.
- `if: github.event_name == 'workflow_dispatch' || github.event.workflow_run.conclusion == 'success'`.
- `permissions: contents: read, packages: write`.
- `publish-ghcr` `environment: production`. `docker/login-action` registry `ghcr.io` `username=github.actor` `password=secrets.GITHUB_TOKEN`. `docker/metadata-action`. `docker/build-push-action` `push: true`. `tags latest` + `type=sha,prefix=sha-`. `ghcr.io/${{ github.repository }}`. `provenance`/`sbom`. Checkout commit validé `workflow_run.head_sha`.
- `deploy` `needs: publish-ghcr`. `if: success() && vars.DEPLOY_ENABLED == 'true'`. `environment: production`. `packages: read`. `scripts/deploy_ghcr.sh`. **No deployment unless `publish-ghcr` succeeds. No model published on failed tests.**
- `GITHUB_TOKEN` automatique. Pas de `gh` CLI requis pour le workflow. `gh auth` local optionnel. (Local `gh` peut ne pas être installé.)

## Corriger `Ruff + package sanity` (exit 1)

Cause fréquente identifiée : **conflit `numpy`.** Originalement `requirements.txt` `numpy` + `requirements-api.txt` `numpy==2.5.4`, et **`numpy==2.5.4` n'a pas de wheel Python 3.11**. Réconcilié : **`numpy==2.4.6`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `PyYAML`, `mlflow==3.18.0`, `mlflow-skinny==3.18.0`, `evidently==0.7.23`, `dvc==3.67.1`.** `requirements.txt` et `requirements-api.txt` cohérents. Une seule pin `numpy==2.4.6`. `mlflow==3.18.0` + `mlflow-skinny==3.18.0` même version. Pas de `pandas==3.1.0` vs `pandas==2.3.3`. Pas de `pydantic==2.14.1` vs `2.14.4`. Environnement **isolé `.venv`**. Localement `.venv/bin/python -m pip check`. CI `python -m pip check`.

Ruff local : `ruff check src tests scripts`, `ruff format --check src tests scripts`. `make lint`, `make format`. `make check`. Ruff `E,F,I,UP`, `line-length=100`, `py311`. 

**`Node.js 20 is deprecated... forced to run on Node.js 24`** pour `actions/checkout@v4`, `actions/setup-python@v5`, etc. Avertissement non bloquant. Passer aux majeurs `@v5`/`@v6` quand vérifié. **`docker` daemon local requis pour `make docker-*`, pas pour `docker compose config`.**

## Vérifier en local

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-api.txt
python -m pip check
ruff check src tests scripts
ruff format --check src tests scripts
PYTHONPATH=src python -m pytest tests/unit -v
```

## Secrets GitHub

- `GITHUB_TOKEN` (auto) `packages: write` `contents: read`.
- **Aucun `.env` commité.** `.env.example`. `.gitignore`. `.dockerignore`.
- `API_KEY`, `MLFLOW_*`, `MODEL_*`, `MONITORING_*` runtime.
- **`DEPLOY_ENABLED`** (variable `production`), **`DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY`, `DEPLOY_PATH`, `DEPLOY_MODEL_SOURCE`** (secrets/vars `production`). Jamais écrit dans le code. `scripts/deploy_ghcr.sh` `mktemp`, `chmod 600`, `trap`, `--password-stdin`, `BatchMode`, **aucun secret loggé**.
- MLflow/DVC artefacts `mlflow.db`, `mlruns`, `mlartifacts`, `mlflow-data`, `.dvc-storage` git/docker-ignorés.

## GHCR

`docker pull ghcr.io/<owner>/<repo>:latest`. `docker login ghcr.io -u USER --password-stdin` (PAT `read:packages`). Voir `docs/deployment.md`.

## Publication légère / déploiement

`render.yaml` blueprint Render `runtime: docker`, `plan: free`, `healthCheckPath: /health`, `API_KEY sync:false`, `MODEL_SOURCE=local`, `preDeployCommand dvc pull`. **Non vérifié ici.** `docs/deployment.md`. **Docker daemon** requis pour construire. **Pas de public URL vérifiée** sans compte provider + secrets.

## Node 20

`actions/checkout@v4`, `actions/setup-python@v5`. `Node.js 20 deprecated forced Node 24`. Non bloquant. Préférer versions `@v5`+ vérifiées.
