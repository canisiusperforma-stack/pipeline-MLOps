#!/usr/bin/env bash
# Déploie une image GHCR validée sur un hôte cible via SSH + docker compose.
# Aucun secret n'est écrit dans le dépôt : DEPLOY_HOST/DEPLOY_USER/DEPLOY_SSH_KEY
# viennent de secrets du GitHub Environment `production`. Pas de cloud payant.
set -euo pipefail

: "${IMAGE_REF:?IMAGE_REF requis}"
: "${DEPLOY_HOST:?DEPLOY_HOST requis (secret DEPLOY_HOST)}"
: "${DEPLOY_USER:?DEPLOY_USER requis (secret DEPLOY_USER)}"
: "${DEPLOY_SSH_KEY:?DEPLOY_SSH_KEY requis (secret DEPLOY_SSH_KEY)}"
DEPLOY_PATH="${DEPLOY_PATH:-/opt/customer-churn}"
DEPLOY_MODEL_SOURCE="${DEPLOY_MODEL_SOURCE:-mlflow}"

KEY_FILE="$(mktemp)"
trap 'rm -f "${KEY_FILE}"' EXIT
printf '%s\n' "${DEPLOY_SSH_KEY}" >"${KEY_FILE}"
chmod 600 "${KEY_FILE}"

SSH_OPTS=(-i "${KEY_FILE}" -o StrictHostKeyChecking=accept-new -o BatchMode=yes)

# Connexion SSH au hôte cible.
ssh "${SSH_OPTS[@]}" "${DEPLOY_USER}@${DEPLOY_HOST}" bash -s <<REMOTE
set -euo pipefail
mkdir -p '${DEPLOY_PATH}'
cd '${DEPLOY_PATH}'
# Connexion GHCR sur l'hôte cible (token transmis par stdin, jamais écrit sur disque).
if [ -n "\${GITHUB_TOKEN:-}" ]; then
  printf '%s' "\${GITHUB_TOKEN}" | docker login ghcr.io -u '${DEPLOY_USER}' --password-stdin || true
fi
export IMAGE_REF='${IMAGE_REF}'
export MODEL_SOURCE='${DEPLOY_MODEL_SOURCE}'
docker pull '${IMAGE_REF}'
docker compose pull mlflow || true
docker compose up -d --no-build
docker compose ps
REMOTE

echo "Déployé ${IMAGE_REF} sur ${DEPLOY_USER}@${DEPLOY_HOST}:${DEPLOY_PATH}"
