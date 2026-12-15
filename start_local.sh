#!/usr/bin/env bash
# Lance l'application complète en local avec Docker, BERT et l'ensemble activés.
# Prérequis : Docker Desktop (ou Docker Engine) démarré, environ 3 Go de RAM libres.
# Usage : ./start_local.sh            puis ouvrir http://localhost:7860
set -euo pipefail
IMAGE=tag-suggester
BERT=${BERT_MODEL_ID:-redouanend/bert-stackoverflow-tags}

docker build -t "$IMAGE" --build-arg GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" .
echo "Démarrage : interface http://localhost:7860, API http://localhost:7860/api/docs"
echo "Le premier appel à BERT télécharge le modèle (environ 440 Mo), il est ensuite gardé dans un volume Docker."
docker run --rm -p 7860:7860 \
  -e BERT_MODEL_ID="$BERT" \
  -v tag-suggester-hf:/home/user/.cache/huggingface \
  -v tag-suggester-data:/home/user/data \
  -e PREDICTION_DB=/home/user/data/predictions.db \
  "$IMAGE"
