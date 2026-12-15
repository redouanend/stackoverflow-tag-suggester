# Lance l'application complète en local avec Docker (Windows PowerShell), BERT et l'ensemble activés.
# Prérequis : Docker Desktop démarré, environ 3 Go de RAM libres.
# Usage : .\start_local.ps1            puis ouvrir http://localhost:7860
$ErrorActionPreference = "Stop"
$Image = "tag-suggester"
$Bert = if ($env:BERT_MODEL_ID) { $env:BERT_MODEL_ID } else { "redouanend/bert-stackoverflow-tags" }

$Commit = (git rev-parse --short HEAD 2>$null); if (-not $Commit) { $Commit = "unknown" }
docker build -t $Image --build-arg GIT_COMMIT=$Commit .
Write-Host "Démarrage : interface http://localhost:7860, API http://localhost:7860/api/docs"
docker run --rm -p 7860:7860 `
  -e BERT_MODEL_ID=$Bert `
  -v tag-suggester-hf:/home/user/.cache/huggingface `
  -v tag-suggester-data:/home/user/data `
  -e PREDICTION_DB=/home/user/data/predictions.db `
  $Image
