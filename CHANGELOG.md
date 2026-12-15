# Changelog

Toutes les évolutions notables du projet. Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/),
numérotation [SemVer](https://semver.org/lang/fr/) : MAJEUR (changement incompatible de l'API), MINEUR (ajout compatible),
CORRECTIF (correction).

Les modèles ont leur propre version, indiquée dans chaque prédiction (`model_version`) et dans `GET /v1/version`.

## [2.2.0] - 2026-12-15

### Ajouté
- Séparation utilisateur / administrateur. Les routes de suivi passent sous `/v1/admin/...` et exigent l'en-tête
  `X-Admin-Token` (401 s'il manque, 403 s'il est faux, comparaison en temps constant). Sans `ADMIN_TOKEN`, l'espace
  admin est ouvert en local (développement) et désactivé en ligne (503).
- Interface : deux sections dans le menu, « Application » (public) et « Administration » (connexion par jeton, puis
  Dashboard). Le Dashboard n'est plus accessible aux visiteurs : il affiche les questions posées par les utilisateurs.
- `GET /v1/admin-mode`, `GET /v1/admin/check`, jeton généré par Render (`render.yaml`).

### Modifié
- `/v1/stats`, `/v1/analysis/errors` et `/v1/experiments` deviennent `/v1/admin/stats`, `/v1/admin/analysis/errors`
  et `/v1/admin/experiments`. C'est un changement incompatible : il est fait en version mineure parce que ces routes
  ont été publiées le jour même, sans client externe.

## [2.1.0] - 2026-12-15

### Ajouté
- API versionnée : toutes les routes sous `/v1`, en-tête `X-API-Version` sur chaque réponse.
- `GET /v1/version` : version de l'API, et pour chaque modèle sa version, sa date d'entraînement, l'empreinte des
  données, le commit et les versions des bibliothèques.
- Journal des prédictions (SQLite), `POST /v1/feedback` (retour utile / pas utile) et `GET /v1/stats`
  (volume, latence p50/p95, dérive des tags, satisfaction).
- `GET /v1/analysis/errors` : confusions entre tags et exemples ratés du jeu de test.
- Suivi d'expériences MLflow (`training/experiments.py`, 9 configurations) et `GET /v1/experiments`.
- Troisième modèle : ensemble TF-IDF + BERT (`training/tune_ensemble.py`, poids et seuil choisis sur la validation).
- Page Dashboard : usage en direct, dérive, analyse d'erreurs, expériences, versions.
- Pouces sous chaque prédiction, thème sombre, mise en page mobile.
- `start_local.sh` / `start_local.ps1` : lancement local avec BERT et l'ensemble.
- Releases GitHub automatiques à chaque tag `v*`.

### Modifié
- Modèle TF-IDF 1.1.0 : mêmes hyperparamètres, métadonnées de version enrichies.

### Compatibilité
- Les anciennes routes sans préfixe (`/predict`, `/models`...) répondent toujours, mais ne figurent plus dans la
  documentation. Elles seront retirées dans la version 3.0.0.

## [2.0.0] - 2026-12-15

### Ajouté
- Interface en quatre pages : suggestion, fichier CSV, modèles et métriques, API.
- Comparaison des modèles côte à côte, explication mot par mot des tags du TF-IDF.
- Routes `/models/{name}`, `/metrics`, `/tags`, `/examples`, `/predict/compare`.
- Évaluation d'un fichier CSV quand il contient les vrais tags.

### Modifié
- `POST /predict` renvoie aussi le seuil et la latence.

## [1.0.0] - 2026-12-14

### Ajouté
- API FastAPI (`/health`, `/models`, `/predict`, `/predict/batch`) et interface Streamlit.
- Modèle TF-IDF + LinearSVC 1.0.0 (joblib) et BERT fine-tuné 1.0.0 (Hub Hugging Face).
- Image Docker (nginx + FastAPI + Streamlit), déploiement sur Render, tests GitHub Actions.
