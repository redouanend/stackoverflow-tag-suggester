# Stack Overflow Tag Suggester

**Démo en ligne : https://stackoverflow-tag-suggester.onrender.com** (API : `/api/docs`). Le service gratuit se met en veille : la première visite peut prendre environ une minute.

Application qui propose les tags d'une question Stack Overflow à partir de son titre (classification multi-labels sur les 50 tags les plus fréquents).

Trois modèles, issus du notebook `notebooks/Suggestion_tags_TFIDF_vs_BERT.ipynb`, évalués sur le même jeu de test (578 questions) :

| Modèle | Version | F1 micro | F1 macro | Recall@3 | Taille | En ligne |
|---|---|---|---|---|---|---|
| TF-IDF + LinearSVC | 1.1.0 | 0,594 | 0,550 | 0,723 | 8 Mo | oui |
| BERT fine-tuné (`bert-base-uncased`) | 1.0.0 | 0,575 | 0,529 | 0,706 | 438 Mo | local |
| Ensemble TF-IDF + BERT | 1.0.0 | 0,594 | **0,575** | **0,738** | 446 Mo | local |

Versions de l'application : voir le [CHANGELOG](CHANGELOG.md) et les [releases](https://github.com/redouanend/stackoverflow-tag-suggester/releases).

## Architecture

```
          port exposé ($PORT sur Render, 7860 par défaut)
                              │
                           nginx
                 ┌────────────┴────────────┐
              /api/...                     /
                 │                         │
        FastAPI (port 8000)  ◄──────  Streamlit (port 8501)
                 │              appels HTTP
        ┌────────┼─────────────────┐
   TF-IDF (joblib)  BERT (Hub)   SQLite (journal des prédictions, retours)
```

Les trois services tournent dans un seul conteneur Docker, lancé par `start.sh`. nginx expose un seul port public : l'interface à la racine et l'API sous `/api`.

## 1. Sauvegarde des modèles

- **TF-IDF + LinearSVC (scikit-learn)** : le vectoriseur, le classifieur, le seuil de décision et la liste des tags sont sauvegardés ensemble avec `joblib` (`training/train_tfidf.py`). Le fichier n'est pas versionné : il est recréé en quelques secondes pendant la construction de l'image Docker, ce qui garantit qu'il est compatible avec la version de scikit-learn installée.
- **BERT (deep learning)** : on sauvegarde un **checkpoint**. Pendant l'entraînement, le notebook garde les poids de la meilleure epoch (F1 de validation), puis `save_pretrained` écrit le checkpoint : poids (`model.safetensors`), configuration, tokeniseur, et `inference_config.json` (seuil, longueur maximale, liste des tags dans l'ordre des sorties). Ce checkpoint est publié sur le Hub Hugging Face avec `training/export_bert_to_hub.py`, parce qu'il est trop lourd pour GitHub : **https://huggingface.co/redouanend/bert-stackoverflow-tags**.

## 2. API (FastAPI)

Documentation interactive : `/api/docs` sur le site déployé, `http://localhost:8000/docs` en local.

**Versioning** : toutes les routes sont sous `/v1` ; chaque réponse porte l'en-tête `X-API-Version` et chaque prédiction la version du modèle (`model_version`). Les anciennes routes sans préfixe répondent encore pour ne pas casser les clients (retrait prévu en 3.0.0).

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/v1/health` | Vérifie que l'API répond |
| GET | `/v1/version` | Version de l'API ; pour chaque modèle : version, date d'entraînement, empreinte des données, commit, bibliothèques |
| GET | `/v1/models` | Modèles disponibles, état, version, métriques principales |
| GET | `/v1/models/{name}` | Fiche d'un modèle : description, historique des versions, seuil, métriques, F1 par tag |
| GET | `/v1/metrics` | Comparaison des modèles (et de la baseline) sur le même jeu de test |
| GET | `/v1/tags`, `/v1/examples` | Les 50 tags ; questions du test avec leurs vrais tags |
| POST | `/v1/predict` | Une question : tags, scores, seuil, latence, version ; `"explain": true` donne les mots qui justifient chaque tag |
| POST | `/v1/predict/compare` | La même question envoyée à tous les modèles disponibles |
| POST | `/v1/predict/batch` | Fichier CSV avec une colonne `title` → même CSV avec une colonne `predicted_tags` |
| POST | `/v1/feedback` | Retour utilisateur (utile / pas utile) sur une prédiction |
| GET | `/v1/admin/stats` | **Admin** : volume, latence p50/p95, dérive des tags, satisfaction, dernières questions |
| GET | `/v1/admin/analysis/errors` | **Admin** : analyse d'erreurs sur le test (confusions, exemples ratés, détail par tag) |
| GET | `/v1/admin/experiments` | **Admin** : runs MLflow, configuration déployée |

```bash
# Une question (-i pour voir l'en-tête X-API-Version)
curl -i -X POST http://localhost:8000/v1/predict -H "Content-Type: application/json" \
     -d '{"question": "LINQ query to group by and sum in C#", "model": "tfidf", "k_max": 3}'
# {"prediction_id": 1, "model_version": "1.1.0", "tags": ["c#", "linq"], "scores": {...}, "threshold": 0.075, ...}

# Un fichier
curl -X POST "http://localhost:8000/v1/predict/batch?model=tfidf&k_max=3" -F "file=@questions.csv" -o predictions.csv
```

**Utilisateur et administrateur** : les routes `/v1/admin/...` exigent l'en-tête `X-Admin-Token`, comparé à la variable `ADMIN_TOKEN` (401 s'il manque, 403 s'il est faux). Le journal contient les questions des utilisateurs, il ne doit pas être public. Sans `ADMIN_TOKEN`, l'espace admin est ouvert en local et désactivé en ligne. Sur Render, `render.yaml` fait générer le jeton ; son propriétaire le lit dans *Environment*.

```bash
curl -H "X-Admin-Token: $ADMIN_TOKEN" https://stackoverflow-tag-suggester.onrender.com/api/v1/admin/stats
```

Limites du batch : 5 Mo et 5 000 lignes par fichier. Codes d'erreur : 422 (entrée invalide), 400 (CSV illisible ou sans `title`), 401 / 403 (jeton admin manquant ou faux), 404, 413 (trop gros), 503 (modèle ou espace admin indisponible).

## 3. Interface (Streamlit)

L'interface n'appelle que l'API. Le menu a deux sections : **Application** (public) et **Administration** (connexion par jeton, puis Dashboard). Thème clair ou sombre (menu en haut à droite), utilisable sur téléphone :

- **Suggérer des tags** : choix du modèle (TF-IDF, BERT, ensemble, ou comparaison), questions du jeu de test en un clic (tags colorés juste / en trop / manqué), graphique des 5 meilleurs candidats avec le seuil, explication mot par mot, pouces pour donner son avis, historique de la session.
- **Fichier CSV** : envoi d'un fichier ou de l'exemple, prédiction, filtres, graphique des tags proposés, téléchargement. Avec une colonne `tags`, l'application calcule le F1 micro, la précision et le rappel.
- **Dashboard** (admin) : usage en direct (volume, latence p50/p95, routes, satisfaction, dernières prédictions), dérive des tags par rapport à l'entraînement, analyse d'erreurs interactive, expériences MLflow, versions déployées. Un bouton envoie du trafic de démo (marqué comme tel dans le journal).
- **Modèles et métriques** : fiches des trois modèles avec leur historique de versions, toutes les métriques côte à côte, complémentarité, réglage de l'ensemble, F1 par tag, choix du déploiement.
- **API** : architecture, routes, requêtes à essayer en direct avec l'équivalent `curl`.

## 4. Versioning, expériences et ensemble

- **Code** : versions SemVer, [CHANGELOG](CHANGELOG.md), tag git `vX.Y.Z` ; le workflow `release.yml` relance les tests et publie la release GitHub avec les notes du CHANGELOG.
- **Modèles** : `training/train_tfidf.py` écrit dans `metadata.json` la version du modèle, la date, l'empreinte SHA-256 des données, le commit et les versions de Python et scikit-learn. BERT est versionné sur le Hub ; `BERT_REVISION` épingle un commit précis du dépôt. Historique des versions dans `app/model_cards.json`.
- **Expériences** : `training/experiments.py` rejoue 9 configurations (features, classifieurs, C, pondération) et les enregistre dans MLflow ; la configuration déployée est la meilleure sur la validation.
  ```bash
  pip install -r requirements-train.txt
  python training/experiments.py
  mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
  ```
- **Ensemble** : `training/tune_ensemble.py` (exécuté sur Colab, BERT n'étant pas accessible partout) calibre les marges du SVM (Platt), cherche le poids w de `w * p_tfidf + (1 - w) * p_bert` et le seuil sur la validation, puis mesure le test. Résultat versionné dans `app/ensemble_config.json` : w = 0,8 ; même F1 micro que le TF-IDF, F1 macro +0,026, au moins un bon tag sur 73,2 % des questions (71,3 % pour le TF-IDF seul).

## 5. Déploiement

### En local

```bash
pip install -r requirements-dev.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # seulement pour BERT
python training/train_tfidf.py                                       # crée models/tfidf/
uvicorn app.api:app --port 8000                                      # terminal 1
streamlit run ui/streamlit_app.py                                    # terminal 2 → http://localhost:8501
pytest -q                                                            # tests de l'API
```

Pour activer BERT en local : `export BERT_MODEL_ID=redouanend/bert-stackoverflow-tags` (ou le chemin d'un dossier de checkpoint) avant de lancer l'API.

### Avec Docker, avec BERT et l'ensemble (recommandé pour la démo complète)

```bash
./start_local.sh          # Linux / macOS
.\start_local.ps1         # Windows PowerShell
# Interface : http://localhost:7860   API : http://localhost:7860/api/docs
```

Le script construit l'image, active BERT et l'ensemble, garde le modèle téléchargé et le journal des prédictions dans des volumes Docker. Il faut Docker démarré et environ 3 Go de RAM libres.

### En ligne, sur Render

Le service est décrit dans `render.yaml` (service web Docker, offre gratuite). Render est connecté au dépôt GitHub et reconstruit l'image à chaque `git push` sur `main` ; le workflow GitHub Actions `tests.yml` lance les tests à chaque push.

Limites de l'offre gratuite de Render :
- **512 Mo de RAM** : seul le modèle TF-IDF est actif en ligne (BERT et l'ensemble s'activent en local). BERT (440 Mo de poids, plus PyTorch) ne tient pas en mémoire ; il reste utilisable en local avec Docker, ou en ligne sur une offre d'au moins 2 Go de RAM en renseignant `BERT_MODEL_ID`.
- **Mise en veille** après 15 minutes sans visite : la première visite suivante prend environ une minute.
- **Disque non persistant** : le journal des prédictions (dashboard) repart de zéro après une mise en veille ou un redéploiement. `PREDICTION_DB` permet de le placer sur un disque persistant.

Pourquoi pas Hugging Face Spaces : les Spaces Docker et Gradio demandent désormais un abonnement payant ; seuls les Spaces statiques, sans serveur Python, restent gratuits. Le Dockerfile reste compatible avec un Space Docker (port 7860, utilisateur 1000) si l'abonnement est disponible.

## Structure du dépôt

```
app/
  preprocessing.py        nettoyage du texte et règle de décision (identiques au notebook)
  models.py               chargement des modèles (TF-IDF, BERT, ensemble), versions, prédiction
  api.py                  API FastAPI versionnée (/v1)
  tracking.py             journal SQLite des prédictions et retours, statistiques
  analysis.py             analyse d'erreurs sur le jeu de test
  model_cards.json        description et historique des modèles, métriques de BERT et de l'ensemble
  ensemble_config.json    poids, calibration et seuil de l'ensemble
  experiments.json        résumé des runs MLflow
ui/
  streamlit_app.py        point d'entrée, navigation
  lib.py                  appels à l'API, thèmes, composants partagés
  views/                  les pages (dont admin_login.py et dashboard.py, réservés à l'admin)
training/
  train_tfidf.py          entraînement, versioning et sauvegarde du TF-IDF (--mlflow pour l'enregistrer)
  experiments.py          comparaison de 9 configurations dans MLflow
  tune_ensemble.py        réglage de l'ensemble TF-IDF + BERT
  export_bert_to_hub.py   publication du checkpoint BERT sur le Hub (à lancer dans Colab)
deploy/nginx.conf         reverse proxy (un seul port pour l'API et l'interface)
data/stackoverflow_posts.csv
notebooks/                notebook d'expérimentation (les deux approches)
tests/                    27 tests de l'API (pytest), dont le contrôle d'accès admin
Dockerfile, start.sh      image Docker et lancement des trois services
start_local.sh/.ps1       lancement local complet avec BERT
.github/workflows/        tests à chaque push, release à chaque tag
render.yaml               configuration du déploiement sur Render
CHANGELOG.md              historique des versions
```
