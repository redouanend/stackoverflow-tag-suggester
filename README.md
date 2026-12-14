---
title: Stack Overflow Tag Suggester
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Stack Overflow Tag Suggester

Application qui propose les tags d'une question Stack Overflow à partir de son titre (classification multi-labels sur les 50 tags les plus fréquents).

Deux modèles au choix, issus du notebook `notebooks/Suggestion_tags_TFIDF_vs_BERT.ipynb` :

| Modèle | F1 micro (test) | Recall@3 | Taille |
|---|---|---|---|
| TF-IDF + LinearSVC | 0,594 | 0,723 | 8 Mo |
| BERT fine-tuné (`bert-base-uncased`) | 0,575 | 0,706 | 438 Mo |

## Architecture

```
                    port 7860 (seul port exposé par Hugging Face Spaces)
                              │
                           nginx
                 ┌────────────┴────────────┐
              /api/...                     /
                 │                         │
        FastAPI (port 8000)  ◄──────  Streamlit (port 8501)
                 │              appels HTTP
        ┌────────┴────────┐
   TF-IDF (joblib)   BERT (checkpoint du Hub)
```

Les trois services tournent dans un seul conteneur Docker, lancé par `start.sh`.

## 1. Sauvegarde des modèles

- **TF-IDF + LinearSVC (scikit-learn)** : le vectoriseur, le classifieur, le seuil de décision et la liste des tags sont sauvegardés ensemble avec `joblib` (`training/train_tfidf.py`). Le fichier n'est pas versionné : il est recréé en quelques secondes pendant la construction de l'image Docker, ce qui garantit qu'il est compatible avec la version de scikit-learn installée.
- **BERT (deep learning)** : on sauvegarde un **checkpoint**. Pendant l'entraînement, le notebook garde les poids de la meilleure epoch (F1 de validation), puis `save_pretrained` écrit le checkpoint : poids (`model.safetensors`), configuration, tokeniseur, et `inference_config.json` (seuil, longueur maximale, liste des tags dans l'ordre des sorties). Ce checkpoint est publié sur un dépôt de modèle du Hub Hugging Face avec `training/export_bert_to_hub.py`, parce qu'il est trop lourd pour GitHub.

## 2. API (FastAPI)

Documentation interactive : `/api/docs` sur le Space, `http://localhost:8000/docs` en local.

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | Vérifie que l'API répond |
| GET | `/models` | Modèles disponibles et état de chargement |
| POST | `/predict` | Une question → tags proposés et scores |
| POST | `/predict/batch` | Fichier CSV avec une colonne `title` → même CSV avec une colonne `predicted_tags` |

```bash
# Une question
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"question": "LINQ query to group by and sum in C#", "model": "tfidf", "k_max": 3}'
# {"question": "...", "model": "tfidf", "tags": ["c#", "linq", ".net"], "scores": {"c#": 1.8975, ...}}

# Un fichier
curl -X POST "http://localhost:8000/predict/batch?model=tfidf&k_max=3" -F "file=@questions.csv" -o predictions.csv
```

Limites du batch : 5 Mo et 5 000 lignes par fichier. Pour le TF-IDF, les scores sont des marges du SVM ; pour BERT, des probabilités.

## 3. Interface (Streamlit)

Deux onglets : une question (tags proposés et graphique des 5 meilleurs candidats) et un fichier CSV (aperçu, prédiction, téléchargement du résultat). Le choix du modèle et du nombre maximal de tags se fait dans la barre latérale.

## 4. Déploiement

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

### Avec Docker

```bash
docker build -t tag-suggester .
docker run -p 7860:7860 -e BERT_MODEL_ID=redouanend/bert-stackoverflow-tags tag-suggester
# Interface : http://localhost:7860   API : http://localhost:7860/api/docs
```

### Sur Hugging Face Spaces, depuis GitHub

1. Publier le checkpoint BERT : à la fin du notebook dans Colab, exécuter `training/export_bert_to_hub.py`.
2. Créer un Space de type **Docker** (vide) sur huggingface.co.
3. Dans les paramètres du Space, ajouter la variable `BERT_MODEL_ID` = `redouanend/bert-stackoverflow-tags`.
4. Dans le dépôt GitHub (Settings → Secrets and variables → Actions) :
   - secret `HF_TOKEN` : un token Hugging Face avec droit d'écriture ;
   - variables `HF_USERNAME` et `HF_SPACE` : ton nom d'utilisateur et le nom du Space.
5. À chaque `git push` sur `main`, le workflow `.github/workflows/deploy.yml` lance les tests, puis pousse le code vers le Space, qui reconstruit l'image Docker.

## Structure du dépôt

```
app/
  preprocessing.py        nettoyage du texte et règle de décision (identiques au notebook)
  models.py               chargement des modèles TF-IDF et BERT, prédiction
  api.py                  API FastAPI
ui/streamlit_app.py       interface Streamlit
training/
  train_tfidf.py          entraînement et sauvegarde du modèle TF-IDF
  export_bert_to_hub.py   publication du checkpoint BERT sur le Hub (à lancer dans Colab)
deploy/nginx.conf         reverse proxy (un seul port pour l'API et l'interface)
data/stackoverflow_posts.csv
notebooks/                notebook d'expérimentation (les deux approches)
tests/test_api.py         tests de l'API
Dockerfile, start.sh      image Docker et lancement des trois services
.github/workflows/        tests et déploiement automatique sur le Space
```
