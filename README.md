# Stack Overflow Tag Suggester

**Démo en ligne : https://stackoverflow-tag-suggester.onrender.com** (API : `/api/docs`). Le service gratuit se met en veille : la première visite peut prendre environ une minute.

Application qui propose les tags d'une question Stack Overflow à partir de son titre (classification multi-labels sur les 50 tags les plus fréquents).

Deux modèles au choix, issus du notebook `notebooks/Suggestion_tags_TFIDF_vs_BERT.ipynb` :

| Modèle | F1 micro (test) | Recall@3 | Taille |
|---|---|---|---|
| TF-IDF + LinearSVC | 0,594 | 0,723 | 8 Mo |
| BERT fine-tuné (`bert-base-uncased`) | 0,575 | 0,706 | 438 Mo |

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
        ┌────────┴────────┐
   TF-IDF (joblib)   BERT (checkpoint du Hub)
```

Les trois services tournent dans un seul conteneur Docker, lancé par `start.sh`. nginx expose un seul port public : l'interface à la racine et l'API sous `/api`.

## 1. Sauvegarde des modèles

- **TF-IDF + LinearSVC (scikit-learn)** : le vectoriseur, le classifieur, le seuil de décision et la liste des tags sont sauvegardés ensemble avec `joblib` (`training/train_tfidf.py`). Le fichier n'est pas versionné : il est recréé en quelques secondes pendant la construction de l'image Docker, ce qui garantit qu'il est compatible avec la version de scikit-learn installée.
- **BERT (deep learning)** : on sauvegarde un **checkpoint**. Pendant l'entraînement, le notebook garde les poids de la meilleure epoch (F1 de validation), puis `save_pretrained` écrit le checkpoint : poids (`model.safetensors`), configuration, tokeniseur, et `inference_config.json` (seuil, longueur maximale, liste des tags dans l'ordre des sorties). Ce checkpoint est publié sur le Hub Hugging Face avec `training/export_bert_to_hub.py`, parce qu'il est trop lourd pour GitHub : **https://huggingface.co/redouanend/bert-stackoverflow-tags**.

## 2. API (FastAPI)

Documentation interactive : `/api/docs` sur le site déployé, `http://localhost:8000/docs` en local.

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | Vérifie que l'API répond |
| GET | `/models` | Modèles disponibles, état de chargement et métriques principales |
| GET | `/models/{name}` | Fiche complète d'un modèle : description, seuil, métriques, F1 par tag |
| GET | `/metrics` | Comparaison des modèles (et de la baseline) sur le même jeu de test |
| GET | `/tags` | Les 50 tags que les modèles savent proposer |
| GET | `/examples` | Questions du jeu de test avec leurs vrais tags |
| POST | `/predict` | Une question → tags proposés, scores, seuil, latence ; avec `"explain": true`, les mots qui justifient chaque tag (TF-IDF) |
| POST | `/predict/compare` | La même question envoyée à tous les modèles disponibles, avec les tags communs |
| POST | `/predict/batch` | Fichier CSV avec une colonne `title` → même CSV avec une colonne `predicted_tags` |

```bash
# Une question
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"question": "LINQ query to group by and sum in C#", "model": "tfidf", "k_max": 3}'
# {"question": "...", "model": "tfidf", "tags": ["c#", "linq"], "scores": {"c#": 1.48, ...}, "threshold": 0.075, "latency_ms": 5.7}

# Un fichier
curl -X POST "http://localhost:8000/predict/batch?model=tfidf&k_max=3" -F "file=@questions.csv" -o predictions.csv
```

Limites du batch : 5 Mo et 5 000 lignes par fichier. Pour le TF-IDF, les scores sont des marges du SVM ; pour BERT, des probabilités.

## 3. Interface (Streamlit)

L'interface n'appelle que l'API. Quatre pages :

- **Suggérer des tags** : choix du modèle (TF-IDF, BERT ou les deux en comparaison), questions du jeu de test en un clic (les tags proposés sont alors colorés juste / en trop / manqué), graphique des 5 meilleurs candidats avec la ligne du seuil, explication mot par mot (mots surlignés dans le titre), historique de la session.
- **Fichier CSV** : envoi d'un fichier ou de l'exemple, prédiction, filtres, graphique des tags les plus proposés, téléchargement. Si le fichier a une colonne `tags`, l'application calcule le F1 micro, la précision et le rappel.
- **Modèles et métriques** : fiches des deux modèles, toutes les métriques côte à côte avec la baseline, complémentarité des deux modèles, F1 par tag, justification du choix de déploiement.
- **API** : schéma de l'architecture, liste des routes, requêtes à essayer en direct avec l'équivalent `curl`.

Les métriques du TF-IDF sont recalculées à chaque build par `training/train_tfidf.py` ; celles de BERT viennent du notebook (`app/model_cards.json`).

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

### En ligne, sur Render

Le service est décrit dans `render.yaml` (service web Docker, offre gratuite). Render est connecté au dépôt GitHub et reconstruit l'image à chaque `git push` sur `main` ; le workflow GitHub Actions `tests.yml` lance les tests à chaque push.

Limites de l'offre gratuite de Render :
- **512 Mo de RAM** : seul le modèle TF-IDF est actif en ligne. BERT (440 Mo de poids, plus PyTorch) ne tient pas en mémoire ; il reste utilisable en local avec Docker, ou en ligne sur une offre d'au moins 2 Go de RAM en renseignant `BERT_MODEL_ID`.
- **Mise en veille** après 15 minutes sans visite : la première visite suivante prend environ une minute.

Pourquoi pas Hugging Face Spaces : les Spaces Docker et Gradio demandent désormais un abonnement payant ; seuls les Spaces statiques, sans serveur Python, restent gratuits. Le Dockerfile reste compatible avec un Space Docker (port 7860, utilisateur 1000) si l'abonnement est disponible.

## Structure du dépôt

```
app/
  preprocessing.py        nettoyage du texte et règle de décision (identiques au notebook)
  models.py               chargement des modèles TF-IDF et BERT, prédiction
  api.py                  API FastAPI
  model_cards.json        description des modèles, métriques de BERT et analyse croisée du notebook
ui/
  streamlit_app.py        point d'entrée et navigation
  lib.py                  appels à l'API, style et composants partagés
  views/                  les quatre pages
training/
  train_tfidf.py          entraînement et sauvegarde du modèle TF-IDF
  export_bert_to_hub.py   publication du checkpoint BERT sur le Hub (à lancer dans Colab)
deploy/nginx.conf         reverse proxy (un seul port pour l'API et l'interface)
data/stackoverflow_posts.csv
notebooks/                notebook d'expérimentation (les deux approches)
tests/test_api.py         tests de l'API
Dockerfile, start.sh      image Docker et lancement des trois services
.github/workflows/        tests automatiques à chaque push
render.yaml               configuration du déploiement sur Render
```
