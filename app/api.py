"""API FastAPI de suggestion de tags Stack Overflow.

Lancement : uvicorn app.api:app --port 8000
Documentation interactive : http://localhost:8000/docs

Deux espaces :
- routes publiques (/v1/...) : prédiction, modèles, métriques, retours utilisateurs ;
- routes d'administration (/v1/admin/...) : journal d'usage, analyse d'erreurs, expériences. Elles demandent
  l'en-tête X-Admin-Token, comparé à la variable d'environnement ADMIN_TOKEN. Le journal contient les questions
  des utilisateurs : il ne doit pas être visible par tout le monde.

Versioning : toutes les routes sont servies sous /v1. Les anciennes routes sans préfixe restent disponibles
(cachées de la documentation) pour ne pas casser les clients existants. Chaque réponse porte l'en-tête
X-API-Version, et les réponses de prédiction donnent la version du modèle utilisé.
"""
import io
import json
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Query, Request, Security, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from app import models
from app.analysis import error_analysis, load_test_predictions
from app.models import ModelUnavailable, Registry, load_cards, load_examples, predict
from app.tracking import Tracker

API_VERSION = "2.2.0"
MAX_FILE_MB = 5
MAX_ROWS = 5000
EXPERIMENTS_PATH = Path(__file__).with_name("experiments.json")

registry = Registry()
tracker = Tracker()
CARDS, EXAMPLES, TEST_PREDS = {}, [], []


def _reload_files():
    """metadata.json et test_predictions.json sont écrits au build : on les relit au démarrage."""
    global CARDS, EXAMPLES, TEST_PREDS
    CARDS, EXAMPLES = load_cards(), load_examples()
    TEST_PREDS = load_test_predictions(models.TFIDF_PATH.with_name("test_predictions.json"))


_reload_files()


def _preload_bert():
    try:
        registry.get("bert")
    except ModelUnavailable:
        pass  # l'erreur reste visible dans /v1/models


@asynccontextmanager
async def lifespan(app: FastAPI):
    _reload_files()
    registry.get("tfidf")  # le TF-IDF est léger : on le charge dès le démarrage
    if models.BERT_MODEL_ID:
        # BERT (environ 440 Mo) est téléchargé en arrière-plan pour ne pas bloquer le démarrage
        threading.Thread(target=_preload_bert, daemon=True).start()
    yield


app = FastAPI(
    title="Stack Overflow Tag Suggester",
    description="Propose des tags pour une question Stack Overflow avec trois modèles : TF-IDF + LinearSVC, "
                "BERT fine-tuné, et leur ensemble. Toutes les routes sont versionnées sous /v1.",
    version=API_VERSION,
    openapi_tags=[{"name": "Prédiction"}, {"name": "Modèles"}, {"name": "Suivi"}, {"name": "Service"},
                  {"name": "Admin", "description": "Réservé à l'administrateur : en-tête X-Admin-Token obligatoire"}],
    lifespan=lifespan,
)


@app.middleware("http")
async def version_header(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-API-Version"] = API_VERSION
    return response


ModelName = Literal["tfidf", "bert", "ensemble"]


# ---------- schémas ----------

class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["How to center a div horizontally with CSS?"])
    model: ModelName = "tfidf"
    k_max: int = Field(3, ge=1, le=5, description="Nombre maximal de tags proposés")
    explain: bool = Field(False, description="TF-IDF seulement : renvoie les mots qui justifient chaque tag")
    source: Literal["user", "demo"] = Field("user", description="'demo' pour le trafic généré depuis le dashboard")


class Term(BaseModel):
    term: str
    weight: float


class Prediction(BaseModel):
    prediction_id: int | None = Field(None, description="Identifiant à renvoyer à /v1/feedback")
    question: str
    model: ModelName
    model_version: str
    tags: list[str] = Field(description="Tags proposés (règle : seuil, au moins 1, au plus k_max)")
    scores: dict[str, float] = Field(description="Les 5 meilleurs candidats et leur score")
    threshold: float = Field(description="Seuil de décision du modèle, choisi sur la validation")
    latency_ms: float
    explanations: dict[str, list[Term]] | None = None


class CompareQuestion(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["LINQ query to group by and sum in C#"])
    k_max: int = Field(3, ge=1, le=5)


class Comparison(BaseModel):
    question: str
    results: dict[str, Prediction]
    unavailable: dict[str, str] = Field(description="Modèles non disponibles sur ce serveur et la raison")
    common_tags: list[str]


class Feedback(BaseModel):
    prediction_id: int
    useful: bool = Field(description="true si les tags proposés étaient utiles")


# ---------- outils ----------

def get_tagger(name: str):
    try:
        return registry.get(name)
    except ModelUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))


def run_prediction(tagger, name: str, question: str, k_max: int, explain: bool = False,
                   route: str = "predict", source: str = "user") -> Prediction:
    t0 = time.perf_counter()
    result = predict(tagger, [question], k_max=k_max)[0]
    latency = (time.perf_counter() - t0) * 1000
    explanations = tagger.explain(question, result["tags"]) if explain and hasattr(tagger, "explain") else None
    version = getattr(tagger, "version", "inconnue")
    [pid] = tracker.log(route, name, version, [{"question": question, **result}], latency, source)
    return Prediction(prediction_id=pid, question=question, model=name, model_version=version,
                      tags=result["tags"], scores=result["scores"], threshold=round(float(tagger.threshold), 4),
                      latency_ms=round(latency, 2), explanations=explanations)


def train_freq() -> dict[str, float]:
    meta = models.TFIDF_PATH.with_name("metadata.json")
    return json.loads(meta.read_text()).get("train_tag_freq", {}) if meta.exists() else {}


# ---------- authentification admin ----------

admin_header = APIKeyHeader(name="X-Admin-Token", auto_error=False, description="Jeton d'administration")


def admin_mode() -> str:
    """'token' : jeton exigé ; 'open' : développement local sans jeton ; 'disabled' : en ligne sans jeton configuré."""
    if os.getenv("ADMIN_TOKEN"):
        return "token"
    return "disabled" if os.getenv("RENDER") else "open"


def require_admin(token: str | None = Security(admin_header)):
    mode = admin_mode()
    if mode == "open":
        return
    if mode == "disabled":
        raise HTTPException(503, "Espace admin désactivé : la variable ADMIN_TOKEN n'est pas définie sur ce serveur.")
    if not token:
        raise HTTPException(401, "Jeton d'administration manquant (en-tête X-Admin-Token).",
                            headers={"WWW-Authenticate": "X-Admin-Token"})
    if not secrets.compare_digest(token, os.environ["ADMIN_TOKEN"]):  # comparaison en temps constant
        raise HTTPException(403, "Jeton d'administration invalide.")


v1 = APIRouter()
admin = APIRouter(prefix="/admin", tags=["Admin"], dependencies=[Depends(require_admin)])


# ---------- service ----------

@v1.get("/health", tags=["Service"])
def health():
    return {"status": "ok", "api_version": API_VERSION}


@v1.get("/version", tags=["Service"])
def version():
    """Version de l'API et version, date et provenance (données, commit) de chaque modèle."""
    meta_path = models.TFIDF_PATH.with_name("metadata.json")
    tfidf_meta = json.loads(meta_path.read_text())["version"] if meta_path.exists() else None
    return {
        "api_version": API_VERSION,
        "models": {
            "tfidf": tfidf_meta,
            "bert": {"model_version": CARDS["bert"].get("version"), "hub_repo": models.BERT_MODEL_ID or None,
                     "revision": models.BERT_REVISION or "main", "loaded_version": registry.version("bert")},
            "ensemble": {"loaded_version": registry.version("ensemble")},
        },
    }


# ---------- modèles ----------

@v1.get("/models", tags=["Modèles"])
def list_models():
    """Modèles disponibles, état de chargement, version et métriques principales sur le jeu de test."""
    status = registry.status()
    for name, s in status.items():
        card = CARDS.get(name, {})
        s.update(label=card.get("label"), family=card.get("family"), metrics=card.get("metrics"))
    return status


@v1.get("/models/{name}", tags=["Modèles"])
def model_card(name: ModelName):
    """Fiche complète d'un modèle : description, historique des versions, seuil, métriques, F1 par tag (TF-IDF)."""
    return {**CARDS[name], **registry.status()[name]}


@v1.get("/metrics", tags=["Modèles"])
def metrics():
    """Comparaison des modèles sur le même jeu de test, avec la baseline et l'analyse croisée."""
    return {
        "test_size": CARDS["tfidf"].get("split", {}).get("n_test"),
        "models": {n: {"label": CARDS[n]["label"], **CARDS[n].get("metrics", {})}
                   for n in ("baseline", "tfidf", "bert", "ensemble") if CARDS[n].get("metrics")},
        "comparison": CARDS["comparison"],
    }


@admin.get("/experiments")
def experiments():
    """Résumé des runs MLflow (training/experiments.py) : configurations testées et métriques."""
    if not EXPERIMENTS_PATH.exists():
        raise HTTPException(404, "Aucune expérience enregistrée : lancer training/experiments.py.")
    return json.loads(EXPERIMENTS_PATH.read_text())


@v1.get("/tags", tags=["Modèles"])
def list_tags():
    """Les 50 tags que les modèles savent proposer."""
    return CARDS["tfidf"].get("tags", [])


@v1.get("/examples", tags=["Modèles"])
def examples(n: int = Query(8, ge=1, le=40)):
    """Questions du jeu de test (jamais vues à l'entraînement) avec leurs vrais tags."""
    return EXAMPLES[:n]


@admin.get("/analysis/errors")
def errors(tag: str | None = Query(None, description="Détail pour un tag : précision, rappel, exemples ratés")):
    """Analyse d'erreurs du TF-IDF sur le jeu de test : confusions entre tags, tags manqués ou en trop."""
    if not TEST_PREDS:
        raise HTTPException(404, "Prédictions du test absentes : lancer training/train_tfidf.py.")
    if tag and tag not in CARDS["tfidf"].get("tags", []):
        raise HTTPException(404, f"Tag inconnu : {tag}")
    return error_analysis(TEST_PREDS, tag)


# ---------- prédiction ----------

@v1.post("/predict", response_model=Prediction, response_model_exclude_none=True, tags=["Prédiction"])
def predict_one(q: Question):
    """Une seule question -> tags proposés, scores des 5 meilleurs candidats et, si demandé, explication."""
    return run_prediction(get_tagger(q.model), q.model, q.question, q.k_max, q.explain, source=q.source)


@v1.post("/predict/compare", response_model=Comparison, response_model_exclude_none=True, tags=["Prédiction"])
def predict_compare(q: CompareQuestion):
    """La même question envoyée à tous les modèles disponibles, pour les comparer."""
    results, unavailable = {}, {}
    for name in models.MODEL_NAMES:
        try:
            tagger = registry.get(name)
        except ModelUnavailable as e:
            unavailable[name] = str(e)
            continue
        results[name] = run_prediction(tagger, name, q.question, q.k_max, explain=True, route="compare")
    common = sorted(set.intersection(*(set(r.tags) for r in results.values()))) if results else []
    return Comparison(question=q.question, results=results, unavailable=unavailable, common_tags=common)


@v1.post("/predict/batch", tags=["Prédiction"])
async def predict_batch(
    file: UploadFile = File(..., description="CSV avec une colonne 'title'"),
    model: ModelName = Query("tfidf"),
    k_max: int = Query(3, ge=1, le=5),
):
    """Fichier CSV avec une colonne 'title' -> le même CSV avec une colonne 'predicted_tags'."""
    content = await file.read()
    if len(content) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"Fichier trop volumineux (maximum {MAX_FILE_MB} Mo).")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        raise HTTPException(400, "Impossible de lire le fichier : il doit s'agir d'un CSV.")
    if "title" not in df.columns:
        raise HTTPException(400, f"Colonne 'title' absente. Colonnes trouvées : {list(df.columns)}")
    if len(df) == 0:
        raise HTTPException(400, "Le fichier ne contient aucune ligne.")
    if len(df) > MAX_ROWS:
        raise HTTPException(413, f"Trop de lignes ({len(df)}) : maximum {MAX_ROWS}.")

    tagger = get_tagger(model)
    titles = df["title"].fillna("").astype(str).tolist()
    t0 = time.perf_counter()
    results = predict(tagger, titles, k_max=k_max)
    latency = (time.perf_counter() - t0) * 1000
    df["predicted_tags"] = [";".join(r["tags"]) for r in results]
    empty = df["title"].fillna("").astype(str).str.strip() == ""
    df.loc[empty, "predicted_tags"] = ""
    tracker.log("batch", model, getattr(tagger, "version", "inconnue"),
                [{"question": t, **r} for t, r, e in zip(titles, results, empty) if not e], latency)

    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    filename = f"predictions_{model}.csv"
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ---------- suivi ----------

@v1.post("/feedback", tags=["Suivi"], status_code=201)
def feedback(f: Feedback):
    """Retour de l'utilisateur sur une prédiction (utile ou non)."""
    if not tracker.feedback(f.prediction_id, f.useful):
        raise HTTPException(404, f"Prédiction {f.prediction_id} inconnue.")
    return {"status": "enregistré"}


@admin.get("/stats")
def stats(hours: int = Query(24 * 7, ge=1, le=24 * 90, description="Fenêtre d'analyse en heures")):
    """Statistiques d'usage : volume, latence p50/p95, répartition, dérive, satisfaction, dernières questions."""
    return tracker.stats(train_freq(), hours)


@admin.get("/check")
def admin_check():
    """Vérifie le jeton (utilisé par l'écran de connexion de l'interface)."""
    return {"status": "ok", "mode": admin_mode()}


@v1.get("/admin-mode", tags=["Service"])
def get_admin_mode():
    """'token' (jeton exigé), 'open' (développement local) ou 'disabled' (pas de jeton configuré en ligne)."""
    return {"mode": admin_mode()}


v1.include_router(admin)
app.include_router(v1, prefix="/v1")
# Anciennes routes sans préfixe : gardées pour la compatibilité, masquées dans la documentation
app.include_router(v1, include_in_schema=False)
