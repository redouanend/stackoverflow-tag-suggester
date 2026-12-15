"""API FastAPI de suggestion de tags Stack Overflow.

Lancement : uvicorn app.api:app --port 8000
Documentation interactive : http://localhost:8000/docs
"""
import io
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import models
from app.models import ModelUnavailable, Registry, load_cards, load_examples, predict

MAX_FILE_MB = 5
MAX_ROWS = 5000

registry = Registry()
CARDS = load_cards()
EXAMPLES = load_examples()


def _preload_bert():
    try:
        registry.get("bert")
    except ModelUnavailable:
        pass  # l'erreur reste visible dans /models


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.get("tfidf")  # le TF-IDF est léger : on le charge dès le démarrage
    if models.BERT_MODEL_ID:
        # BERT (environ 440 Mo) est téléchargé en arrière-plan pour ne pas bloquer le démarrage
        threading.Thread(target=_preload_bert, daemon=True).start()
    global CARDS, EXAMPLES
    CARDS, EXAMPLES = load_cards(), load_examples()  # metadata.json est écrit au build, après l'import
    yield


app = FastAPI(
    title="Stack Overflow Tag Suggester",
    description="Propose des tags pour une question Stack Overflow, avec un modèle TF-IDF + LinearSVC ou BERT fine-tuné.",
    version="2.0.0",
    openapi_tags=[{"name": "Prédiction"}, {"name": "Modèles"}, {"name": "Service"}],
    lifespan=lifespan,
)

ModelName = Literal["tfidf", "bert"]


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["How to center a div horizontally with CSS?"])
    model: ModelName = "tfidf"
    k_max: int = Field(3, ge=1, le=5, description="Nombre maximal de tags proposés")
    explain: bool = Field(False, description="TF-IDF seulement : renvoie les mots qui justifient chaque tag")


class Term(BaseModel):
    term: str
    weight: float


class Prediction(BaseModel):
    question: str
    model: ModelName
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


def get_tagger(name: str):
    try:
        return registry.get(name)
    except ModelUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))


def run_prediction(tagger, name: str, question: str, k_max: int, explain: bool = False) -> Prediction:
    t0 = time.perf_counter()
    result = predict(tagger, [question], k_max=k_max)[0]
    latency = (time.perf_counter() - t0) * 1000
    explanations = None
    if explain and hasattr(tagger, "explain"):
        explanations = tagger.explain(question, result["tags"])
    return Prediction(question=question, model=name, threshold=round(float(tagger.threshold), 4),
                      latency_ms=round(latency, 2), explanations=explanations, **result)


@app.get("/health", tags=["Service"])
def health():
    return {"status": "ok"}


@app.get("/models", tags=["Modèles"])
def list_models():
    """Modèles disponibles, état de chargement et métriques principales sur le jeu de test."""
    status = registry.status()
    for name, s in status.items():
        card = CARDS.get(name, {})
        s.update(label=card.get("label"), family=card.get("family"), metrics=card.get("metrics"))
    return status


@app.get("/models/{name}", tags=["Modèles"])
def model_card(name: ModelName):
    """Fiche complète d'un modèle : description, seuil, métriques globales et (TF-IDF) F1 par tag."""
    return {**CARDS[name], **registry.status()[name]}


@app.get("/metrics", tags=["Modèles"])
def metrics():
    """Comparaison des modèles sur le même jeu de test, avec la baseline et l'analyse croisée."""
    return {
        "test_size": CARDS["tfidf"].get("split", {}).get("n_test"),
        "models": {n: {"label": CARDS[n]["label"], **CARDS[n].get("metrics", {})} for n in ("baseline", "tfidf", "bert")},
        "comparison": CARDS["comparison"],
    }


@app.get("/tags", tags=["Modèles"])
def list_tags():
    """Les 50 tags que les modèles savent proposer."""
    return CARDS["tfidf"].get("tags", [])


@app.get("/examples", tags=["Modèles"])
def examples(n: int = Query(8, ge=1, le=40)):
    """Questions du jeu de test (jamais vues à l'entraînement) avec leurs vrais tags."""
    return EXAMPLES[:n]


@app.post("/predict", response_model=Prediction, response_model_exclude_none=True, tags=["Prédiction"])
def predict_one(q: Question):
    """Une seule question -> tags proposés, scores des 5 meilleurs candidats et, si demandé, explication."""
    return run_prediction(get_tagger(q.model), q.model, q.question, q.k_max, q.explain)


@app.post("/predict/compare", response_model=Comparison, response_model_exclude_none=True, tags=["Prédiction"])
def predict_compare(q: CompareQuestion):
    """La même question envoyée à tous les modèles disponibles, pour les comparer."""
    results, unavailable = {}, {}
    for name in ("tfidf", "bert"):
        try:
            tagger = registry.get(name)
        except ModelUnavailable as e:
            unavailable[name] = str(e)
            continue
        results[name] = run_prediction(tagger, name, q.question, q.k_max, explain=True)
    common = sorted(set.intersection(*(set(r.tags) for r in results.values()))) if results else []
    return Comparison(question=q.question, results=results, unavailable=unavailable, common_tags=common)


@app.post("/predict/batch", tags=["Prédiction"])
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
    results = predict(tagger, titles, k_max=k_max)
    df["predicted_tags"] = [";".join(r["tags"]) for r in results]
    df.loc[df["title"].fillna("").astype(str).str.strip() == "", "predicted_tags"] = ""

    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    filename = f"predictions_{model}.csv"
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{filename}"'})
