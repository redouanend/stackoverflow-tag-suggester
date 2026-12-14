"""API FastAPI de suggestion de tags Stack Overflow.

Lancement : uvicorn app.api:app --port 8000
Documentation interactive : http://localhost:8000/docs
"""
import io
import threading
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import models
from app.models import ModelUnavailable, Registry, predict

MAX_FILE_MB = 5
MAX_ROWS = 5000

registry = Registry()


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
    yield


app = FastAPI(
    title="Stack Overflow Tag Suggester",
    description="Propose des tags pour une question Stack Overflow, avec un modèle TF-IDF + LinearSVC ou BERT fine-tuné.",
    version="1.0.0",
    lifespan=lifespan,
)

ModelName = Literal["tfidf", "bert"]


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["How to center a div horizontally with CSS?"])
    model: ModelName = "tfidf"
    k_max: int = Field(3, ge=1, le=5, description="Nombre maximal de tags proposés")


class Prediction(BaseModel):
    question: str
    model: ModelName
    tags: list[str]
    scores: dict[str, float]


def get_tagger(name: str):
    try:
        return registry.get(name)
    except ModelUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def list_models():
    """Modèles disponibles et état de chargement."""
    return registry.status()


@app.post("/predict", response_model=Prediction)
def predict_one(q: Question):
    """Une seule question -> tags proposés."""
    tagger = get_tagger(q.model)
    result = predict(tagger, [q.question], k_max=q.k_max)[0]
    return Prediction(question=q.question, model=q.model, **result)


@app.post("/predict/batch")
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
