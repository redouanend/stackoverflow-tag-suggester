"""Chargement des deux modèles et prédiction.

- TF-IDF + LinearSVC : fichier joblib créé par training/train_tfidf.py.
- BERT fine-tuné : checkpoint Hugging Face (dossier local ou dépôt du Hub), chargé à la
  première utilisation seulement, pour que l'application démarre vite.
"""
import json
import os
import threading
from pathlib import Path

import joblib
import numpy as np

from app.preprocessing import clean_text, decide

ROOT = Path(__file__).resolve().parents[1]
TFIDF_PATH = Path(os.getenv("TFIDF_MODEL_PATH", ROOT / "models" / "tfidf" / "tfidf_linearsvc.joblib"))
# Dossier local (ex. "models/bert") ou identifiant du Hub (ex. "redouanend/bert-stackoverflow-tags")
BERT_MODEL_ID = os.getenv("BERT_MODEL_ID", "")
# Révision du dépôt du Hub (commit, tag ou branche) : épingler une révision rend le déploiement reproductible
BERT_REVISION = os.getenv("BERT_REVISION") or None
MAX_BATCH_SIZE = 64
# Dossier local contenant ensemble_config.json ; par défaut, le fichier est lu dans le dépôt BERT du Hub
# (le fichier versionné dans app/ est utilisé s'il existe)
ENSEMBLE_CONFIG = os.getenv("ENSEMBLE_CONFIG") or (
    str(Path(__file__).parent) if Path(__file__).with_name("ensemble_config.json").exists() else "")
MODEL_NAMES = ("tfidf", "bert", "ensemble")


class ModelUnavailable(RuntimeError):
    """Le modèle demandé n'est pas configuré ou n'a pas pu être chargé."""


class TfidfTagger:
    name = "tfidf"

    def __init__(self, path: Path = TFIDF_PATH):
        bundle = joblib.load(path)
        self.vectorizer = bundle["vectorizer"]
        self.model = bundle["model"]
        self.threshold = bundle["threshold"]
        self.tags = np.array(bundle["tags"])
        meta = path.with_name("metadata.json")
        self.version = json.loads(meta.read_text())["version"]["model_version"] if meta.exists() else "inconnue"
        # Partie "mots" du FeatureUnion : ses colonnes sont les premières de la matrice TF-IDF
        self._words = self.vectorizer.transformer_list[0][1]
        self._word_names = self._words.get_feature_names_out()

    def explain(self, question: str, tags: list[str], top_n: int = 4) -> dict[str, list[dict]]:
        """Pour chaque tag : les mots du titre qui poussent le plus le score (poids TF-IDF x coefficient du SVM).

        On ne garde que les n-grammes de mots, plus lisibles que les n-grammes de caractères.
        """
        x = self.vectorizer.transform([clean_text(question)]).tocsr()
        n_words = len(self._word_names)
        idx = x.indices[x.indices < n_words]
        vals = x.data[x.indices < n_words]
        out = {}
        for tag in tags:
            i = int(np.where(self.tags == tag)[0][0])
            contrib = vals * self.model.estimators_[i].coef_.ravel()[idx]
            order = np.argsort(-contrib)[:top_n]
            out[tag] = [{"term": str(self._word_names[idx[j]]), "weight": round(float(contrib[j]), 4)}
                        for j in order if contrib[j] > 0.02]
        return out

    def scores(self, questions: list[str]) -> np.ndarray:
        X = self.vectorizer.transform([clean_text(q) for q in questions])
        return self.model.decision_function(X)


class BertTagger:
    name = "bert"

    def __init__(self, model_id: str, revision: str | None = None):
        if not model_id:
            raise ModelUnavailable("BERT non configuré : définir la variable d'environnement BERT_MODEL_ID.")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:  # torch absent
            raise ModelUnavailable(f"BERT indisponible : {e}") from e
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).eval()
        config = self._load_inference_config(model_id, revision)
        self.version = config.get("model_version", "1.0.0") + (f"@{revision[:7]}" if revision else "")
        self.threshold = config["threshold"]
        self.max_len = config.get("max_len", 48)
        self.tags = np.array(config["tags"])

    @staticmethod
    def _load_inference_config(model_id: str, revision: str | None = None) -> dict:
        return load_json_from(model_id, "inference_config.json", revision)

    def scores(self, questions: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(questions), MAX_BATCH_SIZE):
                enc = self.tokenizer(questions[i:i + MAX_BATCH_SIZE], truncation=True, max_length=self.max_len,
                                     padding=True, return_tensors="pt")
                out.append(self.torch.sigmoid(self.model(**enc).logits.float()).numpy())
        return np.vstack(out)


def load_json_from(model_id: str, filename: str, revision: str | None = None) -> dict:
    """Lit un fichier JSON dans un dossier local ou dans un dépôt du Hub."""
    local = Path(model_id) / filename
    if local.exists():
        return json.loads(local.read_text())
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(model_id, filename, revision=revision)).read_text())


class EnsembleTagger:
    """Moyenne pondérée de BERT et du TF-IDF.

    Les marges du SVM ne sont pas des probabilités : on les calibre d'abord avec une sigmoïde
    (régression logistique à une variable, ajustée sur la validation). Puis
    p = w * p_tfidf + (1 - w) * p_bert, et un seuil propre à l'ensemble. w, la calibration et le seuil
    sont choisis sur la validation par training/tune_ensemble.py (fichier ensemble_config.json).
    """
    name = "ensemble"

    def __init__(self, tfidf: "TfidfTagger", bert: "BertTagger", config: dict):
        if list(tfidf.tags) != list(bert.tags) or list(config["tags"]) != list(tfidf.tags):
            raise ModelUnavailable("Ensemble impossible : les deux modèles n'ont pas les mêmes tags.")
        self.tfidf, self.bert = tfidf, bert
        self.weight, self.a, self.b = config["weight_tfidf"], config["platt_a"], config["platt_b"]
        self.threshold = config["threshold"]
        self.tags = tfidf.tags
        self.version = config.get("model_version", "1.0.0")

    def scores(self, questions: list[str]) -> np.ndarray:
        p_tfidf = 1 / (1 + np.exp(-(self.a * self.tfidf.scores(questions) + self.b)))
        return self.weight * p_tfidf + (1 - self.weight) * self.bert.scores(questions)


CARDS_PATH = Path(__file__).with_name("model_cards.json")
TFIDF_META_PATH = TFIDF_PATH.with_name("metadata.json")


def load_cards() -> dict:
    """Fiches des modèles : description et métriques sur le jeu de test.

    Les métriques du TF-IDF viennent du fichier écrit par training/train_tfidf.py, celles de BERT du notebook.
    """
    cards = json.loads(CARDS_PATH.read_text())
    if TFIDF_META_PATH.exists():
        meta = json.loads(TFIDF_META_PATH.read_text())
        cards["tfidf"].update(metrics=meta["metrics"], per_tag=meta["per_tag"], threshold=meta["threshold"],
                              split=meta["split"], tags=meta["tags"])
    return cards


def load_examples() -> list[dict]:
    """Questions du jeu de test avec leurs vrais tags (écrites par training/train_tfidf.py)."""
    path = TFIDF_PATH.with_name("test_sample.csv")
    if not path.exists():
        return []
    import pandas as pd
    df = pd.read_csv(path)
    return [{"title": t, "tags": tags.split(";")} for t, tags in zip(df["title"], df["tags"])]


class Registry:
    """Garde les modèles en mémoire ; BERT est chargé à la première demande."""

    def __init__(self):
        self._models = {}
        self._errors = {}
        self._permanent = set()
        self._lock = threading.Lock()

    def get(self, name: str):
        if name not in MODEL_NAMES:
            raise ModelUnavailable(f"Modèle inconnu : {name}")
        with self._lock:
            if name in self._models:
                return self._models[name]
            if name in self._permanent:  # configuration absente : inutile de réessayer
                raise ModelUnavailable(self._errors[name])
            try:
                self._models[name] = self._build(name)
                self._errors.pop(name, None)
                return self._models[name]
            except ModelUnavailable as e:
                self._errors[name] = str(e)
                self._permanent.add(name)
            except Exception as e:  # dépôt pas encore publié, réseau... : on réessaiera à la prochaine demande
                self._errors[name] = f"Échec du chargement de {name} : {e}"
            raise ModelUnavailable(self._errors[name])

    def _build(self, name: str):
        if name == "tfidf":
            return TfidfTagger()
        if name == "bert":
            return BertTagger(BERT_MODEL_ID, BERT_REVISION)
        # ensemble : appelé sous le verrou, on construit donc les deux modèles sans repasser par get()
        for dep in ("tfidf", "bert"):
            if dep not in self._models:
                if dep in self._permanent:
                    raise ModelUnavailable(f"Ensemble indisponible : {self._errors[dep]}")
                self._models[dep] = self._build(dep)
        try:
            config = load_json_from(ENSEMBLE_CONFIG or BERT_MODEL_ID, "ensemble_config.json", BERT_REVISION)
        except Exception as e:
            raise ModelUnavailable(f"Ensemble indisponible : ensemble_config.json introuvable ({e}).") from e
        return EnsembleTagger(self._models["tfidf"], self._models["bert"], config)

    def version(self, name: str) -> str | None:
        return getattr(self._models.get(name), "version", None)

    def status(self) -> dict:
        configured = {"tfidf": TFIDF_PATH.exists(), "bert": bool(BERT_MODEL_ID), "ensemble": bool(BERT_MODEL_ID)}
        return {n: {"configured": configured[n], "loaded": n in self._models, "error": self._errors.get(n),
                    "version": self.version(n)} for n in MODEL_NAMES}


def predict(tagger, questions: list[str], k_max: int = 3, top_n: int = 5) -> list[dict]:
    """Pour chaque question : tags proposés (règle 1 à k_max tags) et les top_n scores."""
    S = tagger.scores(questions)
    P = decide(S, tagger.threshold, k_max)
    results = []
    for s, p in zip(S, P):
        order = np.argsort(-s)
        results.append({
            "tags": [str(tagger.tags[i]) for i in order if p[i]],
            "scores": {str(tagger.tags[i]): round(float(s[i]), 4) for i in order[:top_n]},
            "top_score": round(float(s[order[0]]), 4),
        })
    return results
