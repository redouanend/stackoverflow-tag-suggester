"""Entraîne le modèle TF-IDF + LinearSVC du notebook et le sauvegarde avec joblib.

Mêmes choix que la partie 1 du notebook : 50 tags les plus fréquents, découpage
70/15/15 (seed 42), TF-IDF mots (1-2) + caractères (2-5), LinearSVC C=0.1
class_weight="balanced", seuil optimisé sur la validation (1 à 3 tags).

Versioning : chaque modèle sauvegardé porte une version (MODEL_VERSION, à augmenter quand on change
les données, les features ou les hyperparamètres), la date, l'empreinte du fichier de données, le commit git
et les versions des bibliothèques. Avec --mlflow, l'entraînement est aussi enregistré dans MLflow.

Usage : python training/train_tfidf.py [--data data/stackoverflow_posts.csv] [--out models/tfidf] [--mlflow]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, jaccard_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.preprocessing import clean_text, decide  # noqa: E402

SEED = 42
TOP_K_TAGS = 50
MODEL_VERSION = "1.1.0"  # 1.0.0 : modèle du notebook ; 1.1.0 : mêmes choix, métriques et versioning enrichis
PARAMS = {"words_ngram": "1-2", "chars_ngram": "2-5", "classifier": "LinearSVC", "C": 0.1,
          "class_weight": "balanced", "k_max": 3, "top_k_tags": TOP_K_TAGS, "seed": SEED}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def git_commit() -> str:
    """Commit du code : variable fournie par Render au build, sinon git, sinon inconnu."""
    for var in ("GIT_COMMIT", "RENDER_GIT_COMMIT"):
        if os.getenv(var) and os.getenv(var) != "unknown":
            return os.environ[var][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def load_posts(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path).dropna(subset=["tag_name"])
    posts = (raw.sort_values(["post_id", "tag_position"])
                .groupby("post_id")
                .agg(title=("title", "first"), tags=("tag_name", list))
                .reset_index())
    top = set(posts.explode("tags")["tags"].value_counts().head(TOP_K_TAGS).index)
    posts["tags"] = posts["tags"].apply(lambda t: [x for x in t if x in top])
    posts = posts[posts["tags"].str.len() > 0].reset_index(drop=True)
    posts["clean"] = posts["title"].apply(clean_text)
    return posts


def tune_threshold(scores, Y, k_max=3):
    grid = np.unique(np.quantile(scores, np.linspace(0.5, 0.999, 100)))
    return float(max(grid, key=lambda t: f1_score(Y, decide(scores, t, k_max), average="micro")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "stackoverflow_posts.csv"))
    parser.add_argument("--out", default=str(ROOT / "models" / "tfidf"))
    parser.add_argument("--mlflow", action="store_true", help="enregistre l'entraînement dans MLflow (./mlruns)")
    args = parser.parse_args()

    posts = load_posts(Path(args.data))
    train_df, test_df = train_test_split(posts, test_size=0.15, random_state=SEED)
    train_df, val_df = train_test_split(train_df, test_size=0.15 / 0.85, random_state=SEED)

    mlb = MultiLabelBinarizer(classes=sorted({t for tags in posts["tags"] for t in tags}))
    Y_train, Y_val, Y_test = (mlb.fit_transform(train_df["tags"]), mlb.transform(val_df["tags"]),
                              mlb.transform(test_df["tags"]))

    vectorizer = FeatureUnion([
        ("words", TfidfVectorizer(token_pattern=r"[a-z0-9#+.\-]+", ngram_range=(1, 2), sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    t0 = time.perf_counter()
    X_train = vectorizer.fit_transform(train_df["clean"])
    clf = OneVsRestClassifier(LinearSVC(C=0.1, class_weight="balanced")).fit(X_train, Y_train)
    train_time = time.perf_counter() - t0

    threshold = tune_threshold(clf.decision_function(vectorizer.transform(val_df["clean"])), Y_val)
    t0 = time.perf_counter()
    S_test = clf.decision_function(vectorizer.transform(test_df["clean"]))
    latency_ms = (time.perf_counter() - t0) / len(test_df) * 1000
    P_test = decide(S_test, threshold)
    top3 = np.argsort(-S_test, 1)[:, :3]
    hits = np.take_along_axis(Y_test, top3, 1).sum(1)
    tags = list(mlb.classes_)
    metrics = {
        "f1_micro": round(f1_score(Y_test, P_test, average="micro"), 4),
        "f1_macro": round(f1_score(Y_test, P_test, average="macro", zero_division=0), 4),
        "precision_micro": round(precision_score(Y_test, P_test, average="micro"), 4),
        "recall_micro": round(recall_score(Y_test, P_test, average="micro"), 4),
        "jaccard_samples": round(jaccard_score(Y_test, P_test, average="samples"), 4),
        "recall_at_3": round(float((hits / np.minimum(Y_test.sum(1), 3)).mean()), 4),
        "train_time_s": round(train_time, 2),
        "latency_ms": round(latency_ms, 3),
    }
    per_tag = {t: {"f1": round(f1_score(Y_test[:, i], P_test[:, i], zero_division=0), 4),
                   "support": int(Y_test[:, i].sum())} for i, t in enumerate(tags)}
    split = {"n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": clf, "threshold": threshold, "tags": list(mlb.classes_)},
                out / "tfidf_linearsvc.joblib", compress=3)
    model_file = out / "tfidf_linearsvc.joblib"
    metrics["size_mb"] = round(model_file.stat().st_size / 1e6, 1)
    version = {
        "model_version": MODEL_VERSION,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_sha256": file_sha256(Path(args.data)),
        "git_commit": git_commit(),
        "sklearn": sklearn.__version__,
        "python": sys.version.split()[0],
        "params": PARAMS,
    }
    # Part des posts d'entraînement qui portent chaque tag : référence pour détecter une dérive en production
    train_freq = {t: round(float(Y_train[:, i].mean()), 4) for i, t in enumerate(tags)}
    (out / "metadata.json").write_text(json.dumps(
        {"version": version, "threshold": threshold, "tags": tags, "split": split, "metrics": metrics,
         "per_tag": per_tag, "train_tag_freq": train_freq}, indent=2))
    # Prédictions sur tout le test : pour l'analyse d'erreurs du dashboard
    (out / "test_predictions.json").write_text(json.dumps([
        {"title": t, "true": list(y), "pred": [tags[j] for j in np.where(p)[0]]}
        for t, y, p in zip(test_df["title"], test_df["tags"], P_test)], ensure_ascii=False))
    # Quelques questions du jeu de test (jamais vues à l'entraînement) pour la démo et le fichier d'exemple
    sample = test_df.sample(40, random_state=SEED)
    pd.DataFrame({"title": sample["title"], "tags": sample["tags"].str.join(";")}).to_csv(
        out / "test_sample.csv", index=False)
    if args.mlflow:
        log_to_mlflow(version, metrics, model_file)
    print(f"Modèle sauvegardé dans {out} | seuil={threshold:.3f} | {metrics}")


def log_to_mlflow(version: dict, metrics: dict, model_file: Path):
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("tag-suggester")
    with mlflow.start_run(run_name=f"tfidf-v{version['model_version']}"):
        mlflow.log_params(version["params"])
        mlflow.set_tags({k: v for k, v in version.items() if k != "params"} | {"deployed": "true"})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(model_file))
        mlflow.log_artifact(str(model_file.with_name("metadata.json")))


if __name__ == "__main__":
    main()
