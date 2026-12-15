"""Suivi d'expériences : rejoue les comparaisons du notebook et enregistre chaque configuration dans MLflow.

Chaque run enregistre ses paramètres, ses métriques (validation et test), sa durée et l'empreinte des données.
Le choix du modèle se fait sur le F1 de validation, jamais sur le test.
Le résumé est exporté dans app/experiments.json pour la page Dashboard de l'application.

Usage :
    pip install mlflow
    python training/experiments.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db      # puis http://localhost:5000
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
from app.preprocessing import decide  # noqa: E402
from training.train_tfidf import SEED, file_sha256, git_commit, load_posts, tune_threshold  # noqa: E402

WORDS = lambda: TfidfVectorizer(token_pattern=r"[a-z0-9#+.\-]+", ngram_range=(1, 2), sublinear_tf=True)  # noqa: E731
CHARS = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)  # noqa: E731
BOTH = lambda: FeatureUnion([("words", WORDS()), ("chars", CHARS())])  # noqa: E731

# (nom, features, fabrique du classifieur, paramètres affichés)
CONFIGS = [
    ("mots + SVM", WORDS, lambda: LinearSVC(C=0.1, class_weight="balanced"),
     {"features": "mots 1-2", "classifier": "LinearSVC", "C": 0.1, "class_weight": "balanced"}),
    ("caractères + SVM", CHARS, lambda: LinearSVC(C=0.1, class_weight="balanced"),
     {"features": "caractères 2-5", "classifier": "LinearSVC", "C": 0.1, "class_weight": "balanced"}),
    *[(f"mots + caractères + SVM C={c}", BOTH, (lambda c=c: LinearSVC(C=c, class_weight="balanced")),
       {"features": "mots 1-2 + caractères 2-5", "classifier": "LinearSVC", "C": c, "class_weight": "balanced"})
      for c in (0.03, 0.1, 0.3, 1.0)],
    ("mots + caractères + SVM sans pondération", BOTH, lambda: LinearSVC(C=0.1),
     {"features": "mots 1-2 + caractères 2-5", "classifier": "LinearSVC", "C": 0.1, "class_weight": "none"}),
    ("mots + caractères + LogReg", BOTH, lambda: LogisticRegression(C=10, class_weight="balanced", max_iter=2000),
     {"features": "mots 1-2 + caractères 2-5", "classifier": "LogisticRegression", "C": 10, "class_weight": "balanced"}),
    ("mots + caractères + ComplementNB", BOTH, lambda: ComplementNB(alpha=0.3),
     {"features": "mots 1-2 + caractères 2-5", "classifier": "ComplementNB", "alpha": 0.3}),
]
DEPLOYED = "mots + caractères + SVM C=0.1"


def scores_of(clf, X):
    return clf.decision_function(X) if hasattr(clf, "decision_function") else clf.predict_proba(X)


def main():
    import mlflow

    data = ROOT / "data" / "stackoverflow_posts.csv"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("tag-suggester-comparaison")

    posts = load_posts(data)
    train_df, test_df = train_test_split(posts, test_size=0.15, random_state=SEED)
    train_df, val_df = train_test_split(train_df, test_size=0.15 / 0.85, random_state=SEED)
    mlb = MultiLabelBinarizer(classes=sorted({t for tags in posts["tags"] for t in tags}))
    Y_tr, Y_va, Y_te = mlb.fit_transform(train_df["tags"]), mlb.transform(val_df["tags"]), mlb.transform(test_df["tags"])
    common_tags = {"data_sha256": file_sha256(data), "git_commit": git_commit(), "seed": str(SEED)}

    runs = []
    for name, make_vec, make_clf, params in CONFIGS:
        t0 = time.perf_counter()
        vec = make_vec()
        clf = OneVsRestClassifier(make_clf()).fit(vec.fit_transform(train_df["clean"]), Y_tr)
        duration = time.perf_counter() - t0
        S_va, S_te = scores_of(clf, vec.transform(val_df["clean"])), scores_of(clf, vec.transform(test_df["clean"]))
        thr = tune_threshold(S_va, Y_va)
        P_va, P_te = decide(S_va, thr), decide(S_te, thr)
        metrics = {
            "f1_micro_val": round(f1_score(Y_va, P_va, average="micro"), 4),
            "f1_micro_test": round(f1_score(Y_te, P_te, average="micro"), 4),
            "f1_macro_test": round(f1_score(Y_te, P_te, average="macro", zero_division=0), 4),
            "train_time_s": round(duration, 2),
        }
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(params | {"threshold": round(thr, 4)})
            mlflow.log_metrics(metrics)
            mlflow.set_tags(common_tags | {"deployed": str(name == DEPLOYED).lower()})
        runs.append({"name": name, "run_id": run.info.run_id[:8], "params": params, "metrics": metrics,
                     "deployed": name == DEPLOYED})
        print(f"{name:45s} val {metrics['f1_micro_val']:.3f}  test {metrics['f1_micro_test']:.3f}  {duration:.1f} s")

    best = max(runs, key=lambda r: r["metrics"]["f1_micro_val"])
    out = {"experiment": "tag-suggester-comparaison", "selection": "meilleur F1 micro de validation",
           "best_on_val": best["name"], "deployed": DEPLOYED, **common_tags, "runs": runs}
    (ROOT / "app" / "experiments.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(f"Meilleur sur la validation : {best['name']} | résumé écrit dans app/experiments.json")


if __name__ == "__main__":
    main()
