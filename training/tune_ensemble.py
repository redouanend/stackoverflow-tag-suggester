"""Règle l'ensemble TF-IDF + BERT sur la validation et l'évalue sur le test.

1. Même découpage que le notebook (70/15/15, seed 42) ; TF-IDF réentraîné à l'identique.
2. BERT fine-tuné chargé depuis le Hub : probabilités sur la validation et le test.
3. Calibration des marges du SVM : sigmoïde p = 1 / (1 + exp(-(a * marge + b))), ajustée sur la validation.
4. Recherche du poids w (p = w * p_tfidf + (1 - w) * p_bert) et du seuil : meilleur F1 micro de validation.
5. Évaluation sur le test des trois modèles, écriture de app/ensemble_config.json.

Le test ne sert qu'à la mesure finale. À lancer là où BERT est accessible (Colab, GPU conseillé mais pas obligatoire) :
    python training/tune_ensemble.py [--model redouanend/bert-stackoverflow-tags]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, jaccard_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.preprocessing import decide  # noqa: E402
from training.experiments import BOTH  # noqa: E402
from training.train_tfidf import SEED, load_posts, tune_threshold  # noqa: E402

ENSEMBLE_VERSION = "1.0.0"


def bert_probs(model_id: str, titles: list[str], tags: list[str]) -> np.ndarray:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cfg = json.loads(Path(hf_hub_download(model_id, "inference_config.json")).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(titles), 64):
            enc = tok(titles[i:i + 64], truncation=True, max_length=cfg.get("max_len", 48), padding=True,
                      return_tensors="pt").to(device)
            out.append(torch.sigmoid(model(**enc).logits.float()).cpu().numpy())
    P = np.vstack(out)
    order = [cfg["tags"].index(t) for t in tags]  # mêmes colonnes que le TF-IDF
    return P[:, order], cfg["threshold"]


def all_metrics(Y, P, S) -> dict:
    top3 = np.argsort(-S, 1)[:, :3]
    hits = np.take_along_axis(Y, top3, 1).sum(1)
    return {
        "f1_micro": round(f1_score(Y, P, average="micro"), 4),
        "f1_macro": round(f1_score(Y, P, average="macro", zero_division=0), 4),
        "precision_micro": round(precision_score(Y, P, average="micro"), 4),
        "recall_micro": round(recall_score(Y, P, average="micro"), 4),
        "jaccard_samples": round(jaccard_score(Y, P, average="samples"), 4),
        "recall_at_3": round(float((hits / np.minimum(Y.sum(1), 3)).mean()), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "stackoverflow_posts.csv"))
    parser.add_argument("--model", default="redouanend/bert-stackoverflow-tags")
    parser.add_argument("--out", default=str(ROOT / "app" / "ensemble_config.json"))
    args = parser.parse_args()

    posts = load_posts(Path(args.data))
    train_df, test_df = train_test_split(posts, test_size=0.15, random_state=SEED)
    train_df, val_df = train_test_split(train_df, test_size=0.15 / 0.85, random_state=SEED)
    mlb = MultiLabelBinarizer(classes=sorted({t for tags in posts["tags"] for t in tags}))
    Y_tr, Y_va, Y_te = mlb.fit_transform(train_df["tags"]), mlb.transform(val_df["tags"]), mlb.transform(test_df["tags"])
    tags = list(mlb.classes_)

    vec = BOTH()
    svm = OneVsRestClassifier(LinearSVC(C=0.1, class_weight="balanced")).fit(vec.fit_transform(train_df["clean"]), Y_tr)
    M_va, M_te = svm.decision_function(vec.transform(val_df["clean"])), svm.decision_function(vec.transform(test_df["clean"]))
    thr_tfidf = tune_threshold(M_va, Y_va)

    B_va, thr_bert = bert_probs(args.model, val_df["title"].tolist(), tags)
    B_te, _ = bert_probs(args.model, test_df["title"].tolist(), tags)

    # Calibration de Platt (une seule sigmoïde pour tous les tags, ajustée sur la validation)
    platt = LogisticRegression(C=1e4).fit(M_va.reshape(-1, 1), Y_va.ravel())
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    sig = lambda M: 1 / (1 + np.exp(-(a * M + b)))  # noqa: E731

    grid = []
    for w in np.round(np.arange(0, 1.0001, 0.05), 2):
        S_va = w * sig(M_va) + (1 - w) * B_va
        thr = tune_threshold(S_va, Y_va)
        grid.append({"w": float(w), "threshold": thr,
                     "f1_val": round(f1_score(Y_va, decide(S_va, thr), average="micro"), 4)})
    best = max(grid, key=lambda g: g["f1_val"])
    w, thr = best["w"], best["threshold"]
    S_te = w * sig(M_te) + (1 - w) * B_te

    P = {"tfidf": decide(M_te, thr_tfidf), "bert": decide(B_te, thr_bert), "ensemble": decide(S_te, thr)}
    S = {"tfidf": M_te, "bert": B_te, "ensemble": S_te}
    results = {n: all_metrics(Y_te, P[n], S[n]) for n in P}
    hit = {n: (P[n] & Y_te).sum(1) > 0 for n in P}  # au moins un bon tag

    config = {
        "model_version": ENSEMBLE_VERSION, "bert_model": args.model, "tags": tags,
        "weight_tfidf": w, "platt_a": round(a, 6), "platt_b": round(b, 6), "threshold": round(thr, 6),
        "selection": "meilleur F1 micro de validation sur une grille de poids (pas de 0,05)",
        "val_grid": grid, "test_metrics": results,
        "at_least_one_correct": {n: round(float(h.mean()), 4) for n, h in hit.items()},
    }
    Path(args.out).write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print(f"Poids TF-IDF {w} | seuil {thr:.3f} | F1 val {best['f1_val']}")
    for n, m in results.items():
        print(f"{n:9s} test F1 micro {m['f1_micro']:.4f}  macro {m['f1_macro']:.4f}  recall@3 {m['recall_at_3']:.4f}")
    print("ENSEMBLE_CONFIG_JSON=" + json.dumps({k: v for k, v in config.items() if k != "val_grid"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
