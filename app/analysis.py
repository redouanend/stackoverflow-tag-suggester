"""Analyse d'erreurs du modèle TF-IDF sur le jeu de test (fichier écrit par training/train_tfidf.py)."""
import json
from collections import Counter
from pathlib import Path


def load_test_predictions(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def error_analysis(rows: list[dict], tag: str | None = None, top: int = 15) -> dict:
    """Confusions (vrai tag manqué, tag proposé à tort sur la même question), résumé par tag et exemples."""
    confusions, missed, extra = Counter(), Counter(), Counter()
    outcome = Counter()
    for r in rows:
        t, p = set(r["true"]), set(r["pred"])
        outcome["tout juste" if t == p else "partiel" if t & p else "raté"] += 1
        for m in t - p:
            missed[m] += 1
            for e in p - t:
                confusions[(m, e)] += 1
        for e in p - t:
            extra[e] += 1
    out = {
        "n": len(rows),
        "outcomes": dict(outcome),
        "confusions": [{"true": a, "predicted": b, "n": n} for (a, b), n in confusions.most_common(top)],
        "most_missed": [{"tag": k, "n": n} for k, n in missed.most_common(top)],
        "most_extra": [{"tag": k, "n": n} for k, n in extra.most_common(top)],
    }
    if tag:
        tp = sum(tag in r["true"] and tag in r["pred"] for r in rows)
        fn = [r for r in rows if tag in r["true"] and tag not in r["pred"]]
        fp = [r for r in rows if tag not in r["true"] and tag in r["pred"]]
        out["tag"] = {
            "tag": tag, "true_positives": tp, "precision": round(tp / max(tp + len(fp), 1), 3),
            "recall": round(tp / max(tp + len(fn), 1), 3),
            "missed_examples": fn[:10], "false_alarm_examples": fp[:10],
        }
    return out
