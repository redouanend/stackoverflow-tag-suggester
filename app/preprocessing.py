"""Fonctions partagées entre l'entraînement et l'inférence (identiques au notebook)."""
import re

import numpy as np


def clean_text(t: str) -> str:
    """Nettoyage minimal : minuscules, on garde # + . - (c#, c++, .net, asp.net-mvc)."""
    t = t.lower()
    t = re.sub(r"[^a-z0-9#+.\-\s]", " ", t)
    t = re.sub(r"(?<![a-z0-9])\.(?![a-z0-9])", " ", t)  # retire les points isolés
    return re.sub(r"\s+", " ", t).strip()


def decide(scores: np.ndarray, thr: float, k_max: int = 3) -> np.ndarray:
    """Scores -> tags binaires : seuil global, au moins 1 tag, au plus k_max tags."""
    P = (scores >= thr).astype(int)
    P[np.arange(len(scores)), scores.argmax(1)] = 1
    np.put_along_axis(P, np.argsort(-scores, 1)[:, k_max:], 0, 1)
    return P
