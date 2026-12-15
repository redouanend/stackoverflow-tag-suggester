"""Journal des prédictions et des retours utilisateurs (SQLite), et statistiques pour le dashboard.

Chaque appel à /predict, /predict/compare et /predict/batch est enregistré : date, route, modèle, version du
modèle, question, tags proposés, meilleur score, latence. Les retours (utile / pas utile) sont liés à une prédiction.

Sur l'offre gratuite de Render le disque n'est pas persistant : le journal repart de zéro à chaque redéploiement
ou mise en veille. Pour le garder, pointer PREDICTION_DB vers un disque persistant ou une base externe.
"""
import datetime as dt
import os
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = Path(os.getenv("PREDICTION_DB", "/tmp/tag_suggester_predictions.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, route TEXT NOT NULL, model TEXT NOT NULL, model_version TEXT,
    question TEXT, tags TEXT, top_score REAL, latency_ms REAL, source TEXT DEFAULT 'user'
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL REFERENCES predictions(id), ts TEXT NOT NULL, useful INTEGER NOT NULL
);
"""


class Tracker:
    def __init__(self, path: Path = DB_PATH):
        self.path = path
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self):
        return sqlite3.connect(self.path, check_same_thread=False)

    @staticmethod
    def _now() -> str:
        return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    def log(self, route: str, model: str, version: str, rows: list[dict], latency_ms: float,
            source: str = "user") -> list[int]:
        """rows : [{"question", "tags", "top_score"}]. Renvoie les identifiants créés."""
        per_row = latency_ms / max(len(rows), 1)
        ts = self._now()
        ids = []
        with self._lock, self._connect() as con:
            for r in rows:
                cur = con.execute(
                    "INSERT INTO predictions (ts, route, model, model_version, question, tags, top_score, latency_ms, source)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (ts, route, model, version, r["question"][:500], ";".join(r["tags"]), r["top_score"], per_row, source))
                ids.append(cur.lastrowid)
        return ids

    def feedback(self, prediction_id: int, useful: bool) -> bool:
        with self._lock, self._connect() as con:
            if con.execute("SELECT 1 FROM predictions WHERE id = ?", (prediction_id,)).fetchone() is None:
                return False
            con.execute("INSERT INTO feedback (prediction_id, ts, useful) VALUES (?, ?, ?)",
                        (prediction_id, self._now(), int(useful)))
        return True

    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        with self._connect() as con:
            preds = pd.read_sql("SELECT * FROM predictions", con)
            fb = pd.read_sql("SELECT * FROM feedback", con)
        for df in (preds, fb):
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return preds, fb

    def stats(self, train_freq: dict[str, float], hours: int = 24 * 7) -> dict:
        preds, fb = self.frames()
        since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
        preds = preds[preds["ts"] >= since]
        if preds.empty:
            return {"total": 0, "window_hours": hours}

        lat = preds.groupby("model")["latency_ms"]
        # Granularité de la série temporelle adaptée à la durée couverte
        span = preds["ts"].max() - preds["ts"].min()
        freq = "1min" if span < pd.Timedelta(hours=2) else "1h" if span < pd.Timedelta(days=3) else "1D"
        series = (preds.set_index("ts").groupby("model").resample(freq).size().rename("n").reset_index())

        # Dérive : part des prédictions qui portent chaque tag, comparée à l'entraînement
        tags = preds["tags"].str.split(";").explode()
        tags = tags[tags.astype(bool)]
        prod_freq = (tags.value_counts() / len(preds)).to_dict()
        all_tags = sorted(set(train_freq) | set(prod_freq))
        p = np.array([prod_freq.get(t, 0) for t in all_tags])
        q = np.array([train_freq.get(t, 0) for t in all_tags])
        # Distance de variation totale entre les deux distributions normalisées (0 = identiques, 1 = disjointes)
        tvd = float(0.5 * np.abs(p / max(p.sum(), 1e-9) - q / max(q.sum(), 1e-9)).sum())

        fb = fb.merge(preds[["id", "model"]], left_on="prediction_id", right_on="id", how="inner")
        return {
            "total": int(len(preds)),
            "window_hours": hours,
            "first": preds["ts"].min().isoformat(), "last": preds["ts"].max().isoformat(),
            "by_model": preds["model"].value_counts().to_dict(),
            "by_route": preds["route"].value_counts().to_dict(),
            "by_source": preds["source"].value_counts().to_dict(),
            "latency_ms": {m: {"p50": round(float(s.quantile(.5)), 2), "p95": round(float(s.quantile(.95)), 2)}
                           for m, s in lat},
            "timeseries": {"freq": freq, "points": [
                {"ts": r.ts.isoformat(), "model": r.model, "n": int(r.n)} for r in series.itertuples()]},
            "tags_per_question": round(float(preds["tags"].str.count(";").add(1).mean()), 2),
            "drift": {"tvd": round(tvd, 3), "tags": [
                {"tag": t, "prod": round(float(prod_freq.get(t, 0)), 4), "train": round(float(train_freq.get(t, 0)), 4)}
                for t in all_tags]},
            "feedback": {
                "total": int(len(fb)), "useful": int(fb["useful"].sum()),
                "by_model": {m: {"n": int(len(g)), "useful_rate": round(float(g["useful"].mean()), 3)}
                             for m, g in fb.groupby("model")},
            },
            "recent": preds.sort_values("ts", ascending=False).head(15)[
                ["id", "ts", "model", "question", "tags", "latency_ms"]].assign(
                ts=lambda d: d["ts"].astype(str)).to_dict("records"),
        }
