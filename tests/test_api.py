import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import api, models


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_models_status(client):
    status = client.get("/models").json()
    assert status["tfidf"]["loaded"] is True


def test_predict_single(client):
    r = client.post("/predict", json={"question": "jQuery ajax call returns undefined", "model": "tfidf"})
    assert r.status_code == 200
    body = r.json()
    assert 1 <= len(body["tags"]) <= 3
    assert "jquery" in body["tags"]
    assert len(body["scores"]) == 5


def test_predict_k_max(client):
    r = client.post("/predict", json={"question": "jQuery ajax call returns undefined", "k_max": 1})
    assert len(r.json()["tags"]) == 1


def test_predict_validation(client):
    assert client.post("/predict", json={"question": ""}).status_code == 422
    assert client.post("/predict", json={"question": "hello world", "model": "gpt"}).status_code == 422


def test_bert_not_configured(client, monkeypatch):
    monkeypatch.setattr(models, "BERT_MODEL_ID", "")
    r = client.post("/predict", json={"question": "How to read a CSV in Python", "model": "bert"})
    assert r.status_code == 503
    api.registry._errors.pop("bert", None)
    api.registry._permanent.discard("bert")


def test_bert_path_with_fake_model(client):
    class FakeBert:
        threshold = 0.5
        tags = np.array(["css", "html", "python"])

        def scores(self, questions):
            return np.tile([0.9, 0.6, 0.1], (len(questions), 1))

    api.registry._models["bert"] = FakeBert()
    r = client.post("/predict", json={"question": "Center a div", "model": "bert"})
    assert r.json()["tags"] == ["css", "html"]
    del api.registry._models["bert"]


def _csv(df):
    return {"file": ("questions.csv", df.to_csv(index=False).encode(), "text/csv")}


def test_batch(client):
    df = pd.DataFrame({"id": [1, 2, 3], "title": ["How to read a CSV file in Python", "", "LINQ group by in C#"]})
    r = client.post("/predict/batch?model=tfidf", files=_csv(df))
    assert r.status_code == 200
    out = pd.read_csv(io.StringIO(r.text), keep_default_na=False)
    assert list(out.columns) == ["id", "title", "predicted_tags"]
    assert "python" in out.loc[0, "predicted_tags"]
    assert out.loc[1, "predicted_tags"] == ""
    assert "c#" in out.loc[2, "predicted_tags"].split(";")


def test_batch_missing_column(client):
    r = client.post("/predict/batch", files=_csv(pd.DataFrame({"question": ["x"]})))
    assert r.status_code == 400
    assert "title" in r.json()["detail"]


def test_batch_not_csv(client):
    r = client.post("/predict/batch", files={"file": ("x.bin", b"\x00\x01\x02", "application/octet-stream")})
    assert r.status_code == 400


def test_predict_explain(client):
    body = client.post("/predict", json={"question": "LINQ query to group by and sum in C#", "explain": True}).json()
    assert body["tags"] == ["c#", "linq"]
    assert body["explanations"]["linq"][0]["term"] == "linq"
    assert body["threshold"] > 0 and body["latency_ms"] >= 0


def test_predict_compare_without_bert(client):
    body = client.post("/predict/compare", json={"question": "How to center a div with CSS"}).json()
    assert "tfidf" in body["results"] and "bert" in body["unavailable"]
    assert "css" in body["common_tags"]


def test_metrics_and_cards(client):
    m = client.get("/metrics").json()
    assert m["test_size"] > 0
    assert m["models"]["tfidf"]["f1_micro"] > m["models"]["baseline"]["f1_micro"]
    card = client.get("/models/tfidf").json()
    assert len(card["per_tag"]) == 50
    assert client.get("/models/gpt").status_code == 422


def test_tags_and_examples(client):
    assert len(client.get("/tags").json()) == 50
    ex = client.get("/examples?n=3").json()
    assert len(ex) == 3 and ex[0]["tags"]


# ---------- API v1 : versioning, suivi, analyse ----------

def test_v1_routes_and_version_header(client):
    r = client.get("/v1/health")
    assert r.status_code == 200 and r.headers["X-API-Version"] == api.API_VERSION
    v = client.get("/v1/version").json()
    assert v["models"]["tfidf"]["model_version"] and v["models"]["tfidf"]["data_sha256"]
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/predict" in paths and "/predict" not in paths  # anciennes routes masquées de la doc


def test_prediction_carries_model_version_and_id(client):
    body = client.post("/v1/predict", json={"question": "Python list comprehension with if else"}).json()
    assert body["model_version"] and isinstance(body["prediction_id"], int)


def test_feedback_and_stats(client):
    pid = client.post("/v1/predict", json={"question": "How to use jQuery ajax"}).json()["prediction_id"]
    assert client.post("/v1/feedback", json={"prediction_id": pid, "useful": True}).status_code == 201
    assert client.post("/v1/feedback", json={"prediction_id": 10**9, "useful": True}).status_code == 404
    s = client.get("/v1/admin/stats").json()
    assert s["total"] >= 1 and s["feedback"]["useful"] >= 1
    assert 0 <= s["drift"]["tvd"] <= 1
    assert "p95" in s["latency_ms"]["tfidf"]


def test_error_analysis(client):
    a = client.get("/v1/admin/analysis/errors").json()
    assert a["n"] == client.get("/v1/metrics").json()["test_size"]
    assert sum(a["outcomes"].values()) == a["n"]
    d = client.get("/v1/admin/analysis/errors?tag=python").json()["tag"]
    assert 0 <= d["recall"] <= 1
    assert client.get("/v1/admin/analysis/errors?tag=cobol").status_code == 404


def test_experiments(client):
    e = client.get("/v1/admin/experiments").json()
    assert e["deployed"] in [r["name"] for r in e["runs"]]


def test_ensemble_unavailable_without_bert(client, monkeypatch):
    monkeypatch.setattr(models, "BERT_MODEL_ID", "")
    assert client.post("/v1/predict", json={"question": "Center a div", "model": "ensemble"}).status_code == 503
    for n in ("bert", "ensemble"):
        api.registry._errors.pop(n, None)
        api.registry._permanent.discard(n)


def test_ensemble_combines_scores():
    tfidf = type("T", (), {"tags": np.array(["a", "b"]), "scores": lambda self, q: np.array([[2.0, -2.0]])})()
    bert = type("B", (), {"tags": np.array(["a", "b"]), "scores": lambda self, q: np.array([[0.2, 0.6]])})()
    cfg = {"tags": ["a", "b"], "weight_tfidf": 0.5, "platt_a": 1.0, "platt_b": 0.0, "threshold": 0.4}
    s = models.EnsembleTagger(tfidf, bert, cfg).scores(["x"])[0]
    assert np.allclose(s, [0.5 * (1 / (1 + np.exp(-2))) + 0.1, 0.5 * (1 / (1 + np.exp(2))) + 0.3])


def test_stats_empty_database(tmp_path):
    from app.tracking import Tracker
    assert Tracker(tmp_path / "vide.db").stats({"python": 0.1})["total"] == 0


def test_ensemble_loads_versioned_config(client):
    """Avec un faux BERT déjà chargé, le registre construit l'ensemble à partir de app/ensemble_config.json."""
    tags = client.get("/v1/tags").json()

    class FakeBert:
        threshold, version = 0.5, "1.0.0"

        def __init__(self):
            self.tags = np.array(tags)

        def scores(self, questions):
            s = np.full((len(questions), len(tags)), 0.05)
            s[:, tags.index("css")] = 0.95
            return s

    api.registry._models["bert"] = FakeBert()
    try:
        body = client.post("/v1/predict", json={"question": "How to center a div with CSS", "model": "ensemble"}).json()
        assert body["model"] == "ensemble" and body["model_version"] == "1.0.0"
        assert "css" in body["tags"]
        assert len(client.post("/v1/predict/compare", json={"question": "Center a div in CSS"}).json()["results"]) == 3
    finally:
        for n in ("bert", "ensemble"):
            api.registry._models.pop(n, None)


# ---------- séparation utilisateur / admin ----------

def test_admin_routes_require_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret-de-test")
    for path in ("/v1/admin/stats", "/v1/admin/analysis/errors", "/v1/admin/experiments"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-Admin-Token": "faux"}).status_code == 403
        assert client.get(path, headers={"X-Admin-Token": "secret-de-test"}).status_code == 200
    assert client.get("/admin/stats").status_code == 401  # l'ancienne route sans /v1 est protégée aussi
    assert client.get("/v1/admin-mode").json() == {"mode": "token"}


def test_public_routes_stay_open_with_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret-de-test")
    assert client.post("/v1/predict", json={"question": "Python list sort"}).status_code == 200
    assert client.get("/v1/metrics").status_code == 200


def test_admin_disabled_online_without_token(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("RENDER", "true")
    assert client.get("/v1/admin/stats").status_code == 503


def test_openapi_marks_admin_routes(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/admin/stats" in paths and "/v1/stats" not in paths
    assert paths["/v1/admin/stats"]["get"]["security"]
