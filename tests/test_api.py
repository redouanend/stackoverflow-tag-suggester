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
    assert client.get("/health").json() == {"status": "ok"}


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
