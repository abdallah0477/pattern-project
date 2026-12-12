"""API tests: python -m pytest tests/test_api.py  (HAR_MODEL=base|robust, default robust here).

The rows come from the training devices, so these check the plumbing (API == model.predict), not accuracy.
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HAR_MODEL", "robust")

from fastapi.testclient import TestClient  # noqa: E402

import infer  # noqa: E402
from api.app import CLASSES, app  # noqa: E402
from src.data import load_device  # noqa: E402

X, _ = load_device("B")
ROWS = X[np.random.default_rng(3).choice(len(X), 40, replace=False)]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def model():
    path = infer.MODELS.get(os.environ["HAR_MODEL"], Path(os.environ["HAR_MODEL"]))
    with open(path, "rb") as fh:
        return pickle.load(fh)


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok", "model": os.environ["HAR_MODEL"]}
    info = client.get("/v1/model").json()
    assert info["classes"] == CLASSES and info["n_features"] == 561


def test_single_matches_model(client, model):
    want = model.predict(ROWS)
    for x, y in zip(ROWS[:10], want[:10]):
        r = client.post("/v1/predict", json={"features": x.tolist(), "return_proba": True}).json()
        assert r["label"] == y and r["activity"] == CLASSES[y] and not r["fallback"]
        assert abs(sum(r["proba"]) - 1) < 1e-4 and int(np.argmax(r["proba"])) == y


def test_batch_matches_model(client, model):
    r = client.post("/v1/predict/batch", json={"rows": ROWS.tolist()}).json()
    assert [p["label"] for p in r["predictions"]] == model.predict(ROWS).tolist()


def test_missing_cells_and_invalid_values(client, model):
    x = ROWS[0].copy()
    feats = x.tolist()
    for i in range(300, 330):
        feats[i] = None
    feats[400] = 1e9                                   # absurd -> treated as missing
    r = client.post("/v1/predict", json={"features": feats}).json()
    x[300:330] = np.nan
    x[400] = np.nan
    assert r["label"] == model.predict_row(x) and r["warnings"]


def test_dead_row_gets_fallback(client):
    r = client.post("/v1/predict", json={"features": [None] * 561}).json()
    assert r["fallback"] and r["label"] == infer.FALLBACK_LABEL


def test_wrong_length_rejected(client):
    assert client.post("/v1/predict", json={"features": [0.0] * 560}).status_code == 422
    assert client.post("/v1/predict/batch", json={"rows": []}).status_code == 422


@pytest.mark.parametrize("layout", ["plain", "header", "semicolon", "trailing_label"])
def test_csv_upload(client, model, layout):
    x = ROWS[5]
    vals = [f"{v:.10g}" for v in x]
    text = {"plain": ",".join(vals),
            "header": ",".join(map(str, range(561))) + "\n" + ",".join(vals),
            "semicolon": ";".join(vals),
            "trailing_label": ",".join(vals + ["4"])}[layout]
    r = client.post("/v1/predict/csv", files={"file": ("7.csv", text.encode(), "text/csv")})
    assert r.status_code == 200 and r.json()["label"] == model.predict_row(x)


def test_csv_garbage_rejected(client):
    r = client.post("/v1/predict/csv", files={"file": ("1.csv", b"a,b,c\n", "text/csv")})
    assert r.status_code == 422
