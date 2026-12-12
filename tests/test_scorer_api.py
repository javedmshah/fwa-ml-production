"""Docker scorer API contract, tested in-process with a tiny model (no Docker needed)."""
import importlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

FEATS = ["f1", "f2"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=FEATS)
    y = (X["f1"] > 0).astype(int)
    joblib.dump(LogisticRegression().fit(X, y), tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(json.dumps({"model_name": "t", "model_version": 7, "features": FEATS}))
    X.assign(Provider=[f"PRV{i:03d}" for i in range(200)]).to_csv(tmp_path / "cohort.csv", index=False)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    sys.path.insert(0, str(ROOT / "scorer"))
    import app as scorer_app
    importlib.reload(scorer_app)
    return TestClient(scorer_app.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_version"] == 7 and body["cohort_size"] == 200


def test_recommendations_sorted_and_traceable(client):
    body = client.get("/recommendations?limit=20").json()
    recs = body["recommendations"]
    assert len(recs) == 20 and [r["rank"] for r in recs] == list(range(1, 21))
    scores = [r["risk_score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert body["request_id"] and all(r["model_version"] == "7" for r in recs)


def test_score_endpoint_and_validation(client):
    ok = client.post("/score", json={"providers": [{"provider_id": "A", "features": {"f1": 2, "f2": 0}},
                                                   {"provider_id": "B", "features": {"f1": -2, "f2": 0}}]})
    assert ok.status_code == 200 and ok.json()["results"][0]["provider_id"] == "A"
    bad = client.post("/score", json={"providers": [{"provider_id": "A", "features": {"f1": 1}}]})
    assert bad.status_code == 422


def test_single_provider_lookup(client):
    assert client.get("/recommend/PRV001").status_code == 200
    assert client.get("/recommend/NOPE").status_code == 404
