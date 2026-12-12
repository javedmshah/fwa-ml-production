"""Standalone Dockerized FWA scorer (M3 containerization, T30).

Same output contract as the M1 Databricks App, but the model runs inside the container,
so it can be deployed anywhere Docker runs (laptop, VM, Cloud Run, ECS).

Endpoints
  GET  /health                    model version, feature count, cohort size
  GET  /recommendations?limit=20  rank the bundled cohort, return the top N
  POST /score                     score providers sent in the request body
  GET  /recommend/{provider_id}   score and rank of one provider in the cohort

Every response carries request_id, model_version and latency_ms. Every request is
written as one JSON line to stdout (container logs = telemetry for monitoring).

Scores rank providers for HUMAN review only. They are not fraud findings.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
SCORE_SEMANTICS = "higher = higher proxy-label risk rank; review-only, not a fraud finding"

log = logging.getLogger("fwa.scorer")
logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")


class Bundle:
    def __init__(self, model_dir: Path):
        self.model = joblib.load(model_dir / "model.joblib")
        self.meta = json.loads((model_dir / "metadata.json").read_text())
        self.features: list[str] = self.meta["features"]
        cohort_path = model_dir / "cohort.csv"
        self.cohort = pd.read_csv(cohort_path) if cohort_path.exists() else None
        if self.cohort is not None:
            missing = set(self.features) - set(self.cohort.columns)
            if missing:
                raise RuntimeError(f"cohort is missing model features: {sorted(missing)[:5]}")

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(frame[self.features].astype(float))[:, 1]


app = FastAPI(title="FWA provider scorer", version="1.0")
_bundle: Bundle | None = None


def bundle() -> Bundle:
    global _bundle
    if _bundle is None:
        try:
            _bundle = Bundle(MODEL_DIR)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"model not loaded: {exc}") from exc
    return _bundle


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(event: dict) -> None:
    log.info(json.dumps(event, default=str))


def _ranked(ids: pd.Series, scores: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"provider_id": ids.astype(str).values, "risk_score": scores})
    df = df.sort_values(["risk_score", "provider_id"], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def _rows(df: pd.DataFrame, b: Bundle, scored_at: str) -> list[dict]:
    return [{"rank": int(r.rank), "provider_id": r.provider_id, "risk_score": round(float(r.risk_score), 6),
             "model_version": str(b.meta["model_version"]), "scored_at_utc": scored_at,
             "dataset_snapshot_id": b.meta.get("dataset_snapshot_id"), "score_semantics": SCORE_SEMANTICS}
            for r in df.itertuples()]


@app.get("/health")
def health():
    b = bundle()
    return {"status": "ok", "model_name": b.meta.get("model_name"), "model_version": b.meta["model_version"],
            "algorithm": b.meta.get("algorithm"), "n_features": len(b.features),
            "cohort_size": 0 if b.cohort is None else int(len(b.cohort)), "git_sha": b.meta.get("git_sha")}


@app.get("/recommendations")
def recommendations(limit: int = Query(20, ge=1, le=500)):
    start, request_id, b = time.perf_counter(), uuid.uuid4().hex, bundle()
    if b.cohort is None:
        raise HTTPException(status_code=503, detail="no cohort bundled with this image")
    scored_at = _now()
    ranked = _ranked(b.cohort["Provider"], b.score(b.cohort)).head(limit)
    latency = round((time.perf_counter() - start) * 1000, 2)
    _log({"event": "recommendations", "request_id": request_id, "at_utc": scored_at, "limit": limit,
          "model_version": b.meta["model_version"], "providers_scored": int(len(b.cohort)),
          "top_ids": ranked["provider_id"].tolist(), "latency_ms": latency})
    return {"request_id": request_id, "providers_scored": int(len(b.cohort)), "latency_ms": latency,
            "recommendations": _rows(ranked, b, scored_at)}


@app.get("/recommend/{provider_id}")
def recommend_one(provider_id: str):
    b = bundle()
    if b.cohort is None:
        raise HTTPException(status_code=503, detail="no cohort bundled with this image")
    ranked = _ranked(b.cohort["Provider"], b.score(b.cohort))
    hit = ranked[ranked["provider_id"] == provider_id]
    if hit.empty:
        raise HTTPException(status_code=404, detail=f"provider {provider_id} not in cohort")
    return {"request_id": uuid.uuid4().hex, "cohort_size": int(len(ranked)), **_rows(hit, b, _now())[0]}


class ProviderIn(BaseModel):
    provider_id: str
    features: dict[str, float | None] = Field(..., description="Gold feature name -> value")


class ScoreRequest(BaseModel):
    providers: list[ProviderIn] = Field(..., min_length=1, max_length=10000)


@app.post("/score")
def score(req: ScoreRequest):
    start, request_id, b = time.perf_counter(), uuid.uuid4().hex, bundle()
    frame = pd.DataFrame([{**p.features, "Provider": p.provider_id} for p in req.providers])
    missing = [f for f in b.features if f not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"missing features: {missing[:10]}")
    scored_at = _now()
    ranked = _ranked(frame["Provider"], b.score(frame))
    latency = round((time.perf_counter() - start) * 1000, 2)
    _log({"event": "score", "request_id": request_id, "at_utc": scored_at, "n": int(len(frame)),
          "model_version": b.meta["model_version"], "latency_ms": latency})
    return {"request_id": request_id, "latency_ms": latency, "results": _rows(ranked, b, scored_at)}
