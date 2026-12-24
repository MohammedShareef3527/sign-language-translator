"""Signa backend: serves the trained letter classifiers and stores consented test recordings.

The browser runs MediaPipe hand tracking locally and sends only landmark coordinates here —
never video or images.

Run (from the project root):
    .venv/Scripts/python -m uvicorn backend.app:app --port 8000
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from ml.features import FEATURES

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RECORDINGS_DIR = ROOT / "data" / "recordings"
FRONTEND_DIST = ROOT / "frontend" / "dist"
HAND_LANDMARKER = MODELS_DIR / "mediapipe" / "hand_landmarker.task"

# Recording mode writes consented landmark files to local disk. Turn it off on public deployments
# (the Docker image does): SIGNA_RECORDINGS=off.
RECORDINGS_ENABLED = os.environ.get("SIGNA_RECORDINGS", "on").strip().lower() not in {"off", "0", "false", "no"}
SIGNER_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")

Lang = Literal["asl", "isl"]
Point = list[float]


class LoadedModel:
    def __init__(self, folder: str):
        meta = json.loads((MODELS_DIR / folder / "metadata.json").read_text())
        if meta["feature_version"] not in FEATURES:
            raise RuntimeError(f"{folder}: unknown feature_version {meta['feature_version']}")
        self.meta = meta
        self.model = joblib.load(MODELS_DIR / folder / "model.joblib")
        self.classes = [str(c) for c in self.model.classes_]
        self.feature_version = meta["feature_version"]
        self._features = FEATURES[self.feature_version]

    def featurize(self, hands: list[np.ndarray]) -> np.ndarray:
        if self.feature_version.startswith("single_hand"):
            # ASL letters are one-handed: use the largest (usually nearest/dominant) hand.
            hand = max(hands, key=lambda h: float(np.ptp(h[:, 0]) * np.ptp(h[:, 1])))
            return self._features(hand)
        return self._features(hands)


MODELS: dict[str, LoadedModel] = {"asl": LoadedModel("asl_letters"), "isl": LoadedModel("isl_letters")}

app = FastAPI(title="Signa", docs_url="/api/docs", openapi_url="/api/openapi.json")


def _validate_hands(hands: list[list[Point]]) -> list[list[Point]]:
    if not 1 <= len(hands) <= 2:
        raise ValueError("expected 1 or 2 hands")
    for h in hands:
        if len(h) != 21 or any(len(p) != 3 for p in h):
            raise ValueError("each hand must have 21 points of (x, y, z)")
        if not all(np.isfinite(v) and abs(v) < 10 for p in h for v in p):
            raise ValueError("landmark values out of range")
    return hands


class PredictRequest(BaseModel):
    lang: Lang
    hands: list[list[Point]]

    @field_validator("hands")
    @classmethod
    def _hands(cls, v):
        return _validate_hands(v)


class PredictResponse(BaseModel):
    classes: list[str]
    probs: list[float]
    label: str
    confidence: float
    server_ms: float


@app.get("/api/health")
def health():
    return {"status": "ok", "recordings": RECORDINGS_ENABLED,
            "models": {k: {"classes": m.classes, "model": m.meta["model"],
                           "feature_version": m.feature_version} for k, m in MODELS.items()}}


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t = time.perf_counter()
    m = MODELS[req.lang]
    hands = [np.asarray(h, dtype=np.float32) for h in req.hands]
    probs = m.model.predict_proba(m.featurize(hands)[None])[0]
    i = int(np.argmax(probs))
    return PredictResponse(classes=m.classes, probs=[round(float(p), 5) for p in probs], label=m.classes[i],
                           confidence=float(probs[i]), server_ms=round((time.perf_counter() - t) * 1000, 3))


class RecordingRequest(BaseModel):
    lang: Lang
    signer: str
    setting: str = Field(max_length=60)
    label: str = Field(min_length=1, max_length=2)
    consent: bool
    frames: list[list[list[Point]]] = Field(min_length=1, max_length=60)

    @field_validator("signer")
    @classmethod
    def _signer(cls, v: str) -> str:
        if not SIGNER_RE.match(v):
            raise ValueError("signer code: 1-24 letters, digits, - or _")
        return v

    @field_validator("frames")
    @classmethod
    def _frames(cls, frames):
        for f in frames:
            _validate_hands(f)
        return frames


def _require_recordings():
    if not RECORDINGS_ENABLED:
        raise HTTPException(403, "Recording mode is turned off on this server.")


@app.post("/api/recordings")
def save_recording(req: RecordingRequest):
    _require_recordings()
    if not req.consent:
        raise HTTPException(400, "consent is required to save recordings")
    if req.label not in MODELS[req.lang].classes:
        raise HTTPException(400, f"unknown label {req.label!r} for {req.lang}")
    out = RECORDINGS_DIR / req.lang / f"{req.signer}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    batch = uuid.uuid4().hex[:12]
    with out.open("a", encoding="utf-8") as f:
        for i, hands in enumerate(req.frames):
            f.write(json.dumps({"ts": ts, "batch": batch, "i": i, "lang": req.lang, "signer": req.signer,
                                "setting": req.setting, "label": req.label, "hands": hands}) + "\n")
    return {"saved": len(req.frames), "file": f"data/recordings/{req.lang}/{req.signer}.jsonl"}


@app.get("/api/recordings/summary")
def recording_summary(lang: Lang, signer: str):
    _require_recordings()
    if not SIGNER_RE.match(signer):
        raise HTTPException(400, "invalid signer code")
    counts = {c: 0 for c in MODELS[lang].classes}
    path = RECORDINGS_DIR / lang / f"{signer}.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                lab = json.loads(line)["label"]
                counts[lab] = counts.get(lab, 0) + 1
    return {"lang": lang, "signer": signer, "counts": counts}


@app.get("/models/hand_landmarker.task")
def hand_landmarker_model():
    return FileResponse(HAND_LANDMARKER, media_type="application/octet-stream",
                        headers={"Cache-Control": "public, max-age=604800"})


# Production: serve the built frontend, with client-side routes falling back to index.html.
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")

    @app.exception_handler(404)
    async def spa_fallback(request: Request, exc):
        if request.url.path.startswith(("/api", "/models")):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        return FileResponse(FRONTEND_DIST / "index.html")
