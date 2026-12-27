"""The browser copies of the classifiers (frontend/public/classifiers) must match models/*.

Fails after a retrain until `python scripts/export_browser_models.py` is run again.
"""
import base64
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from ml.features import FEATURES

ROOT = Path(__file__).resolve().parents[1]


def dec(t):
    return np.frombuffer(base64.b64decode(t["data"]), dtype="<f4").reshape(t["shape"])


@pytest.mark.parametrize("folder", ["asl_letters", "isl_letters"])
def test_export_is_current(folder):
    doc = json.loads((ROOT / "frontend" / "public" / "classifiers" / f"{folder}.json").read_text())
    src = ROOT / "models" / folder / "model.joblib"
    assert doc["format"] == "signa.classifier/1"
    assert doc["source"]["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest(), "re-run scripts/export_browser_models.py"
    meta = json.loads((ROOT / "models" / folder / "metadata.json").read_text())
    assert doc["feature_version"] == meta["feature_version"] and doc["classes"] == meta["classes"]


def test_export_reproduces_predict_proba():
    doc = json.loads((ROOT / "frontend" / "public" / "classifiers" / "asl_letters.json").read_text())
    pipe = joblib.load(ROOT / "models" / "asl_letters" / "model.joblib")
    samples = json.loads((ROOT / "tests" / "fixtures" / "asl_now_samples.json").read_text())["samples"]
    X = np.stack([FEATURES[doc["feature_version"]](np.asarray(s["hand"], np.float32)) for s in samples]).astype(np.float64)
    h = (X - dec(doc["scaler"]["mean"])) / dec(doc["scaler"]["scale"])
    for layer in doc["layers"]:
        h = h @ dec(layer["W"]) + dec(layer["b"])
        h = np.maximum(h, 0) if layer["activation"] == "relu" else h
    p = np.exp(h - h.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    assert np.abs(p - pipe.predict_proba(X)).max() < 1e-4
