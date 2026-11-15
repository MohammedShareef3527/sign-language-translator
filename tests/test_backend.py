"""Backend API tests. Run: python -m pytest tests -q"""
import json
import shutil

import numpy as np
from fastapi.testclient import TestClient

from backend import app as app_module
from ml.datasets import load_asl_now

client = TestClient(app_module.app)


def test_health_lists_both_models():
    r = client.get("/api/health").json()
    assert set(r["models"]) == {"asl", "isl"}
    assert len(r["models"]["asl"]["classes"]) == 26


def test_predict_real_asl_sample_returns_probability_vector():
    hands, y, _ = load_asl_now()
    # A training-distribution sample should be classified correctly (sanity check, not an accuracy claim).
    correct = 0
    for i in range(0, len(y), 200):
        r = client.post("/api/predict", json={"lang": "asl", "hands": [hands[i][0].tolist()]})
        assert r.status_code == 200
        body = r.json()
        assert abs(sum(body["probs"]) - 1) < 1e-3
        assert body["label"] == body["classes"][int(np.argmax(body["probs"]))]
        correct += body["label"] == y[i]
    assert correct >= 9  # of 11 samples


def test_predict_isl_accepts_two_hands():
    hand = np.random.default_rng(0).random((21, 3)).tolist()
    r = client.post("/api/predict", json={"lang": "isl", "hands": [hand, hand]})
    assert r.status_code == 200 and len(r.json()["classes"]) == 26


def test_predict_rejects_malformed_input():
    assert client.post("/api/predict", json={"lang": "asl", "hands": []}).status_code == 422
    assert client.post("/api/predict", json={"lang": "asl", "hands": [[[0, 0, 0]] * 20]}).status_code == 422
    assert client.post("/api/predict", json={"lang": "xsl", "hands": [[[0, 0, 0]] * 21]}).status_code == 422
    assert client.post("/api/predict", json={"lang": "asl", "hands": [[[1e9, 0, 0]] * 21]}).status_code == 422


def test_recordings_require_consent_and_are_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "RECORDINGS_DIR", tmp_path)
    frame = [np.zeros((21, 3)).tolist()]
    base = {"lang": "asl", "signer": "T01", "setting": "test", "label": "A", "frames": [frame, frame]}
    assert client.post("/api/recordings", json={**base, "consent": False}).status_code == 400
    assert client.post("/api/recordings", json={**base, "consent": True, "signer": "../evil"}).status_code == 422
    assert client.post("/api/recordings", json={**base, "consent": True, "label": "1"}).status_code == 400
    r = client.post("/api/recordings", json={**base, "consent": True})
    assert r.status_code == 200 and r.json()["saved"] == 2
    lines = (tmp_path / "asl" / "T01.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["label"] == "A"
    s = client.get("/api/recordings/summary", params={"lang": "asl", "signer": "T01"}).json()
    assert s["counts"]["A"] == 2 and s["counts"]["B"] == 0


def test_hand_landmarker_model_is_served():
    r = client.get("/models/hand_landmarker.task")
    assert r.status_code == 200 and len(r.content) > 1_000_000
