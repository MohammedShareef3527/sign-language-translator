"""Backend API tests. Run: python -m pytest tests -q"""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as app_module

client = TestClient(app_module.app)
ASL_SAMPLES = json.loads((Path(__file__).parent / "fixtures" / "asl_now_samples.json").read_text())["samples"]


def test_health_lists_both_models():
    r = client.get("/api/health").json()
    assert set(r["models"]) == {"asl", "isl"}
    assert len(r["models"]["asl"]["classes"]) == 26


def test_predict_real_asl_sample_returns_probability_vector():
    # Training-distribution samples should be classified correctly (sanity check, not an accuracy claim).
    correct = 0
    for s in ASL_SAMPLES:
        r = client.post("/api/predict", json={"lang": "asl", "hands": [s["hand"]]})
        assert r.status_code == 200
        body = r.json()
        assert abs(sum(body["probs"]) - 1) < 1e-3
        assert body["label"] == body["classes"][int(np.argmax(body["probs"]))]
        correct += body["label"] == s["label"]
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


def test_recordings_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "RECORDINGS_DIR", tmp_path)
    monkeypatch.setattr(app_module, "RECORDINGS_ENABLED", False)
    frame = [np.zeros((21, 3)).tolist()]
    r = client.post("/api/recordings", json={"lang": "asl", "signer": "T01", "setting": "", "label": "A",
                                             "consent": True, "frames": [frame]})
    assert r.status_code == 403
    assert client.get("/api/recordings/summary", params={"lang": "asl", "signer": "T01"}).status_code == 403
    assert client.get("/api/health").json()["recordings"] is False
    assert not any(tmp_path.iterdir())


def test_feature_versions_are_rotation_and_scale_invariant_where_expected():
    from ml.features import FEATURES, joint_angles
    hand = np.random.default_rng(1).random((21, 3)).astype(np.float32)
    t = 0.4
    rot = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]], np.float32)
    moved = hand @ rot.T * 1.7 + 0.2
    assert np.allclose(joint_angles(hand), joint_angles(moved), atol=1e-4)
    assert FEATURES["single_hand_v2"](hand).shape == (92,)
    assert FEATURES["two_hand_v2"]([hand, moved]).shape == (190,)
    # v1 must stay byte-for-byte stable: saved models depend on it.
    assert FEATURES["single_hand_v1"](hand).shape == (73,) and FEATURES["two_hand_v1"]([hand]).shape == (152,)


def test_hand_landmarker_model_is_served():
    r = client.get("/models/hand_landmarker.task")
    assert r.status_code == 200 and len(r.content) > 1_000_000


# ---------- Serving the built frontend (single-page app fallback) ----------

@pytest.fixture(params=["with_404_page", "without_404_page"])
def spa(request, tmp_path, monkeypatch):
    """The app with a small stand-in frontend build mounted, as in production (CI has no frontend/dist).
    Run with and without a 404.html, because Starlette serves that page itself when it exists."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>Signa</title>")
    (dist / "assets" / "app.js").write_text("console.log('ok')")
    if request.param == "with_404_page":
        (dist / "404.html").write_text("<!doctype html><title>Not found</title>")
    routes = [r for r in app_module.app.router.routes if getattr(r, "name", None) != "frontend"]
    monkeypatch.setattr(app_module.app.router, "routes", routes)  # restored after the test
    app_module.mount_frontend(app_module.app, dist)
    return TestClient(app_module.app)


def test_client_routes_fall_back_to_index_html(spa):
    for path in ("/", "/translate", "/record/sequences", "/learn"):
        r = spa.get(path)
        assert r.status_code == 200 and "<title>Signa</title>" in r.text, path
    assert spa.get("/assets/app.js").text == "console.log('ok')"


def test_missing_files_are_real_404s_not_index_html(spa):
    r = spa.get("/assets/old-chunk-abc123.js")
    assert r.status_code == 404
    assert "<title>Signa</title>" not in r.text


def test_unknown_api_and_model_paths_return_json_404(spa):
    for path in ("/api", "/api/nope", "/models/nope.task"):
        r = spa.get(path)
        assert r.status_code == 404, path
        assert r.json() == {"detail": "Not Found"}, path


def test_api_404_details_are_kept_when_frontend_is_served(spa, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "SEQUENCES_DIR", tmp_path / "sequences")
    monkeypatch.setattr(app_module, "RECORDINGS_ENABLED", True)
    r = spa.delete("/api/sequences/" + "0" * 32, params={"lang": "asl", "signer": "nobody"})
    assert r.status_code == 404
    assert r.json() == {"detail": "recording not found"}


def test_oversized_prediction_is_refused_before_parsing():
    s = ASL_SAMPLES[0]
    assert client.post("/api/predict", json={"lang": "asl", "hands": [s["hand"]]}).status_code == 200
    huge = '{"lang": "asl", "hands": [' + ",".join(["[[0.1, 0.2, 0.3]]"] * 5000) + "]}"
    r = client.post("/api/predict", content=huge, headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    # Also without Content-Length (chunked): the body is counted as it arrives.
    r = client.post("/api/predict", content=iter([huge.encode()]), headers={"Content-Type": "application/json"})
    assert r.status_code == 413
