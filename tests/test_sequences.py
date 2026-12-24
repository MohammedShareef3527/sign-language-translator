"""Recording mode v2 (temporal sequences): format validation, limits and storage.
Run: python -m pytest tests -q"""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend import sequences as seq

client = TestClient(app_module.app)
FIX = Path(__file__).parent / "fixtures"
HAND = np.asarray(json.loads((FIX / "asl_now_samples.json").read_text())["samples"][0]["hand"], np.float64)


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "RECORDINGS_DIR", tmp_path)
    monkeypatch.setattr(app_module, "SEQUENCES_DIR", tmp_path / "sequences")
    monkeypatch.setattr(app_module, "RECORDINGS_ENABLED", True)
    return tmp_path


def frames(n=40, step=50.0, start=0.0, visible=lambda i: True, hands_per_frame=1):
    out = []
    for i in range(n):
        h = (HAND + [0.002 * i, 0.001 * i, 0]).round(5).tolist()  # the hand drifts a little, as in a real take
        out.append({"t": start + i * step, "hands": [h] * hands_per_frame if visible(i) else []})
    return out


def body(**over):
    b = {"schema": "signa.sequence/1", "lang": "asl", "label": "J", "signer": "P01", "setting": "Indoor · lamp",
         "consent": True, "tracked_hands": 1, "frames": frames()}
    b.update(over)
    return b


def post(b):
    return client.post("/api/sequences", json=b)


# ---------- valid recordings ----------

def test_valid_sequence_is_saved_with_server_computed_fields(isolated_storage):
    r = post(body())
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["frame_count"] == 40 and out["duration_ms"] == 1950.0 and out["visible_frames"] == 40
    assert out["kind"] == "motion"
    line = json.loads((isolated_storage / "sequences" / "asl" / "P01.jsonl").read_text().splitlines()[0])
    assert line["schema"] == "signa.sequence/1" and line["id"] == out["id"]
    assert line["label"] == "J" and line["signer"] == "P01" and line["consent"] is True
    assert len(line["frames"]) == 40 and len(line["frames"][0]["hands"][0]) == 21
    assert "video" not in json.dumps(line)  # landmarks only


def test_static_letters_and_isl_two_hands_and_handedness_are_accepted():
    r = post(body(label="A"))
    assert r.status_code == 200 and r.json()["kind"] == "static"
    f = frames(hands_per_frame=2)
    for fr in f:
        fr["handedness"] = ["Left", "Right"]
    r = post(body(lang="isl", label="B", tracked_hands=2, frames=f))
    assert r.status_code == 200, r.text


def test_brief_hand_loss_inside_limits_is_accepted():
    # 3 missing frames at 50 ms = a 200 ms gap, below the 500 ms limit; 92% visible.
    r = post(body(frames=frames(visible=lambda i: not 10 <= i < 13)))
    assert r.status_code == 200, r.text


def test_summary_counts_and_delete():
    ids = [post(body()).json()["id"] for _ in range(2)]
    post(body(label="Z"))
    s = client.get("/api/sequences/summary", params={"lang": "asl", "signer": "P01"}).json()
    assert s["counts"]["J"] == 2 and s["counts"]["Z"] == 1 and s["counts"]["A"] == 0
    assert s["recent"]["J"] == ids
    assert client.delete(f"/api/sequences/{ids[0]}", params={"lang": "asl", "signer": "P01"}).status_code == 200
    assert client.delete(f"/api/sequences/{ids[0]}", params={"lang": "asl", "signer": "P01"}).status_code == 404
    s = client.get("/api/sequences/summary", params={"lang": "asl", "signer": "P01"}).json()
    assert s["counts"]["J"] == 1 and s["recent"]["J"] == [ids[1]]


# ---------- invalid recordings ----------

@pytest.mark.parametrize("over,code", [
    ({"consent": False}, 400),
    ({"schema": "signa.sequence/2"}, 422),
    ({"label": "1"}, 400),                   # not a letter the model knows
    ({"label": "JJJ"}, 422),
    ({"lang": "bsl"}, 422),
    ({"signer": "../evil"}, 422),
    ({"signer": ""}, 422),
    ({"tracked_hands": 3}, 422),
    ({"setting": "x" * 61}, 422),
])
def test_bad_metadata_is_rejected(over, code):
    assert post(body(**over)).status_code == code


def test_missing_and_too_few_frames_are_rejected():
    b = body(); del b["frames"]
    assert post(b).status_code == 422
    assert post(body(frames=[])).status_code == 400
    assert post(body(frames=frames(n=5, step=200))).status_code == 400


def _bad_hand(mutate):
    f = frames()
    mutate(f[3]["hands"])
    return f


@pytest.mark.parametrize("mutate", [
    lambda hs: hs[0].pop(),                         # 20 points
    lambda hs: hs[0].__setitem__(4, [0.1, 0.2]),    # a point with 2 coordinates
    lambda hs: hs[0].__setitem__(4, [0.1, 0.2, 1e6]),  # out of range
    lambda hs: hs[0].__setitem__(4, ["a", 0.2, 0.0]),  # not a number
    lambda hs: hs.extend([hs[0], hs[0]]),           # 3 hands
])
def test_malformed_coordinates_are_rejected(mutate):
    assert post(body(frames=_bad_hand(mutate))).status_code == 422


def test_non_finite_coordinates_are_rejected():
    payload = json.dumps(body()).replace("0.0", "NaN", 1)
    r = client.post("/api/sequences", content=payload, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)


def test_more_hands_than_tracked_is_rejected():
    assert post(body(frames=frames(hands_per_frame=2))).status_code == 400


@pytest.mark.parametrize("f,why", [
    (frames(n=10, step=30), "too short"),
    (frames(n=170, step=40), "too long"),
    (frames(start=1000), "late start"),
    ([*frames(n=20), *frames(n=20)], "time goes backwards"),
    (frames(visible=lambda i: i % 2 == 0), "half the frames without a hand"),
    (frames(visible=lambda i: not 10 <= i < 25), "hand lost for 800 ms"),
])
def test_bad_timing_and_visibility_are_rejected(f, why):
    r = post(body(frames=f))
    assert r.status_code == 400, f"{why}: {r.status_code} {r.text}"


def test_too_many_frames_is_rejected():
    assert post(body(frames=frames(n=181, step=20))).status_code == 422


def test_handedness_must_match_hands():
    f = frames(); f[0]["handedness"] = ["Left", "Right"]
    assert post(body(frames=f)).status_code == 400
    f = frames(); f[0]["handedness"] = ["Up"]
    assert post(body(frames=f)).status_code == 422


# ---------- limits and switches ----------

def test_oversized_upload_is_refused_before_parsing(monkeypatch):
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 10_000)
    assert post(body()).status_code == 413
    # also without Content-Length (chunked)
    data = json.dumps(body()).encode()
    r = client.post("/api/sequences", content=iter([data[:5000], data[5000:]]), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_takes_per_letter_are_capped(monkeypatch):
    monkeypatch.setitem(seq.RULES, "max_takes_per_letter", 2)
    assert post(body()).status_code == 200 and post(body()).status_code == 200
    r = post(body())
    assert r.status_code == 507 and "already saved" in r.json()["detail"]
    assert post(body(label="Z")).status_code == 200


def test_disk_caps_apply_to_sequences_and_v1(monkeypatch, isolated_storage):
    monkeypatch.setattr(app_module, "MAX_SIGNER_FILE_BYTES", 1_000)
    assert post(body()).status_code == 507
    monkeypatch.setattr(app_module, "MAX_SIGNER_FILE_BYTES", 10_000_000)
    monkeypatch.setattr(app_module, "MAX_RECORDINGS_BYTES", 1_000)
    assert post(body()).status_code == 507
    monkeypatch.setattr(app_module, "MAX_RECORDINGS_BYTES", 100)  # smaller than one v1 frame
    v1 = {"lang": "asl", "signer": "T01", "setting": "", "label": "A", "consent": True, "frames": [[HAND.tolist()]]}
    assert client.post("/api/recordings", json=v1).status_code == 507
    assert not any(p.is_file() for p in isolated_storage.rglob("*"))


def test_everything_is_refused_when_recordings_are_off(monkeypatch):
    sid = post(body()).json()["id"]
    monkeypatch.setattr(app_module, "RECORDINGS_ENABLED", False)
    assert post(body()).status_code == 403
    assert client.get("/api/sequences/summary", params={"lang": "asl", "signer": "P01"}).status_code == 403
    assert client.delete(f"/api/sequences/{sid}", params={"lang": "asl", "signer": "P01"}).status_code == 403


def test_delete_validates_its_inputs():
    assert client.delete("/api/sequences/not-an-id", params={"lang": "asl", "signer": "P01"}).status_code == 400
    assert client.delete("/api/sequences/" + "a" * 32, params={"lang": "asl", "signer": "../x"}).status_code == 400


def test_frontend_rules_match_backend():
    front = json.loads((Path(__file__).parents[1] / "frontend" / "src" / "lib" / "sequenceRules.json").read_text())
    assert front == client.get("/api/sequences/rules").json() == seq.RULES


# ---------- loader for later training ----------

def test_saved_sequences_load_and_resample(isolated_storage):
    from ml.sequences import load_sequences, resample, summarize
    f = frames(n=30, step=66.7, visible=lambda i: i != 7)  # ~15 fps with one missing frame
    assert post(body(frames=f)).status_code == 200
    assert post(body(label="A", signer="P02")).status_code == 200
    recs = load_sequences("asl", root=isolated_storage / "sequences")
    assert len(recs) == 2 and {r["signer"] for r in recs} == {"P01", "P02"}
    j = next(r for r in recs if r["label"] == "J")
    t, hands, present = resample(j, fps=30)
    assert hands.shape == (len(t), 2, 21, 3) and present.shape == (len(t), 2)
    assert len(t) == int(j["duration_ms"] // (1000 / 30)) + 1
    assert present[:, 1].sum() == 0                       # one hand tracked for ASL
    assert 0 < present[:, 0].mean() < 1                    # the missing frame stays missing (no invented pose)
    s = summarize(recs)
    assert s["sequences"] == 2 and s["signers"] == 2 and s["by_letter"] == {"A": 1, "J": 1}
