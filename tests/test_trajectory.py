"""Trajectory features and the motion-baseline evaluation (ml/trajectory.py, scripts/evaluate_motion_baseline.py).

All sequences here are SYNTHETIC: a real hand pose from tests/fixtures moved along a drawn path. They
check the code (invariances, resampling, missing frames, refusing to evaluate without enough
signers). They are not evidence that J/Z recognition works; that needs real recordings.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ml.trajectory import MIN_VISIBLE_FRAMES, TRAJ_DIM, build_dataset, trajectory_features

ROOT = Path(__file__).resolve().parents[1]
POSES = {s["label"]: np.asarray(s["hand"], np.float64)
         for s in json.loads((ROOT / "tests" / "fixtures" / "asl_now_samples.json").read_text())["samples"]}


def _path(kind: str, u: np.ndarray) -> np.ndarray:
    """2D offsets (in image units) along a stroke, u in [0, 1]."""
    if kind == "J":  # down, then hook to the left
        return np.stack([np.where(u < 0.6, 0, -0.08 * np.sin((u - 0.6) / 0.4 * np.pi / 2)),
                         np.where(u < 0.6, 0.15 * u / 0.6, 0.15 + 0.03 * np.sin((u - 0.6) / 0.4 * np.pi))], 1)
    if kind == "Z":  # right, down-left, right
        a, b = np.clip(u * 3, 0, 1), np.clip(u * 3 - 1, 0, 1)
        c = np.clip(u * 3 - 2, 0, 1)
        return np.stack([0.12 * a - 0.12 * b + 0.12 * c, 0.12 * b], 1)
    return np.zeros((len(u), 2))


def record(label, signer="P01", fps=30.0, dur_ms=2000, pose=None, shift=(0, 0), scale=1.0, drop=(), seed=0):
    rng = np.random.default_rng(seed)
    base = POSES[pose or {"J": "I", "Z": "D"}.get(label, label)]
    n = int(dur_ms / 1000 * fps) + 1
    t = np.arange(n) * 1000 / fps
    off = _path(label if label in ("J", "Z") else "static", t / t[-1])
    frames = []
    for i in range(n):
        h = base.copy()
        h[:, :2] = (h[:, :2] + off[i]) * scale + np.asarray(shift)
        h[:, 2] *= scale  # MediaPipe's z scales with the hand's size in the image, like x and y
        h[:, :2] += rng.normal(0, 0.0005, (21, 2))
        frames.append({"t": float(t[i]), "hands": [] if i in drop else [h.round(5).tolist()]})
    return {"schema": "signa.sequence/1", "label": label, "signer": signer, "frames": frames}


def test_feature_length_and_too_few_frames():
    assert trajectory_features(record("Z")).shape == (TRAJ_DIM,)
    sparse = record("Z", drop=set(range(1000)) - set(range(MIN_VISIBLE_FRAMES - 1)))
    assert trajectory_features(sparse) is None


def test_invariant_to_position_and_camera_distance():
    a = trajectory_features(record("J", seed=1))
    b = trajectory_features(record("J", seed=1, shift=(0.2, -0.1), scale=0.6))
    turning = slice(106, 108)  # total turning sums direction changes, so it stays noise-sensitive
    keep = np.ones(len(a), bool)
    keep[turning] = False
    assert np.allclose(a[keep], b[keep], atol=0.01)
    assert np.allclose(a[turning], b[turning], rtol=0.1)


def test_frame_rate_does_not_change_the_description_much():
    a = trajectory_features(record("Z", fps=30))
    b = trajectory_features(record("Z", fps=15))
    assert np.abs(a - b)[:96].max() < 0.25  # resampled path points


def test_frames_without_a_hand_are_skipped_not_zero_filled():
    full = trajectory_features(record("J"))
    gappy = trajectory_features(record("J", drop={5, 6, 7, 20, 21}))
    assert gappy is not None and np.abs(full - gappy)[:96].max() < 0.3


def test_movement_is_separated_from_holding_still():
    still, z = trajectory_features(record("D", pose="D")), trajectory_features(record("Z"))
    path_len = slice(96, 99)
    assert still[path_len].max() < 0.2 < z[path_len].max()


def _load_eval():
    spec = importlib.util.spec_from_file_location("evaluate_motion_baseline", ROOT / "scripts" / "evaluate_motion_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(root: Path, records):
    (root / "asl").mkdir(parents=True, exist_ok=True)
    by_signer = {}
    for r in records:
        by_signer.setdefault(r["signer"], []).append(r)
    for s, rs in by_signer.items():
        (root / "asl" / f"{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))


def test_evaluation_refuses_with_one_signer(tmp_path):
    ev = _load_eval()
    _write(tmp_path / "seq", [record(L, "P01", seed=i) for i, L in enumerate("JZIDJZID")])
    assert ev.evaluate("asl", root=tmp_path / "seq", out_dir=tmp_path / "out") is None
    assert not (tmp_path / "out").exists()


def test_evaluation_runs_leave_one_signer_out(tmp_path):
    ev = _load_eval()
    recs = [record(L, s, seed=k * 10 + i, shift=(0.05 * k, 0), scale=1 + 0.1 * k)
            for k, s in enumerate(["P01", "P02", "P03"]) for i, L in enumerate("JZIDJZID")]
    _write(tmp_path / "seq", recs)
    rep = ev.evaluate("asl", root=tmp_path / "seq", out_dir=tmp_path / "out")
    assert rep["signers"] == ["P01", "P02", "P03"] and rep["takes"] == 24
    assert [f["held_out"] for f in rep["folds"]] == ["P01", "P02", "P03"]
    assert rep["readiness"]["meets_minimum"] is False
    for name in ("static_frame_model", "trajectory_baseline"):
        assert set(rep[name]["motion_letters"]) == {"J", "Z"}
    # The synthetic strokes are trivially different, so the pipeline must separate them.
    assert rep["trajectory_baseline"]["motion_letters"]["Z"]["recall"] == 1.0
    assert (tmp_path / "out" / "motion_baseline_asl.json").exists()


@pytest.mark.parametrize("lang", ["isl"])
def test_no_movement_letters_means_nothing_to_evaluate(tmp_path, lang):
    assert _load_eval().evaluate(lang, root=tmp_path, out_dir=tmp_path / "out") is None


def test_build_dataset_drops_unusable_takes():
    X, y, g, kept = build_dataset([record("Z"), record("J", drop=set(range(1000)))])
    assert X.shape == (1, TRAJ_DIM) and list(y) == ["Z"] and len(kept) == 1
