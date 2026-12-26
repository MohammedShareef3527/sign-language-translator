"""scripts/evaluate_recordings.py end to end, on a temporary folder.

The "recordings" are real ASL-NOW frames from tests/fixtures (training data, with small noise) filed
under two made-up signer codes. This checks the evaluation plumbing only: the numbers it produces
are not a measure of anything, because the model was trained on these frames.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = json.loads((ROOT / "tests" / "fixtures" / "asl_now_samples.json").read_text())["samples"]


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_recordings", ROOT / "scripts" / "evaluate_recordings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(root: Path, signers):
    rng = np.random.default_rng(0)
    (root / "asl").mkdir(parents=True)
    for signer in signers:
        with (root / "asl" / f"{signer}.jsonl").open("w", encoding="utf-8") as f:
            for s in SAMPLES:
                for i in range(3):
                    hand = (np.asarray(s["hand"]) + rng.normal(0, 0.002, (21, 3))).round(5).tolist()
                    f.write(json.dumps({"ts": "x", "batch": "b", "i": i, "lang": "asl", "signer": signer,
                                        "setting": "test", "label": s["label"], "hands": [hand]}) + "\n")


def test_report_includes_calibration_and_leave_one_signer_out(tmp_path):
    ev = _load_script()
    _write(tmp_path / "rec", ["P01", "P02"])
    report = ev.evaluate("asl", root=tmp_path / "rec", out_dir=tmp_path / "out", plot=False)
    assert report["frames"] == 2 * 3 * len(SAMPLES)
    assert report["signers"] == ["P01", "P02"]
    assert set(report["by_signer"]) == {"P01", "P02"}
    c = report["calibration"]
    assert 0 <= c["shipped_model"]["ece"] <= 1
    loso = c["leave_one_signer_out_temperature"]
    assert [f["held_out"] for f in loso["folds"]] == ["P01", "P02"]
    # Temperature scaling never changes which letter wins.
    for f in loso["folds"]:
        assert f["before"]["accuracy"] == f["after"]["accuracy"]
    assert json.loads((tmp_path / "out" / "recordings_asl.json").read_text())["frames"] == report["frames"]


def test_single_signer_gets_no_temperature_estimate(tmp_path):
    ev = _load_script()
    _write(tmp_path / "rec", ["P01"])
    report = ev.evaluate("asl", root=tmp_path / "rec", out_dir=tmp_path / "out", plot=False)
    assert report["calibration"]["leave_one_signer_out_temperature"] is None


def test_no_recordings_is_reported_not_crashed(tmp_path):
    ev = _load_script()
    assert ev.evaluate("isl", root=tmp_path / "none", out_dir=tmp_path / "out", plot=False) is None
