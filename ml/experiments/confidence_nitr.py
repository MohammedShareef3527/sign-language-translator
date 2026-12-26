"""Experiment: how well does the shipped ASL model's confidence match its accuracy on an unseen signer?

NITR (CC BY 4.0) is the only data from a different signer and camera in this project: 485 usable
frames, 7 letters, 438 of them C. One signer means a temperature cannot be *validated* here (that
needs leave-one-signer-out on recordings: scripts/evaluate_recordings.py). This script measures the
current miscalibration, and reports the in-sample optimal temperature only as an upper bound on what
temperature scaling could do for this one signer. It is not applied anywhere.

Usage: python -m ml.experiments.confidence_nitr
Writes reports/experiments/confidence_nitr.json
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from ml import calibration as cal
from ml.datasets import load_extracted
from ml.features import single_hand_features

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "experiments" / "confidence_nitr.json"


def main():
    model = joblib.load(ROOT / "models" / "asl_letters" / "model.joblib")
    classes = [str(c) for c in model.classes_]
    hands, y, _ = load_extracted("nitr_landmarks.npz")
    X = np.stack([single_hand_features(h[0]) for h in hands]).astype(np.float64)
    P = model.predict_proba(X)
    y_idx = np.array([classes.index(str(c)) for c in y])

    before = cal.summary(P, y_idx)
    rel = cal.reliability(P, y_idx)
    T = cal.fit_temperature(P, y_idx)
    in_sample = cal.summary(cal.apply_temperature(P, T), y_idx)
    no_c = y != "C"
    report = {
        "data": {"frames": int(len(y)), "letters": {c: int((y == c).sum()) for c in sorted(set(y.tolist()))}},
        "shipped_model": before, "reliability_bins": rel["bins"],
        "shipped_model_without_C": cal.summary(P[no_c], y_idx[no_c]),
        "in_sample_temperature_upper_bound": {"T": T, "after": in_sample,
                                              "note": "fitted and scored on the same single signer: optimistic, not deployable"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    g = before["gate"]
    print(f"NITR {len(y)} frames: accuracy {before['accuracy']:.3f}, ECE {before['ece']:.3f}, NLL {before['nll']:.2f}")
    print(f"  gate 0.8: keeps {g['kept_fraction']:.1%}, accepted&wrong {g['accepted_wrong']:.1%} of frames, accuracy on kept {g['accuracy_on_kept']:.3f}")
    for b in rel["bins"]:
        print(f"  conf {b['range'][0]:.1f}-{b['range'][1]:.1f}: n={b['n']:3d} accuracy {b['accuracy']:.2f} vs confidence {b['mean_confidence']:.2f}")
    a = in_sample["gate"]
    print(f"  in-sample T={T:.2f} (upper bound only): ECE {in_sample['ece']:.3f}, gate keeps {a['kept_fraction']:.1%}, accepted&wrong {a['accepted_wrong']:.1%}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
