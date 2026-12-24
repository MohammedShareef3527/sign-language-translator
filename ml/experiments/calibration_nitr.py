"""Experiment: does personal calibration help on a signer the shared ASL model never saw?

NITR (CC BY 4.0) is the only data from a different signer and camera in this project. MediaPipe
finds hands in only 7 of its letters (C 438, G 19, S 13, J 6, E 4, Z 4, B 1 frames), so this is a
small, lopsided test: treat it as a proxy until recordings from several people exist.

Protocol, repeated over `REPEATS` random draws:
  - for every letter with more than `shots` frames, `shots` random frames become calibration samples;
  - all other frames of the 7 letters are the test set (never used for calibration);
  - the shared model alone ("before") and the fused model ("after") are scored on the same frames.
Reported: accuracy, macro recall over present letters (each letter counts equally, so C does not
dominate), and the share of frames that pass the app's 0.8 confidence gate with the right letter.

Caveat: calibration and test frames come from the same photo session, which is also how a user
calibrates and then signs, but it is optimistic about later sessions in different light.

Usage: python -m ml.experiments.calibration_nitr
Writes reports/experiments/calibration_nitr.json
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from ml.datasets import load_extracted
from ml.features import single_hand_features
from ml.personalize import DEFAULTS, Calibration, personal_probs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "experiments" / "calibration_nitr.json"
REPEATS = 30
GATE = 0.8


def score(y, P, classes, present):
    pred = np.array(classes)[P.argmax(1)]
    conf = P.max(1)
    recall = [float(np.mean(pred[y == c] == c)) for c in present if (y == c).any()]
    return {"accuracy": float(np.mean(pred == y)), "macro_recall": float(np.mean(recall)),
            "accepted_correct": float(np.mean((pred == y) & (conf >= GATE))),
            "accepted_wrong": float(np.mean((pred != y) & (conf >= GATE)))}


def main():
    model = joblib.load(ROOT / "models" / "asl_letters" / "model.joblib")
    classes = [str(c) for c in model.classes_]
    hands, y, _ = load_extracted("nitr_landmarks.npz")
    X = np.stack([single_hand_features(h[0]) for h in hands]).astype(np.float64)
    P = model.predict_proba(X)
    present = sorted(set(y.tolist()))
    print("NITR frames per letter:", {c: int((y == c).sum()) for c in present})

    report = {"letters": {c: int((y == c).sum()) for c in present}, "defaults": DEFAULTS, "results": []}
    # Grid kept small on purpose: NITR is tiny, so a large search would just fit this one signer.
    for shots in (3, 5, 10):
        for w in (0.5, DEFAULTS["w"], 0.9):
            before, after, n_cal = [], [], []
            for r in range(REPEATS):
                rng = np.random.default_rng(r)
                cal_idx = np.concatenate([rng.choice(np.flatnonzero(y == c), shots, replace=False)
                                          for c in present if (y == c).sum() > shots])
                test = np.setdiff1d(np.arange(len(y)), cal_idx)
                cal = Calibration.fit(X[cal_idx], y[cal_idx])
                Pf = np.stack([personal_probs(X[i], P[i], classes, cal, w=w) for i in test])
                before.append(score(y[test], P[test], classes, present))
                after.append(score(y[test], Pf, classes, present))
                n_cal.append(len(set(y[cal_idx].tolist())))
            mean = lambda rows, k: float(np.mean([m[k] for m in rows]))
            row = {"shots": shots, "w": w, "calibrated_letters": float(np.mean(n_cal)),
                   "before": {k: mean(before, k) for k in before[0]},
                   "after": {k: mean(after, k) for k in after[0]}}
            report["results"].append(row)
            b, a = row["before"], row["after"]
            print(f"shots={shots:2d} w={w}: acc {b['accuracy']:.3f} -> {a['accuracy']:.3f} | "
                  f"macro recall {b['macro_recall']:.3f} -> {a['macro_recall']:.3f} | "
                  f"accepted&correct {b['accepted_correct']:.3f} -> {a['accepted_correct']:.3f} | "
                  f"accepted&wrong {b['accepted_wrong']:.3f} -> {a['accepted_wrong']:.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
