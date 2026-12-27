"""Write tests/fixtures/personalize_parity.json: Python reference values that the browser code must match.

The frontend ports ml/features.py (v1) and ml/personalize.py to TypeScript. Its tests
(frontend/src/lib/features.test.ts, personalize.test.ts) recompute these values and compare.
Re-run after changing either Python module:  python scripts/make_parity_fixtures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.datasets import load_extracted  # noqa: E402
from ml.features import single_hand_features, two_hand_features  # noqa: E402
from ml.personalize import DEFAULTS, Calibration, personal_probs  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "personalize_parity.json"
r6 = lambda a: np.round(np.asarray(a, np.float64), 6).tolist()


def largest(hands):
    return max(hands, key=lambda h: float(np.ptp(h[:, 0]) * np.ptp(h[:, 1])))


def main():
    asl = json.loads((ROOT / "tests" / "fixtures" / "asl_now_samples.json").read_text())["samples"]
    asl_hands = [np.asarray(s["hand"], np.float32) for s in asl]

    features = []
    for h in asl_hands[:4]:
        features.append({"version": "single_hand_v1", "hands": r6([h]), "expected": r6(single_hand_features(h))})
    # Two hands given to the one-handed model: it must read the larger one.
    small = (asl_hands[5] - asl_hands[5][0]) * 0.5 + asl_hands[5][0]
    pair = [small, asl_hands[4]]
    features.append({"version": "single_hand_v1", "hands": r6(pair), "expected": r6(single_hand_features(largest(pair)))})
    isl_h, _, _ = load_extracted("isl_viit_letters.npz")
    one = next(h for h in isl_h if len(h) == 1)
    twos = [h for h in isl_h if len(h) == 2][:3]
    for hs in [one, *twos]:
        hs = [np.asarray(h, np.float32) for h in hs]
        features.append({"version": "two_hand_v1", "hands": r6(hs), "expected": r6(two_hand_features(hs))})

    # Personalisation: calibrate on 3 NITR frames per letter, query other frames plus a far-away one.
    model = joblib.load(ROOT / "models" / "asl_letters" / "model.joblib")
    classes = [str(c) for c in model.classes_]
    nh, ny, _ = load_extracted("nitr_landmarks.npz")
    X = np.stack([single_hand_features(h[0]) for h in nh]).astype(np.float64)
    rng = np.random.default_rng(0)
    cal_idx = np.concatenate([rng.choice(np.flatnonzero(ny == c), 3, replace=False)
                              for c in sorted(set(ny.tolist())) if (ny == c).sum() > 3])
    rest = np.setdiff1d(np.arange(len(ny)), cal_idx)
    q_idx = rng.choice(rest, 8, replace=False)
    cal = Calibration.fit(X[cal_idx], ny[cal_idx])
    queries = []
    for i in q_idx:
        p = model.predict_proba(X[i][None])[0]
        queries.append({"x": X[i].tolist(), "p_model": p.tolist(), "expected": personal_probs(X[i], p, classes, cal).tolist()})
    far_x = X[q_idx[0]] + 50.0  # nowhere near any calibration sample: calibration must switch itself off
    p = model.predict_proba(X[q_idx[0]][None])[0]
    queries.append({"x": far_x.tolist(), "p_model": p.tolist(), "expected": personal_probs(far_x, p, classes, cal).tolist()})

    OUT.write_text(json.dumps({
        "about": "Reference values from ml/features.py and ml/personalize.py for the frontend parity tests. "
                 "Landmarks come from ASL-NOW (MIT), the VIIT ISL dataset (CC BY 4.0) and NITR (CC BY 4.0); "
                 "see data/ATTRIBUTION.md. Regenerate: python scripts/make_parity_fixtures.py",
        "features": features,
        "personalize": {"defaults": DEFAULTS, "classes": classes, "calibration": {
            "X": X[cal_idx].tolist(), "y": ny[cal_idx].tolist(), "tau": cal.tau}, "queries": queries},
    }))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB): {len(features)} feature cases, {len(queries)} personalisation queries")


if __name__ == "__main__":
    main()
