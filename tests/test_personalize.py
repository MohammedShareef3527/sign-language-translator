"""Personal calibration (ml/personalize.py). Run: python -m pytest tests -q"""
import json
from pathlib import Path

import numpy as np

from ml.features import FEATURES
from ml.personalize import Calibration, personal_probs, typical_spread

FIX = json.loads((Path(__file__).parent / "fixtures" / "personalize_parity.json").read_text())


def test_fixture_matches_current_python_code():
    # The frontend parity tests trust this fixture; it must reflect the code as it is now.
    # If this fails, re-run: python scripts/make_parity_fixtures.py
    for c in FIX["features"]:
        hands = [np.asarray(h, np.float32) for h in c["hands"]]
        if c["version"] == "single_hand_v1":
            hand = max(hands, key=lambda h: float(np.ptp(h[:, 0]) * np.ptp(h[:, 1])))
            got = FEATURES["single_hand_v1"](hand)
        else:
            got = FEATURES["two_hand_v1"](hands)
        assert np.allclose(got, c["expected"], atol=2e-4)
    p = FIX["personalize"]
    cal = Calibration.fit(p["calibration"]["X"], p["calibration"]["y"])
    assert abs(cal.tau - p["calibration"]["tau"]) < 1e-12
    for q in p["queries"]:
        assert np.allclose(personal_probs(q["x"], q["p_model"], p["classes"], cal), q["expected"], atol=1e-12)


def test_no_calibration_is_a_no_op():
    p = np.array([0.2, 0.5, 0.3])
    assert np.array_equal(personal_probs([0, 0], p, ["A", "B", "C"], None), p)


def test_close_samples_override_a_confident_wrong_model():
    cal = Calibration.fit([[0, 0], [0.1, 0], [0, 0.1], [5, 5], [5.1, 5], [5, 5.1]], ["C"] * 3 + ["O"] * 3)
    p = personal_probs([0.05, 0.05], [0.1, 0.85, 0.05], ["C", "O", "Q"], cal)
    assert p.argmax() == 0 and p[0] > 0.8
    assert abs(p.sum() - 1) < 1e-12


def test_far_from_all_samples_falls_back_to_the_model():
    cal = Calibration.fit([[0, 0], [0.1, 0], [0, 0.1]], ["C"] * 3)
    p_model = np.array([0.1, 0.85, 0.05])
    assert np.allclose(personal_probs([100, 100], p_model, ["C", "O", "Q"], cal), p_model, atol=1e-6)


def test_spread_has_a_floor_and_ignores_single_samples():
    assert typical_spread(np.zeros((3, 2)), np.array(["A"] * 3)) == 0.05
    assert typical_spread(np.zeros((1, 2)), np.array(["A"])) == 0.5
