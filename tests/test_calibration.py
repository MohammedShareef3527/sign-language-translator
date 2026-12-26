"""Temperature scaling and calibration metrics (ml/calibration.py).

These use synthetic probabilities with a known answer, to check the maths. They say nothing about
how well calibrated the real models are; that needs recordings from unseen signers.
"""
import numpy as np

from ml import calibration as cal


def _synthetic(n=4000, k=5, true_T=1.0, seed=0):
    """Labels drawn from softmax(logits); the reported probabilities are softmax(logits * true_T),
    i.e. overconfident by a factor true_T, so the right correction is T = true_T."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 2.0, size=(n, k))
    p_true = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in p_true])
    reported = cal.apply_temperature(p_true, 1.0 / true_T)
    return reported, y


def test_temperature_keeps_argmax_and_normalisation():
    p, _ = _synthetic(n=200)
    for T in (0.5, 1.0, 3.0):
        q = cal.apply_temperature(p, T)
        assert np.allclose(q.sum(1), 1.0)
        assert (q.argmax(1) == p.argmax(1)).all()
    assert np.allclose(cal.apply_temperature(p, 1.0), p, atol=1e-9)


def test_fit_recovers_known_overconfidence():
    p, y = _synthetic(true_T=2.5)
    T = cal.fit_temperature(p, y)
    assert 2.2 < T < 2.8
    assert cal.nll(cal.apply_temperature(p, T), y) < cal.nll(p, y)


def test_well_calibrated_input_needs_no_temperature_and_has_small_ece():
    p, y = _synthetic(true_T=1.0)
    assert 0.9 < cal.fit_temperature(p, y) < 1.1
    assert cal.reliability(p, y)["ece"] < 0.03


def test_overconfidence_shows_up_in_ece_and_the_gate():
    p, y = _synthetic(true_T=3.0)
    before = cal.summary(p, y)
    after = cal.summary(cal.apply_temperature(p, cal.fit_temperature(p, y)), y)
    assert before["ece"] > 0.1 and after["ece"] < before["ece"] / 2
    assert after["accuracy"] == before["accuracy"]
    # Overconfident outputs pass the gate while wrong more often; calibrated ones less so.
    assert after["gate"]["accepted_wrong"] < before["gate"]["accepted_wrong"]


def test_leave_one_signer_out_needs_two_signers_and_never_fits_on_the_held_out_one():
    p, y = _synthetic(n=600, true_T=2.0)
    assert cal.leave_one_group_out(p, y, np.array(["s1"] * 600)) is None
    groups = np.array(["s1"] * 300 + ["s2"] * 300)
    out = cal.leave_one_group_out(p, y, groups)
    assert out["signers"] == ["s1", "s2"]
    for fold in out["folds"]:
        other = groups != fold["held_out"]
        assert abs(fold["T"] - cal.fit_temperature(p[other], y[other])) < 1e-9
    assert out["pooled_after"]["nll"] < out["pooled_before"]["nll"]


def test_reliability_bins_cover_every_frame():
    p, y = _synthetic(n=500)
    rel = cal.reliability(p, y, n_bins=10)
    assert sum(b["n"] for b in rel["bins"]) == 500
