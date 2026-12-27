"""Confidence calibration: temperature scaling and the metrics needed to judge it.

The app accepts a letter only when the model is ≥ 80% confident, so that number has to mean
something. On the one unseen-signer set available (NITR) the ASL model is overconfident: 28% of the
frames it is ≥ 80% sure about are wrong. Temperature scaling divides the log-probabilities by a
single number T before the softmax: T > 1 softens overconfident outputs. It never changes which
letter ranks first, so accuracy is unchanged; only the confidence (and so the gate) moves.

**Nothing here changes the shipped models.** T must be fitted on signers the model never saw and
judged on *other* unseen signers (leave-one-signer-out, `scripts/evaluate_recordings.py`). Until
recordings from several signers exist, no temperature is applied in the app.

Works on probabilities from any classifier (log-probabilities stand in for logits; for logistic
regression and the softmax MLP they are the logits up to a per-row constant, which the softmax ignores).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    """Rescale class probabilities (n, k) by temperature T; rows still sum to 1, argmax unchanged."""
    z = np.log(np.clip(np.asarray(probs, np.float64), EPS, 1.0)) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, y_idx: np.ndarray) -> float:
    """Mean negative log-likelihood of the true classes."""
    p = np.asarray(probs)[np.arange(len(y_idx)), y_idx]
    return float(-np.mean(np.log(np.clip(p, EPS, 1.0))))


def brier(probs: np.ndarray, y_idx: np.ndarray) -> float:
    """Mean squared error between the probability vector and the one-hot truth."""
    onehot = np.zeros_like(probs, dtype=np.float64)
    onehot[np.arange(len(y_idx)), y_idx] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def reliability(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> dict:
    """Expected calibration error (ECE), max calibration error and the per-bin table behind them.

    Frames are binned by top-class confidence; in a calibrated model, accuracy in each bin equals
    its mean confidence. ECE is the frame-weighted mean gap.
    """
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_idx
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins, ece, mce = [], 0.0, 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if not k.any():
            continue
        acc, mean_conf = float(correct[k].mean()), float(conf[k].mean())
        gap = abs(acc - mean_conf)
        ece += gap * k.mean()
        mce = max(mce, gap)
        bins.append({"range": [round(float(lo), 2), round(float(hi), 2)], "n": int(k.sum()),
                     "accuracy": acc, "mean_confidence": mean_conf})
    return {"ece": float(ece), "mce": float(mce), "bins": bins}


def gate_outcomes(probs: np.ndarray, y_idx: np.ndarray, gate: float = 0.8) -> dict:
    """What the app's confidence gate would do: share of frames accepted right, accepted wrong."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_idx
    kept = conf >= gate
    return {"gate": gate, "kept_fraction": float(kept.mean()),
            "accepted_correct": float((kept & correct).mean()),
            "accepted_wrong": float((kept & ~correct).mean()),
            "accuracy_on_kept": float(correct[kept].mean()) if kept.any() else None}


def fit_temperature(probs: np.ndarray, y_idx: np.ndarray, lo: float = 0.05, hi: float = 20.0) -> float:
    """The T in [lo, hi] that minimises NLL on (probs, y_idx).

    NLL is unimodal in log T for this one-parameter family, so a coarse log-spaced grid followed by
    golden-section refinement is enough and needs no optimiser dependency.
    """
    y_idx = np.asarray(y_idx)
    f = lambda logt: nll(apply_temperature(probs, float(np.exp(logt))), y_idx)
    grid = np.linspace(np.log(lo), np.log(hi), 41)
    vals = [f(g) for g in grid]
    i = int(np.argmin(vals))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(60):
        if f(c) < f(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return float(np.exp((a + b) / 2))


def summary(probs: np.ndarray, y_idx: np.ndarray, gate: float = 0.8) -> dict:
    rel = reliability(probs, y_idx)
    return {"n": int(len(y_idx)), "accuracy": float(np.mean(probs.argmax(1) == y_idx)),
            "nll": nll(probs, y_idx), "brier": brier(probs, y_idx), "ece": rel["ece"], "mce": rel["mce"],
            "gate": gate_outcomes(probs, y_idx, gate)}


def leave_one_group_out(probs: np.ndarray, y_idx: np.ndarray, groups: np.ndarray, gate: float = 0.8) -> dict | None:
    """Honest estimate of what temperature scaling would do for a *new* signer.

    For each signer: fit T on all other signers, apply it to this signer, compare with T = 1.
    Needs at least 2 signers; returns None otherwise (a T fitted and judged on the same people
    says nothing about new users).
    """
    groups = np.asarray(groups)
    names = sorted(set(groups.tolist()))
    if len(names) < 2:
        return None
    folds, before_all, after_all, y_all = [], [], [], []
    for g in names:
        test, train = groups == g, groups != g
        T = fit_temperature(probs[train], y_idx[train])
        before, after = probs[test], apply_temperature(probs[test], T)
        folds.append({"held_out": g, "T": T, "before": summary(before, y_idx[test], gate),
                      "after": summary(after, y_idx[test], gate)})
        before_all.append(before), after_all.append(after), y_all.append(y_idx[test])
    yb = np.concatenate(y_all)
    return {"signers": names, "folds": folds,
            "pooled_before": summary(np.concatenate(before_all), yb, gate),
            "pooled_after": summary(np.concatenate(after_all), yb, gate)}
