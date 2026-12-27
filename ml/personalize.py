"""Personal calibration: adapt the shared letter model to one user's hands with a few samples per letter.

Reference implementation. The web app runs the identical algorithm in the browser
(frontend/src/lib/personalize.ts); tests/fixtures/personalize_parity.json, written by
scripts/make_parity_fixtures.py, keeps the two in step.

Method (no training step, nothing leaves the device):
  1. The user records a few frames per letter. Each frame becomes the same feature vector the
     shared model uses (ml.features, v1).
  2. `tau` = the typical distance from a calibration sample to its nearest same-letter neighbour, so
     distances are measured relative to how consistent this user's own samples are.
  3. For a new frame, each letter gets a distance in tau units: the mean of its `k` nearest calibration
     samples, capped at `d0`. A letter with no samples gets `d0` ("no evidence either way"). Capping
     matters: it lets calibration pull probability away from letters the user never calibrated,
     which is exactly where the shared model's worst errors go (e.g. a new signer's C read as O).
  4. Evidence is a Gaussian kernel, log q = -d^2 / 2, combined with the shared model by a weighted
     product: log p = (1 - w) log p_model + w log q, then normalised.
  5. If the frame is far from every calibration sample (nearest > `far` tau), the user is doing
     something they did not calibrate, so w fades linearly to 0 at 2 * far.

Parameters were chosen on the NITR proxy (docs/03-model-training.md, "Personal calibration");
re-check them once recordings from several people exist.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULTS = {"k": 3, "w": 0.7, "d0": 4.0, "far": 4.0}
MIN_TAU = 0.05
EPS = 1e-9


@dataclass
class Calibration:
    X: np.ndarray          # (n, d) feature vectors
    y: np.ndarray          # (n,) letter labels
    tau: float

    @classmethod
    def fit(cls, X, y) -> "Calibration":
        X = np.asarray(X, np.float64); y = np.asarray(y).astype(str)
        return cls(X, y, typical_spread(X, y))


def typical_spread(X: np.ndarray, y: np.ndarray) -> float:
    """Median distance from each sample to its nearest same-letter neighbour (floored at MIN_TAU)."""
    nn = []
    for c in sorted(set(y.tolist())):
        Z = X[y == c]
        if len(Z) < 2:
            continue
        D = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        nn.extend(D.min(1).tolist())
    return float(max(np.median(nn), MIN_TAU)) if nn else 0.5


def personal_probs(x, p_model, classes: list[str], cal: Calibration | None,
                   k: int = DEFAULTS["k"], w: float = DEFAULTS["w"],
                   d0: float = DEFAULTS["d0"], far: float = DEFAULTS["far"]) -> np.ndarray:
    """Fuse the shared model's probabilities with the user's calibration samples."""
    p_model = np.asarray(p_model, np.float64)
    if cal is None or len(cal.y) == 0:
        return p_model
    d_all = np.linalg.norm(cal.X - np.asarray(x, np.float64), axis=1) / cal.tau
    dist = np.full(len(classes), d0)
    for i, c in enumerate(classes):
        d = d_all[cal.y == c]
        if len(d):
            dist[i] = min(float(np.sort(d)[:k].mean()), d0)
    w_eff = w * float(np.clip((2 * far - d_all.min()) / far, 0.0, 1.0))
    logp = (1 - w_eff) * np.log(np.clip(p_model, EPS, 1.0)) + w_eff * (-0.5 * dist ** 2)
    p = np.exp(logp - logp.max())
    return p / p.sum()
