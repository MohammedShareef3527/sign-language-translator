"""Trajectory features for movement letters (ASL J and Z), from temporal recordings (signa.sequence/1).

This is the *baseline* the upgrade plan asks for before any recurrent model: a fixed-length
description of how the hand moves, fed to a linear classifier. A GRU/LSTM is only worth building if
it beats this on signers held out of training, and neither can be judged without real recordings.

Per take:
  1. keep frames with a hand; per frame use the largest hand (the rule the live app uses for ASL);
  2. track the wrist, index tip (Z is drawn with the index) and pinky tip (J with the pinky);
  3. express them relative to the first frame's wrist, scaled by the median palm size, so position
     in the image and distance from the camera drop out;
  4. smooth over time (moving average of SMOOTH_FRAMES frames: landmark jitter otherwise adds up
     to a sizeable "path" for a hand held still), linearly resample the visible span to N_STEPS
     time steps (device frame rates differ), and subtract each point's start so only movement remains;
  5. add path length, net displacement, extent and turning of the tracked points, plus the mean
     static handshape (the 73 single-hand features), since J starts from I and Z from a pointing hand.

Not handled (documented limitations): left-handed signers trace mirrored paths (no mirroring is
applied, because MediaPipe's handedness label is unverified in this project), and ISL, whose letters
are all treated as static until an ISL signer confirms which ones move.
"""
from __future__ import annotations

import numpy as np

from ml.features import SINGLE_DIM, single_hand_features

WRIST, MIDDLE_MCP = 0, 9
MOTION_POINTS = (0, 8, 20)  # wrist, index tip, pinky tip
N_STEPS = 16
MIN_VISIBLE_FRAMES = 4
SMOOTH_FRAMES = 5
STILL_STEP = 0.02  # palm sizes per resampled step: smaller steps don't count as moving (turning)
TRAJ_DIM = N_STEPS * len(MOTION_POINTS) * 2 + 3 + 3 + 4 + 2 + SINGLE_DIM  # 96 + 12 + 73 = 181


def _area(hand: np.ndarray) -> float:
    return float(np.ptp(hand[:, 0]) * np.ptp(hand[:, 1]))


def dominant_hand_track(record: dict) -> tuple[np.ndarray, np.ndarray]:
    """Times (n,) and hands (n, 21, 3) of the frames that have a hand, largest hand per frame."""
    ts, hands = [], []
    for f in record["frames"]:
        if f["hands"]:
            hs = [np.asarray(h, np.float64) for h in f["hands"]]
            hands.append(max(hs, key=_area))
            ts.append(float(f["t"]))
    if not ts:
        return np.zeros(0), np.zeros((0, 21, 3))
    return np.asarray(ts), np.stack(hands)


def _smooth(P: np.ndarray, k: int = SMOOTH_FRAMES) -> np.ndarray:
    """Centred moving average along time (axis 0), edges padded with the end values."""
    if len(P) < 3 or k < 2:
        return P
    k = min(k, len(P))
    pad = np.concatenate([np.repeat(P[:1], k // 2, 0), P, np.repeat(P[-1:], k - 1 - k // 2, 0)])
    c = np.cumsum(np.concatenate([np.zeros_like(P[:1]), pad]), axis=0)
    return (c[k:] - c[:-k]) / k


def _turning(path: np.ndarray) -> float:
    """Total absolute change of direction along a 2D path (radians); ignores near-still steps."""
    d = np.diff(path, axis=0)
    moving = np.linalg.norm(d, axis=1) > STILL_STEP
    d = d[moving]
    if len(d) < 2:
        return 0.0
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.diff(ang)
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    return float(np.abs(turn).sum())


def trajectory_features(record: dict, n_steps: int = N_STEPS) -> np.ndarray | None:
    """Fixed-length movement + handshape features for one take, or None if too few frames show a hand."""
    t, H = dominant_hand_track(record)
    if len(t) < MIN_VISIBLE_FRAMES or t[-1] <= t[0]:
        return None
    palm = np.linalg.norm(H[:, MIDDLE_MCP, :2] - H[:, WRIST, :2], axis=1)
    scale = max(float(np.median(palm)), 1e-6)
    P = _smooth((H[:, MOTION_POINTS, :2] - H[0, WRIST, :2]) / scale)  # (n, 3, 2)

    grid = np.linspace(t[0], t[-1], n_steps)
    R = np.stack([[np.interp(grid, t, P[:, k, c]) for c in range(2)] for k in range(len(MOTION_POINTS))])  # (3, 2, steps)
    R = R.transpose(2, 0, 1)  # (steps, 3, 2)
    R = R - R[0]

    path = np.array([np.linalg.norm(np.diff(R[:, k], axis=0), axis=1).sum() for k in range(len(MOTION_POINTS))])
    net = np.linalg.norm(P[-1] - P[0], axis=1)
    extent = np.concatenate([np.ptp(P[:, 1], axis=0), np.ptp(P[:, 2], axis=0)])  # index, pinky (w, h)
    turning = np.array([_turning(R[:, 1]), _turning(R[:, 2])])
    shape = np.mean([single_hand_features(h.astype(np.float32)) for h in H], axis=0)
    return np.concatenate([R.ravel(), path, net, extent, turning, shape]).astype(np.float32)


def build_dataset(records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Features X, labels y, signer groups and the records used (takes with too few hand frames are dropped)."""
    X, y, g, kept = [], [], [], []
    for r in records:
        f = trajectory_features(r)
        if f is not None:
            X.append(f), y.append(r["label"]), g.append(r["signer"]), kept.append(r)
    if not X:
        return np.zeros((0, TRAJ_DIM), np.float32), np.array([]), np.array([]), []
    return np.stack(X), np.array(y), np.array(g), kept
