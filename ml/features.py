"""Landmark -> feature vector conversion, shared by training and the live backend.

Input to everything here is a list of hands, each an array of shape (21, 3) holding MediaPipe
hand landmarks (x, y in normalized image coordinates, z relative depth). Using one module for
both training and inference guarantees the model sees identical preprocessing in both places.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

N_LANDMARKS = 21
WRIST, MIDDLE_MCP = 0, 9
# Fingertip indices (thumb, index, middle, ring, pinky)
TIPS = (4, 8, 12, 16, 20)
_TIP_PAIRS = [(a, b) for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]
# Landmark chains from the wrist to each fingertip (thumb, index, middle, ring, pinky).
_FINGER_CHAINS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
_JOINT_TRIPLES = [t for ch in _FINGER_CHAINS for t in zip(ch, ch[1:], ch[2:])]  # 15 joints


def _palm_size(hand: np.ndarray) -> float:
    s = float(np.linalg.norm(hand[MIDDLE_MCP, :2] - hand[WRIST, :2]))
    return s if s > 1e-6 else 1e-6


def normalize_hand(hand: np.ndarray) -> np.ndarray:
    """Translate to the wrist and scale by palm size: removes position and distance from camera."""
    hand = np.asarray(hand, dtype=np.float32)
    return (hand - hand[WRIST]) / _palm_size(hand)


def single_hand_features(hand: np.ndarray) -> np.ndarray:
    """63 normalized coordinates + 10 fingertip-to-fingertip distances = 73 features."""
    n = normalize_hand(hand)
    tip_d = [np.linalg.norm(n[a] - n[b]) for a, b in _TIP_PAIRS]
    return np.concatenate([n.ravel(), np.asarray(tip_d, dtype=np.float32)])


SINGLE_DIM = N_LANDMARKS * 3 + len(_TIP_PAIRS)  # 73


def joint_angles(hand: np.ndarray) -> np.ndarray:
    """15 finger-joint bend angles + 4 spread angles between neighbouring fingers (radians).

    Angles do not change with in-plane rotation, hand size, mirroring or position, so they carry
    the handshape in a form that transfers better between signers and cameras than raw coordinates.
    """
    n = normalize_hand(hand)
    a, b, c = (np.array(i) for i in zip(*_JOINT_TRIPLES))
    bends = _angle(n[a] - n[b], n[c] - n[b])
    dirs = np.stack([n[ch[-1]] - n[ch[1]] for ch in _FINGER_CHAINS])  # knuckle -> tip per finger
    spreads = _angle(dirs[:-1], dirs[1:])
    return np.concatenate([bends, spreads]).astype(np.float32)


def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def single_hand_features_v2(hand: np.ndarray) -> np.ndarray:
    """v1 features + 19 joint angles = 92 features."""
    return np.concatenate([single_hand_features(hand), joint_angles(hand)])


SINGLE_DIM_V2 = SINGLE_DIM + len(_JOINT_TRIPLES) + len(_FINGER_CHAINS) - 1  # 92


def two_hand_features(hands: list[np.ndarray],
                      hand_features: Callable[[np.ndarray], np.ndarray] = single_hand_features,
                      hand_dim: int = SINGLE_DIM) -> np.ndarray:
    """Features for signs that may use one or two hands (e.g. ISL fingerspelling).

    Hands are ordered left-to-right by wrist x so the layout does not depend on MediaPipe's
    handedness label. Layout: [hand_left, hand_right, present_l, present_r, wrist_offset(3),
    palm_size_ratio]; v1 = 2*73 + 6 = 152 features. A missing hand is all zeros.
    """
    hands = sorted((np.asarray(h, np.float32) for h in hands[:2]), key=lambda h: h[WRIST, 0])
    slots = [np.zeros(hand_dim, np.float32), np.zeros(hand_dim, np.float32)]
    present = [0.0, 0.0]
    rel = np.zeros(4, np.float32)
    if len(hands) == 1:
        # Put a lone hand in the slot matching its side of the image.
        side = 0 if hands[0][WRIST, 0] < 0.5 else 1
        slots[side] = hand_features(hands[0]); present[side] = 1.0
    elif len(hands) == 2:
        for i, h in enumerate(hands):
            slots[i] = hand_features(h); present[i] = 1.0
        mean_palm = (_palm_size(hands[0]) + _palm_size(hands[1])) / 2
        rel[:3] = (hands[1][WRIST] - hands[0][WRIST]) / mean_palm
        rel[3] = _palm_size(hands[1]) / _palm_size(hands[0])
    return np.concatenate([slots[0], slots[1], np.asarray(present, np.float32), rel])


def two_hand_features_v2(hands: list[np.ndarray]) -> np.ndarray:
    """two_hand_features with v2 per-hand features: 2*92 + 6 = 190 features."""
    return two_hand_features(hands, single_hand_features_v2, SINGLE_DIM_V2)


TWO_HAND_DIM = 2 * SINGLE_DIM + 2 + 4  # 152

# Every feature version a saved model may declare in its metadata.json. Never change an existing
# entry: old models depend on it. Add a new version instead.
FEATURES: dict[str, Callable] = {
    "single_hand_v1": single_hand_features,
    "single_hand_v2": single_hand_features_v2,
    "two_hand_v1": two_hand_features,
    "two_hand_v2": two_hand_features_v2,
}
