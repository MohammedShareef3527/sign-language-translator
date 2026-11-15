"""Landmark -> feature vector conversion, shared by training and the live backend.

Input to everything here is a list of hands, each an array of shape (21, 3) holding MediaPipe
hand landmarks (x, y in normalized image coordinates, z relative depth). Using one module for
both training and inference guarantees the model sees identical preprocessing in both places.
"""
from __future__ import annotations

import numpy as np

N_LANDMARKS = 21
WRIST, MIDDLE_MCP = 0, 9
# Fingertip indices (thumb, index, middle, ring, pinky)
TIPS = (4, 8, 12, 16, 20)
_TIP_PAIRS = [(a, b) for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]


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


def two_hand_features(hands: list[np.ndarray]) -> np.ndarray:
    """Features for signs that may use one or two hands (e.g. ISL fingerspelling).

    Hands are ordered left-to-right by wrist x so the layout does not depend on MediaPipe's
    handedness label. Layout: [hand_left(73), hand_right(73), present_l, present_r,
    wrist_offset(3), palm_size_ratio] = 152 features. A missing hand is all zeros.
    """
    hands = sorted((np.asarray(h, np.float32) for h in hands[:2]), key=lambda h: h[WRIST, 0])
    slots = [np.zeros(SINGLE_DIM, np.float32), np.zeros(SINGLE_DIM, np.float32)]
    present = [0.0, 0.0]
    rel = np.zeros(4, np.float32)
    if len(hands) == 1:
        # Put a lone hand in the slot matching its side of the image.
        side = 0 if hands[0][WRIST, 0] < 0.5 else 1
        slots[side] = single_hand_features(hands[0]); present[side] = 1.0
    elif len(hands) == 2:
        for i, h in enumerate(hands):
            slots[i] = single_hand_features(h); present[i] = 1.0
        mean_palm = (_palm_size(hands[0]) + _palm_size(hands[1])) / 2
        rel[:3] = (hands[1][WRIST] - hands[0][WRIST]) / mean_palm
        rel[3] = _palm_size(hands[1]) / _palm_size(hands[0])
    return np.concatenate([slots[0], slots[1], np.asarray(present, np.float32), rel])


TWO_HAND_DIM = 2 * SINGLE_DIM + 2 + 4  # 152
