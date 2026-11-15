"""Geometric augmentation applied to raw landmarks (before feature extraction).

Every transform corresponds to a real-world variation:
- mirror:  left-handed signer (fingerspelling is mirrored with the other hand)
- rotate:  hand tilted in the image plane
- aspect:  different camera aspect ratios (4:3 vs 16:9 normalized coordinates)
- jitter:  landmark detection noise
"""
from __future__ import annotations

import numpy as np


def augment_hands(hands: list[np.ndarray], rng: np.random.Generator, *,
                  mirror_p: float = 0.5, max_rot_deg: float = 15.0,
                  aspect_range: tuple[float, float] = (0.8, 1.25),
                  jitter: float = 0.004) -> list[np.ndarray]:
    hands = [np.array(h, dtype=np.float32, copy=True) for h in hands]
    if not hands:
        return hands
    mirror = rng.random() < mirror_p
    theta = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    aspect = rng.uniform(*aspect_range)
    c, s = np.cos(theta), np.sin(theta)
    # Rotate/scale all hands about their common centre so two-hand geometry stays consistent.
    centre = np.mean([h[:, :2].mean(0) for h in hands], axis=0)
    out = []
    for h in hands:
        xy = h[:, :2] - centre
        xy[:, 0] *= aspect
        xy = xy @ np.array([[c, -s], [s, c]], np.float32).T
        if mirror:
            xy[:, 0] = -xy[:, 0]
        h[:, :2] = xy + centre  # z (depth) is unchanged by an in-plane mirror/rotation
        h += rng.normal(0, jitter, h.shape).astype(np.float32)
        out.append(h)
    return out
