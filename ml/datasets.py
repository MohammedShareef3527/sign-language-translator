"""Dataset loaders. Each returns (hands_list, labels, groups) where hands_list[i] is a list of
(21, 3) arrays and groups[i] identifies the recording source used for leakage-safe splitting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_asl_now():
    """ASL-NOW fingerspelling (MIT). One JSON file = one frame, single hand. No signer IDs."""
    hands, labels, groups = [], [], []
    for f in sorted((DATA / "external" / "asl_now").glob("*/*.json")):
        pts = json.loads(f.read_text())
        hands.append([np.array([[p["x"], p["y"], p["z"]] for p in pts], np.float32)])
        labels.append(f.parent.name)
        groups.append(f.stem)  # file id; signer identity is not available
    return hands, np.array(labels), np.array(groups)


def load_extracted(npz_name: str, prefix: str = ""):
    """Landmarks produced by scripts/extract_landmarks.py. Images with no detected hand are dropped."""
    d = np.load(DATA / "processed" / npz_name, allow_pickle=True)
    hands, labels, groups = [], [], []
    for hs, lab, path in zip(d["hands"], d["labels"], d["paths"]):
        if len(hs) == 0:
            continue
        hands.append([h for h in hs])
        labels.append(prefix + str(lab))
        groups.append(str(path))
    return hands, np.array(labels), np.array(groups)
