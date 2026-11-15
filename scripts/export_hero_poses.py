"""Export one real, representative hand pose per letter for the landing-page hero animation.

For each letter, picks the ASL-NOW sample (MIT) closest to the class mean in normalized
feature space (the medoid), then centres/scales it for display and mirrors left hands so all
poses share one handedness (so morphing between letters doesn't flip the hand).

Usage: python scripts/export_hero_poses.py S I G N
Output: frontend/src/pages/landing/heroPoses.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.datasets import load_asl_now  # noqa: E402
from ml.features import normalize_hand  # noqa: E402


def chirality(h):
    v1, v2 = h[5, :2] - h[0, :2], h[17, :2] - h[0, :2]
    return np.sign(v1[0] * v2[1] - v1[1] * v2[0])


def main(letters):
    hands, y, groups = load_asl_now()
    out = {}
    for L in letters:
        idx = [i for i in range(len(y)) if y[i] == L]
        H = [hands[i][0].copy() for i in idx]
        # Mirror so every pose has the same chirality as a right hand seen palm-forward in a mirror.
        H = [h if chirality(h) < 0 else np.column_stack([1 - h[:, 0], h[:, 1], h[:, 2]]) for h in H]
        N = np.stack([normalize_hand(h)[:, :2].ravel() for h in H])
        medoid = int(np.argmin(np.linalg.norm(N - N.mean(0), axis=1)))
        h = H[medoid]
        xy = h[:, :2].astype(np.float64) - h[:, :2].mean(0)
        xy /= np.abs(xy).max()
        out[L] = {"source": f"ASL-NOW {L}/{groups[idx[medoid]]}.json", "points": np.round(xy, 4).tolist()}
    dest = ROOT / "frontend" / "src" / "pages" / "landing" / "heroPoses.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"license": "ASL-NOW fingerspelling dataset, MIT", "poses": out}))
    print("wrote", dest, list(out))


if __name__ == "__main__":
    main(sys.argv[1:] or ["S", "I", "G", "N"])
