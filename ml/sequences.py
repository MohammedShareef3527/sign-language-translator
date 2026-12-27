"""Load temporal recordings (signa.sequence/1) for analysis and, later, temporal classifiers.

Nothing here trains a model. See docs/05-temporal-recordings.md for the format and the plan.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "data" / "recordings" / "sequences"
SCHEMA = "signa.sequence/1"

# Minimum before a motion classifier is trained or evaluated (docs/05-temporal-recordings.md): per
# movement letter, this many signers with this many takes each, so some can be held out entirely.
MIN_SIGNERS = 5
MIN_TAKES_PER_SIGNER_LETTER = 5


def load_sequences(lang: str, root: Path = SEQUENCES) -> list[dict]:
    """All saved sequences for one language, every signer. Skips lines of an unknown schema."""
    out = []
    for f in sorted((root / lang).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("schema") == SCHEMA:
                    out.append(r)
    return out


def resample(record: dict, fps: float = 30.0, max_hands: int = 2):
    """Put a recording on a fixed time grid, because frame rates differ between devices and languages.

    Each grid time takes the most recent recorded frame at or before it (no interpolation, so no
    invented poses). Returns (times_ms (T,), hands (T, max_hands, 21, 3), present (T, max_hands)).
    Hands keep their per-frame order; order them (e.g. left-to-right by wrist x) before use.
    """
    frames = record["frames"]
    t = np.array([f["t"] for f in frames], np.float64)
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / fps)
    idx = np.searchsorted(t, grid, side="right") - 1
    hands = np.zeros((len(grid), max_hands, 21, 3), np.float32)
    present = np.zeros((len(grid), max_hands), bool)
    for g, i in enumerate(idx):
        for k, h in enumerate(frames[i]["hands"][:max_hands]):
            hands[g, k] = h
            present[g, k] = True
    return grid, hands, present


def summarize(records: list[dict]) -> dict:
    by_letter: dict[str, int] = {}
    by_signer: dict[str, int] = {}
    for r in records:
        by_letter[r["label"]] = by_letter.get(r["label"], 0) + 1
        by_signer[r["signer"]] = by_signer.get(r["signer"], 0) + 1
    fps = [(r["frame_count"] - 1) * 1000 / r["duration_ms"] for r in records if r["duration_ms"] > 0]
    return {"sequences": len(records), "signers": len(by_signer), "by_signer": by_signer,
            "by_letter": dict(sorted(by_letter.items())),
            "mean_duration_ms": float(np.mean([r["duration_ms"] for r in records])) if records else None,
            "median_fps": float(np.median(fps)) if fps else None}
