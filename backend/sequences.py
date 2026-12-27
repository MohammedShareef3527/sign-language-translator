"""Temporal recordings (Recording mode v2): format, validation and storage.

A sequence is a short window of consecutive hand-landmark frames with timestamps, recorded for one
letter by one coded signer. Format `signa.sequence/1` is specified in docs/05-temporal-recordings.md.
Only landmark coordinates are stored, never video or images.

The browser checks recordings against the same RULES before upload, so users get instant feedback;
frontend/src/lib/sequenceRules.json must equal RULES (tests/test_sequences.py enforces it).
"""
from __future__ import annotations

import json
import math
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SCHEMA = "signa.sequence/1"

RULES = {
    "schema": SCHEMA,
    "min_frames": 8,
    "max_frames": 180,
    "min_duration_ms": 600,
    "max_duration_ms": 6000,
    "max_start_ms": 250,             # first frame must come this soon after recording starts
    "min_visible_fraction": 0.6,     # share of frames with at least one hand
    "max_gap_ms": 500,               # longest stretch without a hand, between first and last visible frame
    "max_hands": 2,
    "coord_abs_max": 10.0,
    "window_ms": {"static": 2000, "motion": 3000},
    "motion_letters": {"asl": ["J", "Z"], "isl": []},
    "max_takes_per_letter": 50,      # per signer, per language
}

Point = list[float]


class Frame(BaseModel):
    t: float                                            # ms since recording start
    hands: list[list[Point]] = Field(max_length=RULES["max_hands"])
    handedness: list[Literal["Left", "Right"]] | None = None

    @field_validator("hands")
    @classmethod
    def _hands(cls, hands):
        lim = RULES["coord_abs_max"]
        for h in hands:
            if len(h) != 21 or any(len(p) != 3 for p in h):
                raise ValueError("each hand must have 21 points of (x, y, z)")
            if not all(math.isfinite(v) and abs(v) < lim for p in h for v in p):
                raise ValueError("landmark values out of range")
        return hands


class SequenceRequest(BaseModel):
    schema_: Literal["signa.sequence/1"] = Field(alias="schema")
    lang: Literal["asl", "isl"]
    label: str = Field(min_length=1, max_length=2)
    signer: str = Field(pattern=r"^[A-Za-z0-9_-]{1,24}$")
    setting: str = Field(default="", max_length=60)
    consent: bool
    tracked_hands: Literal[1, 2]
    frames: list[Frame] = Field(max_length=RULES["max_frames"])


def kind_of(lang: str, label: str) -> str:
    return "motion" if label in RULES["motion_letters"][lang] else "static"


def check_sequence(req: SequenceRequest, classes: list[str]) -> dict:
    """Content rules beyond the schema. Returns server-computed stats; raises ValueError with a
    user-readable reason when the recording should be redone."""
    if req.label not in classes:
        raise ValueError(f"unknown letter {req.label!r} for {req.lang}")
    f = req.frames
    if len(f) < RULES["min_frames"]:
        raise ValueError(f"too few frames ({len(f)}; at least {RULES['min_frames']} needed)")
    ts = [fr.t for fr in f]
    if not all(math.isfinite(t) for t in ts):
        raise ValueError("timestamps must be numbers")
    if ts[0] < 0 or ts[0] > RULES["max_start_ms"]:
        raise ValueError("first timestamp must be within the first moments of the recording")
    if any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError("timestamps must increase from frame to frame")
    duration = ts[-1] - ts[0]
    if duration < RULES["min_duration_ms"]:
        raise ValueError(f"recording too short ({duration:.0f} ms)")
    if duration > RULES["max_duration_ms"]:
        raise ValueError(f"recording too long ({duration:.0f} ms)")
    for fr in f:
        if fr.handedness is not None and len(fr.handedness) != len(fr.hands):
            raise ValueError("handedness must list one label per hand")
        if len(fr.hands) > req.tracked_hands:
            raise ValueError("a frame has more hands than were tracked")
    visible = [fr.t for fr in f if fr.hands]
    if len(visible) / len(f) < RULES["min_visible_fraction"]:
        raise ValueError(f"hand visible in only {len(visible) / len(f):.0%} of frames")
    gap = max((b - a for a, b in zip(visible, visible[1:])), default=0.0)
    if gap > RULES["max_gap_ms"]:
        raise ValueError(f"hand lost for {gap:.0f} ms during the recording")
    return {"frame_count": len(f), "duration_ms": round(duration, 1), "visible_frames": len(visible),
            "longest_gap_ms": round(gap, 1), "kind": kind_of(req.lang, req.label)}


# ---------- storage ----------

_lock = threading.Lock()  # sync endpoints run in a thread pool: serialise file writes


class StorageFull(Exception):
    pass


def dir_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) if root.exists() else 0


def ensure_room(root: Path, signer_file: Path, incoming: int, max_total: int, max_signer: int) -> None:
    """Refuse a write that would push the recordings folder or one signer's file past its cap."""
    if dir_bytes(root) + incoming > max_total:
        raise StorageFull("recording storage on this server is full")
    if (signer_file.stat().st_size if signer_file.exists() else 0) + incoming > max_signer:
        raise StorageFull("this signer code has reached its storage limit")


def _lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def counts(path: Path, classes: list[str]) -> dict[str, int]:
    c = {k: 0 for k in classes}
    for r in _lines(path):
        c[r["label"]] = c.get(r["label"], 0) + 1
    return c


def save(seq_root: Path, recordings_root: Path, req: SequenceRequest, stats: dict,
         max_total: int, max_signer: int) -> dict:
    path = seq_root / req.lang / f"{req.signer}.jsonl"
    record = {"schema": SCHEMA, "id": uuid.uuid4().hex, "created": datetime.now(timezone.utc).isoformat(),
              "lang": req.lang, "label": req.label, "kind": stats["kind"], "signer": req.signer,
              "setting": req.setting, "consent": True, "tracked_hands": req.tracked_hands,
              "frame_count": stats["frame_count"], "duration_ms": stats["duration_ms"],
              "visible_frames": stats["visible_frames"],
              "frames": [{"t": round(fr.t, 1), "hands": [[[round(v, 5) for v in p] for p in h] for h in fr.hands],
                          **({"handedness": fr.handedness} if fr.handedness is not None else {})}
                         for fr in req.frames]}
    line = json.dumps(record, separators=(",", ":")) + "\n"
    with _lock:
        if counts(path, [req.label]).get(req.label, 0) >= RULES["max_takes_per_letter"]:
            raise StorageFull(f"{RULES['max_takes_per_letter']} recordings of {req.label!r} already saved for this signer")
        ensure_room(recordings_root, path, len(line.encode()), max_total, max_signer)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return {"id": record["id"], **stats}


def delete(seq_root: Path, lang: str, signer: str, seq_id: str) -> bool:
    path = seq_root / lang / f"{signer}.jsonl"
    with _lock:
        rows = _lines(path)
        keep = [r for r in rows if r["id"] != seq_id]
        if len(keep) == len(rows):
            return False
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in keep), encoding="utf-8")
        tmp.replace(path)
    return True


def last_ids(path: Path, label: str, n: int = 5) -> list[str]:
    return [r["id"] for r in _lines(path) if r["label"] == label][-n:]
