"""How much temporal data has been recorded? Prints counts per letter and signer, and progress
towards the minimum needed before any J/Z model is trained (docs/05-temporal-recordings.md).

Usage: python scripts/summarize_sequences.py [--lang asl|isl]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.sequences import load_sequences, summarize  # noqa: E402

# Minimum before training/evaluating a motion classifier (see docs): per letter, from enough signers
# to hold some out entirely.
MIN_SIGNERS = 5
MIN_TAKES_PER_SIGNER_LETTER = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["asl", "isl"])
    args = ap.parse_args()
    for lang in [args.lang] if args.lang else ["asl", "isl"]:
        recs = load_sequences(lang)
        s = summarize(recs)
        print(f"[{lang}] {s['sequences']} sequences from {s['signers']} signer(s)")
        if not recs:
            print("  nothing recorded yet: use /record/sequences in the app")
            continue
        print(f"  mean length {s['mean_duration_ms'] / 1000:.1f} s, median {s['median_fps']:.0f} fps")
        print("  per letter:", " ".join(f"{k}:{v}" for k, v in s["by_letter"].items()))
        for letter in ("J", "Z"):
            enough = {r["signer"] for r in recs if r["label"] == letter}
            ok = [sg for sg in enough if sum(r["signer"] == sg and r["label"] == letter for r in recs) >= MIN_TAKES_PER_SIGNER_LETTER]
            print(f"  {letter}: {len(ok)}/{MIN_SIGNERS} signers with {MIN_TAKES_PER_SIGNER_LETTER}+ takes")


if __name__ == "__main__":
    main()
