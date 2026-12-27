"""Signer-independent evaluation of the trained models on recordings made in the app's recording mode.

These signers were never part of training, so this is the honest "new user" number.

Usage:
  python scripts/evaluate_recordings.py              # both languages
  python scripts/evaluate_recordings.py --lang asl
Writes reports/recordings_<lang>.json and a confusion matrix PNG.

Also reports confidence calibration (ECE, NLL, what the 0.8 gate accepts) and, with 2+ signers,
leave-one-signer-out temperature scaling: T is fitted on the other signers and judged on the held-out
one, which is the honest test of whether a temperature would help a new user (ml/calibration.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import MODELS  # noqa: E402  (same model loading + featurization as the live app)
from ml import calibration as cal  # noqa: E402
from ml.train_asl import metrics, save_confusion  # noqa: E402

THRESHOLDS = (0.5, 0.8, 0.9)
RECORDINGS = ROOT / "data" / "recordings"
REPORTS = ROOT / "reports"


def load(lang: str, root: Path = RECORDINGS):
    rows = []
    for f in sorted((root / lang).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def evaluate(lang: str, root: Path = RECORDINGS, out_dir: Path = REPORTS, plot: bool = True) -> dict | None:
    rows = load(lang, root)
    if not rows:
        print(f"[{lang}] no recordings in data/recordings/{lang}/ — record some in the app first.")
        return None
    m = MODELS[lang]
    X = np.stack([m.featurize([np.asarray(h, np.float32) for h in r["hands"]]) for r in rows])
    proba = m.model.predict_proba(X)
    pred = np.array(m.classes)[proba.argmax(1)]
    conf = proba.max(1)
    y = np.array([r["label"] for r in rows])
    signers = np.array([r["signer"] for r in rows])
    settings = np.array([r["setting"] for r in rows])
    present = sorted(set(y))

    overall = metrics(y, pred, present)
    by_signer = {s: metrics(y[signers == s], pred[signers == s], sorted(set(y[signers == s]))) for s in sorted(set(signers))}
    by_setting = {s: metrics(y[settings == s], pred[settings == s], sorted(set(y[settings == s]))) for s in sorted(set(settings))}
    per_letter = {}
    confusions = defaultdict(int)
    for L in present:
        k = y == L
        per_letter[L] = {"n": int(k.sum()), "accuracy": float(np.mean(pred[k] == L))}
        for p in pred[k][pred[k] != L]:
            confusions[f"{L}->{p}"] += 1
    at_conf = {str(t): {"kept_fraction": float(np.mean(conf >= t)),
                        "accuracy_on_kept": float(np.mean(pred[conf >= t] == y[conf >= t])) if (conf >= t).any() else None}
               for t in THRESHOLDS}

    y_idx = np.array([m.classes.index(L) for L in y])
    calibration = {"shipped_model": cal.summary(proba, y_idx), "reliability_bins": cal.reliability(proba, y_idx)["bins"],
                   "leave_one_signer_out_temperature": cal.leave_one_group_out(proba, y_idx, signers)}

    out_dir.mkdir(parents=True, exist_ok=True)
    if plot:
        save_confusion(y, pred, present, f"{lang.upper()} — recorded signers (never trained on)",
                       out_dir / f"recordings_{lang}_confusion.png")
    report = {"lang": lang, "frames": int(len(y)), "signers": sorted(set(signers.tolist())), "overall": overall,
              "by_signer": by_signer, "by_setting": by_setting, "per_letter": per_letter,
              "top_confusions": dict(sorted(confusions.items(), key=lambda kv: -kv[1])[:15]),
              "accuracy_at_confidence": at_conf, "calibration": calibration}
    (out_dir / f"recordings_{lang}.json").write_text(json.dumps(report, indent=2))

    print(f"[{lang}] {len(y)} frames, {len(set(signers))} signer(s), {len(present)} letters")
    print(f"  overall: acc={overall['accuracy']:.3f} macro_f1={overall['macro_f1']:.3f}")
    for s, v in by_signer.items():
        print(f"  signer {s}: acc={v['accuracy']:.3f} (n={v['n']})")
    for t, v in at_conf.items():
        print(f"  confidence>={t}: keeps {v['kept_fraction']:.0%}, accuracy on kept {v['accuracy_on_kept']}")
    c = calibration["shipped_model"]
    print(f"  calibration: ECE {c['ece']:.3f}, NLL {c['nll']:.2f}")
    loso = calibration["leave_one_signer_out_temperature"]
    if loso is None:
        print("  temperature scaling: needs recordings from 2+ signers (fit on some, judge on another)")
    else:
        b, a = loso["pooled_before"], loso["pooled_after"]
        print(f"  temperature, leave-one-signer-out: ECE {b['ece']:.3f} -> {a['ece']:.3f}, "
              f"accepted&wrong {b['gate']['accepted_wrong']:.1%} -> {a['gate']['accepted_wrong']:.1%}, "
              f"accepted&right {b['gate']['accepted_correct']:.1%} -> {a['gate']['accepted_correct']:.1%}")
    worst = sorted(per_letter.items(), key=lambda kv: kv[1]["accuracy"])[:5]
    print("  weakest letters:", ", ".join(f"{L} {v['accuracy']:.2f}" for L, v in worst))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["asl", "isl"])
    args = ap.parse_args()
    for lang in [args.lang] if args.lang else ["asl", "isl"]:
        evaluate(lang)
