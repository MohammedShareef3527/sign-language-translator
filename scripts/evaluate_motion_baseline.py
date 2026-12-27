"""Evaluate movement-letter recognition (ASL J/Z) on temporal recordings, leave-one-signer-out.

Compares, on the same takes and the same held-out signers:
  - static_frame_model: the shipped letter model on every frame of a take, probabilities averaged
    (what the app could do today with no new training);
  - trajectory_baseline: logistic regression on ml/trajectory.py features, trained on the other signers.

Every number comes from signers left out of training. Nothing is saved or deployed: the report says
whether the trajectory baseline is worth pursuing, and is the bar a GRU/LSTM would have to beat.
Refuses to run with fewer than 2 signers, and warns below the minimum in ml/sequences.py.

Usage:
  python scripts/evaluate_motion_baseline.py [--lang asl]
Writes reports/motion_baseline_<lang>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from backend.app import MODELS  # noqa: E402
from ml.sequences import MIN_SIGNERS, MIN_TAKES_PER_SIGNER_LETTER, SEQUENCES, load_sequences  # noqa: E402
from ml.trajectory import build_dataset, dominant_hand_track  # noqa: E402

MOTION = {"asl": ("J", "Z"), "isl": ()}
REPORTS = ROOT / "reports"


def _letter_scores(y: np.ndarray, pred: np.ndarray, letter: str) -> dict:
    tp = int(np.sum((pred == letter) & (y == letter)))
    fp = int(np.sum((pred == letter) & (y != letter)))
    fn = int(np.sum((pred != letter) & (y == letter)))
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"n": int(np.sum(y == letter)), "precision": p, "recall": r, "f1": f1}


def _scores(y: np.ndarray, pred: np.ndarray, motion: tuple[str, ...]) -> dict:
    letters = sorted(set(y.tolist()))
    f1s = [_letter_scores(y, pred, L)["f1"] or 0.0 for L in letters]
    is_m, pred_m = np.isin(y, motion), np.isin(pred, motion)
    return {"n": int(len(y)), "accuracy": float(np.mean(y == pred)), "macro_f1": float(np.mean(f1s)),
            "motion_letters": {L: _letter_scores(y, pred, L) for L in motion},
            "movement_detection": {"recall": float(np.mean(pred_m[is_m])) if is_m.any() else None,
                                   "false_alarm_rate": float(np.mean(pred_m[~is_m])) if (~is_m).any() else None}}


def static_predictions(records: list[dict], lang: str) -> np.ndarray:
    """The shipped frame model on every hand frame of each take, probabilities averaged."""
    m = MODELS[lang]
    out = []
    for r in records:
        _, H = dominant_hand_track(r)
        X = np.stack([m.featurize([h.astype(np.float32)]) for h in H])
        out.append(m.classes[int(m.model.predict_proba(X).mean(axis=0).argmax())])
    return np.array(out)


def readiness(records: list[dict], motion: tuple[str, ...]) -> dict:
    per = {}
    for L in motion:
        signers = {}
        for r in records:
            if r["label"] == L:
                signers[r["signer"]] = signers.get(r["signer"], 0) + 1
        per[L] = sum(n >= MIN_TAKES_PER_SIGNER_LETTER for n in signers.values())
    return {"min_signers": MIN_SIGNERS, "min_takes_per_signer_letter": MIN_TAKES_PER_SIGNER_LETTER,
            "signers_meeting_minimum": per, "meets_minimum": all(v >= MIN_SIGNERS for v in per.values()) if per else False}


def evaluate(lang: str, root: Path = SEQUENCES, out_dir: Path = REPORTS) -> dict | None:
    motion = MOTION[lang]
    if not motion:
        print(f"[{lang}] no letters are treated as movement letters for {lang.upper()}; nothing to evaluate.")
        return None
    X, y, groups, kept = build_dataset(load_sequences(lang, root))
    signers = sorted(set(groups.tolist()))
    if len(signers) < 2:
        print(f"[{lang}] {len(kept)} usable takes from {len(signers)} signer(s): leave-one-signer-out needs at least 2. "
              "Record more with /record/sequences.")
        return None
    ready = readiness(kept, motion)
    if not ready["meets_minimum"]:
        print(f"[{lang}] WARNING: below the minimum for a meaningful result ({ready['signers_meeting_minimum']} signers "
              f"with {MIN_TAKES_PER_SIGNER_LETTER}+ takes; {MIN_SIGNERS} wanted). Treat the numbers as a smoke test.")

    static = static_predictions(kept, lang)
    traj = np.empty(len(y), dtype=object)
    folds = []
    for s in signers:
        test, train = groups == s, groups != s
        if len(set(y[train].tolist())) < 2:
            traj[test] = y[train][0]
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
        clf.fit(X[train], y[train])
        traj[test] = clf.predict(X[test])
        folds.append({"held_out": s, "n": int(test.sum()),
                      "static_frame_model": _scores(y[test], static[test], motion),
                      "trajectory_baseline": _scores(y[test], traj[test].astype(str), motion)})
    traj = traj.astype(str)
    report = {"lang": lang, "takes": int(len(y)), "signers": signers, "readiness": ready,
              "letters": {L: int(np.sum(y == L)) for L in sorted(set(y.tolist()))},
              "static_frame_model": _scores(y, static, motion), "trajectory_baseline": _scores(y, traj, motion),
              "folds": folds,
              "note": "leave-one-signer-out; nothing is saved or deployed"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"motion_baseline_{lang}.json").write_text(json.dumps(report, indent=2))

    print(f"[{lang}] {len(y)} takes, {len(signers)} signers (each held out in turn)")
    for name in ("static_frame_model", "trajectory_baseline"):
        r = report[name]
        jz = ", ".join(f"{L} F1 {v['f1']:.2f}" if v["f1"] is not None else f"{L} n/a" for L, v in r["motion_letters"].items())
        print(f"  {name:20s} accuracy {r['accuracy']:.3f}  macro F1 {r['macro_f1']:.3f}  {jz}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["asl", "isl"], default="asl")
    evaluate(ap.parse_args().lang)


if __name__ == "__main__":
    main()
