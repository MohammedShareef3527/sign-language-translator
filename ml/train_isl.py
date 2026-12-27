"""Train and evaluate the ISL fingerspelling (A-Z, one- or two-handed) classifier.

Data: VIIT "Multimodal ISL dataset for English and Marathi alphabets" (CC BY 4.0), English RGB
images -> MediaPipe landmarks (data/processed/isl_viit_letters.npz).

The dataset is tiny (~18 unique photos per letter, 4 participants, no participant IDs), so a single
held-out split would be too noisy. Protocol:
  - padded duplicates flagged in manifest.csv are removed before anything else;
  - model selection AND performance estimate use repeated stratified 5-fold CV (3 repeats);
  - augmentation is applied inside each training fold only (never to evaluation data).
Because participant IDs are unavailable, folds share signers: these numbers are optimistic about
performance on new signers. A signer-independent test needs new recordings (see docs).

Usage: python -m ml.train_isl
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import RepeatedStratifiedKFold

from ml.augment import augment_hands
from ml.datasets import load_extracted
from ml.features import FEATURES
from ml.train_asl import candidates, metrics, save_confusion, select_best

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "isl_letters"
REPORT_DIR = ROOT / "reports" / "isl_letters"
FEATURE_VERSION = "two_hand_v1"  # v2 (joint angles) is available but not adopted: docs/03-model-training.md
hands_features = FEATURES[FEATURE_VERSION]
MANIFEST = ROOT / "data" / "external" / "isl_mendeley_marathi" / "manifest.csv"


def padded_duplicates():
    dup = set()
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["language"] == "English" and r["is_padded_duplicate"] == "True":
                dup.add(f"{r['class']}/{r['index']}.jpg")
    return dup


def featurize(hands_list):
    return np.stack([hands_features(h) for h in hands_list])


def augmented(hands_list, y, copies, rng):
    X, Y = [featurize(hands_list)], [y]
    for _ in range(copies):
        X.append(np.stack([hands_features(augment_hands(h, rng)) for h in hands_list])); Y.append(y)
    return np.concatenate(X), np.concatenate(Y)


def main():
    rng = np.random.default_rng(SEED)
    REPORT_DIR.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)

    raw = np.load(ROOT / "data" / "processed" / "isl_viit_letters.npz", allow_pickle=True)
    dups = padded_duplicates()
    paths_norm = [p.replace("\\", "/") for p in raw["paths"]]
    keep = [i for i, p in enumerate(paths_norm) if p not in dups]
    n_hands = np.array([len(raw["hands"][i]) for i in keep]); lab_keep = raw["labels"][keep]
    detection = {L: {"images": int((lab_keep == L).sum()),
                     "0_hands": int(((lab_keep == L) & (n_hands == 0)).sum()),
                     "1_hand": int(((lab_keep == L) & (n_hands == 1)).sum()),
                     "2_hands": int(((lab_keep == L) & (n_hands == 2)).sum())} for L in sorted(set(lab_keep))}
    print(f"images: {len(paths_norm)} total, {len(dups)} padded duplicates removed, {len(keep)} unique")

    hands_all, y_all, _ = load_extracted("isl_viit_letters.npz")
    # load_extracted drops 0-hand images; drop duplicates using the same path normalization.
    d_paths = [p.replace("\\", "/") for p, h in zip(raw["paths"], raw["hands"]) if len(h)]
    mask = np.array([p not in dups for p in d_paths])
    hands = [h for h, m in zip(hands_all, mask) if m]; y = y_all[mask]
    labels = sorted(set(y))
    print(f"usable (>=1 hand detected): {len(y)} samples, {len(labels)} classes, "
          f"min/median/max per class: {min(Counter(y).values())}/{int(np.median(list(Counter(y).values())))}/{max(Counter(y).values())}")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    splits = list(cv.split(np.zeros(len(y)), y))
    H = lambda ii: [hands[i] for i in ii]
    results = []
    for aug_copies in (0, 10):
        for name, make in candidates().items():
            fold_m, t = [], time.perf_counter()
            for tr, te in splits:
                Xtr, Ytr = augmented(H(tr), y[tr], aug_copies, rng)
                clf = make().fit(Xtr, Ytr)
                fold_m.append(metrics(y[te], clf.predict(featurize(H(te))), labels))
            acc = np.array([m["accuracy"] for m in fold_m]); f1 = np.array([m["macro_f1"] for m in fold_m])
            results.append({"model": name, "aug_copies": aug_copies, "cv_acc_mean": float(acc.mean()),
                            "cv_acc_std": float(acc.std()), "cv_f1_mean": float(f1.mean()), "cv_f1_std": float(f1.std()),
                            "seconds": round(time.perf_counter() - t, 1)})
            print(f"  aug={aug_copies:2d} {name:14s} cv_acc={acc.mean():.3f}+/-{acc.std():.3f} "
                  f"cv_f1={f1.mean():.3f}+/-{f1.std():.3f}")

    best = select_best(results, lambda r: r["cv_f1_mean"])
    print(f"Selected: {best['model']} aug={best['aug_copies']}")

    # Out-of-fold predictions (first repeat) for the confusion matrix / per-class report.
    oof = np.empty(len(y), dtype=object)
    for tr, te in splits[:5]:
        Xtr, Ytr = augmented(H(tr), y[tr], best["aug_copies"], rng)
        oof[te] = candidates()[best["model"]]().fit(Xtr, Ytr).predict(featurize(H(te)))
    oof = oof.astype(str)
    cm = save_confusion(y, oof, labels, "ISL letters — out-of-fold (5-fold CV)", REPORT_DIR / "confusion_cv.png")
    per_class = classification_report(y, oof, labels=labels, output_dict=True, zero_division=0)

    Xf, Yf = augmented(hands, y, best["aug_copies"], rng)
    final = candidates()[best["model"]]().fit(Xf, Yf)
    one = hands[0]
    for _ in range(20): final.predict_proba(hands_features(one)[None])
    t = time.perf_counter(); N = 300
    for _ in range(N): final.predict_proba(hands_features(one)[None])
    latency_ms = (time.perf_counter() - t) / N * 1000

    joblib.dump(final, MODEL_DIR / "model.joblib")
    summary = {"cv_acc_mean": best["cv_acc_mean"], "cv_acc_std": best["cv_acc_std"],
               "cv_f1_mean": best["cv_f1_mean"], "cv_f1_std": best["cv_f1_std"]}
    meta = {"task": "ISL fingerspelling A-Z (static, one or two hands)", "feature_version": FEATURE_VERSION,
            "classes": labels, "model": best["model"], "aug_copies": best["aug_copies"], "seed": SEED,
            "train_data": "VIIT multimodal ISL dataset (Mendeley 2tj6c7pzfk v1, CC BY 4.0), English RGB, deduplicated",
            "evaluation": "repeated stratified 5-fold CV x3; participants shared across folds (IDs unavailable)",
            "cv": summary, "n_samples": int(len(y)), "latency_ms_per_frame": round(latency_ms, 3)}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    (REPORT_DIR / "results.json").write_text(json.dumps({
        "selection": results, "selected": best, "oof_per_class": per_class, "oof_confusion": cm,
        "hand_detection_per_class": detection, "latency_ms_per_frame": latency_ms}, indent=2, ensure_ascii=False))
    print(f"latency per frame: {latency_ms:.2f} ms | saved -> {MODEL_DIR}")


if __name__ == "__main__":
    main()
