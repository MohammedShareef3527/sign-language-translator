"""Train and evaluate the ASL fingerspelling (A-Z) classifier.

Protocol (reproducible, seed fixed):
  1. ASL-NOW is split 70/15/15 (train/val/test), stratified by letter.
  2. Several model families are fit on train (optionally with augmentation) and compared on val.
  3. The best config is refit on train+val and evaluated ONCE on the held-out test split.
  4. It is additionally evaluated on a cross-dataset set (NITR images, a different signer and
     camera, never used for training or selection) to measure real-world generalization.

Outputs go to models/asl_letters/ (model + metadata) and reports/asl_letters/ (metrics, plots).

Usage: python -m ml.train_asl
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.augment import augment_hands
from ml.datasets import load_asl_now, load_extracted
from ml.features import FEATURES

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "asl_letters"
REPORT_DIR = ROOT / "reports" / "asl_letters"
FEATURE_VERSION = "single_hand_v1"  # v2 (joint angles) was tried and not adopted: docs/03-model-training.md
hand_features = FEATURES[FEATURE_VERSION]


def featurize(hands_list):
    return np.stack([hand_features(h[0]) for h in hands_list])


def expand_with_augmentation(hands_list, y, copies, rng):
    X = [featurize(hands_list)]
    Y = [y]
    for _ in range(copies):
        X.append(np.stack([hand_features(augment_hands(h, rng)[0]) for h in hands_list]))
        Y.append(y)
    return np.concatenate(X), np.concatenate(Y)


def candidates():
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")),
        # n_jobs=1: multi-threaded predict adds ~80 ms overhead per single-frame prediction.
        "random_forest": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
        "svm_rbf": lambda: make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(C=10, gamma="scale", random_state=SEED), ensemble=False)),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                                                      max_iter=600, early_stopping=True,
                                                                      random_state=SEED)),
    }


# Cheapest-to-run first. Used to break ties: among configs whose score is within TIE_TOLERANCE
# of the best, the faster model wins (real-time use favours latency over noise-level gains).
SPEED_RANK = {"logreg": 0, "mlp": 1, "knn": 2, "svm_rbf": 3, "random_forest": 4}
TIE_TOLERANCE = 0.005


def select_best(results, score):
    top = max(score(r) for r in results)
    close = [r for r in results if score(r) >= top - TIE_TOLERANCE]
    return min(close, key=lambda r: (SPEED_RANK[r["model"]], -score(r), r["aug_copies"]))


def metrics(y_true, y_pred, labels):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_precision": float(p),
            "macro_recall": float(r), "macro_f1": float(f), "n": int(len(y_true))}


def save_confusion(y_true, y_pred, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.5 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return cm.tolist()


def main():
    rng = np.random.default_rng(SEED)
    REPORT_DIR.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)

    hands, y, _ = load_asl_now()
    labels = sorted(set(y))
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
    H = lambda ii: [hands[i] for i in ii]
    print(f"ASL-NOW: {len(y)} samples, {len(labels)} classes | train {len(tr)} val {len(va)} test {len(te)}")

    X_va = featurize(H(va))
    results = []
    for aug_copies in (0, 5):
        X_tr, Y_tr = expand_with_augmentation(H(tr), y[tr], aug_copies, rng)
        for name, make in candidates().items():
            t = time.perf_counter(); clf = make().fit(X_tr, Y_tr); fit_s = time.perf_counter() - t
            m = metrics(y[va], clf.predict(X_va), labels)
            m_train = metrics(Y_tr[:len(tr)], clf.predict(X_tr[:len(tr)]), labels)
            results.append({"model": name, "aug_copies": aug_copies, "val": m,
                            "train_acc": m_train["accuracy"], "fit_seconds": round(fit_s, 2)})
            print(f"  aug={aug_copies} {name:14s} train_acc={m_train['accuracy']:.3f} "
                  f"val_acc={m['accuracy']:.3f} val_f1={m['macro_f1']:.3f} ({fit_s:.1f}s)")

    best = select_best(results, lambda r: r["val"]["macro_f1"])
    print(f"Selected on validation: {best['model']} aug={best['aug_copies']}")

    # Refit on train+val, then a single evaluation on the untouched test split.
    trva = np.concatenate([tr, va])
    X_fit, Y_fit = expand_with_augmentation(H(trva), y[trva], best["aug_copies"], rng)
    final = candidates()[best["model"]]().fit(X_fit, Y_fit)
    X_te = featurize(H(te))
    pred_te = final.predict(X_te)
    test_m = metrics(y[te], pred_te, labels)
    cm_test = save_confusion(y[te], pred_te, labels, "ASL-NOW held-out test", REPORT_DIR / "confusion_test.png")
    print("TEST:", test_m)

    cross = None
    nitr = ROOT / "data" / "processed" / "nitr_landmarks.npz"
    if nitr.exists():
        h2, y2, _ = load_extracted("nitr_landmarks.npz")
        X2 = np.stack([hand_features(h[0]) for h in h2])
        p2 = final.predict(X2)
        conf2 = final.predict_proba(X2).max(1)
        present = sorted(set(y2))  # MediaPipe detects hands in only a few NITR classes; average over those
        cross = metrics(y2, p2, present)
        cross["classes_present"] = {c: int((y2 == c).sum()) for c in present}
        cross["accuracy_at_confidence"] = {
            str(t): {"kept_fraction": float((conf2 >= t).mean()),
                     "accuracy_on_kept": float(np.mean(p2[conf2 >= t] == y2[conf2 >= t])) if (conf2 >= t).any() else None}
            for t in (0.6, 0.8, 0.9)}
        cross["per_class_report"] = classification_report(y2, p2, labels=labels, output_dict=True, zero_division=0)
        save_confusion(y2, p2, labels, "Cross-dataset: NITR images (different signer)", REPORT_DIR / "confusion_cross_nitr.png")
        print("CROSS-DATASET (NITR):", {k: v for k, v in cross.items() if k != "per_class_report"})

    # Inference latency of feature extraction + prediction for one frame.
    one = hands[te[0]]
    for _ in range(20):
        final.predict_proba(hand_features(one[0])[None])
    t = time.perf_counter(); N = 500
    for _ in range(N):
        final.predict_proba(hand_features(one[0])[None])
    latency_ms = (time.perf_counter() - t) / N * 1000
    print(f"latency per frame (features+predict_proba): {latency_ms:.2f} ms")

    joblib.dump(final, MODEL_DIR / "model.joblib")
    meta = {"task": "ASL fingerspelling A-Z (static frames)", "feature_version": FEATURE_VERSION,
            "classes": labels, "model": best["model"], "aug_copies": best["aug_copies"], "seed": SEED,
            "train_data": "ASL-NOW (sid220/asl-now-fingerspelling @ 9b3c96ae, MIT), train+val splits",
            "test": test_m, "cross_dataset_nitr": {k: v for k, v in (cross or {}).items() if k != "per_class_report"},
            "latency_ms_per_frame": round(latency_ms, 3)}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    (REPORT_DIR / "results.json").write_text(json.dumps({
        "selection": results, "selected": best, "test": test_m,
        "test_per_class": classification_report(y[te], pred_te, labels=labels, output_dict=True, zero_division=0),
        "test_confusion": cm_test, "cross_dataset_nitr": cross, "latency_ms_per_frame": latency_ms}, indent=2))
    print("saved model ->", MODEL_DIR)


if __name__ == "__main__":
    main()
