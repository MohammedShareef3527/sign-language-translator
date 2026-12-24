"""Experiment: does the random frame-level split leak near-duplicate frames into the ASL test set?

ASL-NOW has no signer or session IDs. Frames captured in a burst are near-identical, so a random
split puts copies of the same moment in train and test. This script builds pseudo-sessions by
linking frames of the same letter whose features are closer than `t` (single linkage, connected
components) and compares 5-fold CV with a random split (StratifiedKFold) to a grouped split
(StratifiedGroupKFold), using the shipped model config (MLP, 5x augmentation).

Usage: python -m ml.experiments.asl_leakage
Writes reports/experiments/asl_leakage.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import radius_neighbors_graph

from ml.datasets import load_asl_now
from ml.train_asl import SEED, candidates, expand_with_augmentation, featurize, metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "experiments" / "asl_leakage.json"


def pseudo_sessions(X: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
    groups = np.empty(len(y), dtype=object)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        g = radius_neighbors_graph(X[idx], radius=t, mode="connectivity", include_self=False)
        _, comp = connected_components(g, directed=False)
        groups[idx] = [f"{c}:{k}" for k in comp]
    return groups.astype(str)


def cv(hands, y, splitter, groups, model, aug):
    labels = sorted(set(y))
    out = []
    for tr, te in splitter.split(np.zeros(len(y)), y, groups):
        rng = np.random.default_rng(SEED)
        Xtr, Ytr = expand_with_augmentation([hands[i] for i in tr], y[tr], aug, rng)
        clf = candidates()[model]().fit(Xtr, Ytr)
        out.append(metrics(y[te], clf.predict(featurize([hands[i] for i in te])), labels))
    acc = np.array([m["accuracy"] for m in out]); f1 = np.array([m["macro_f1"] for m in out])
    return {"acc_mean": float(acc.mean()), "acc_std": float(acc.std()), "f1_mean": float(f1.mean()), "f1_std": float(f1.std())}


def main():
    hands, y, _ = load_asl_now()
    X = featurize(hands)
    rnd = np.median(np.linalg.norm(X - X[np.random.default_rng(0).permutation(len(X))], axis=1))
    report = {"n": int(len(y)), "median_random_pair_distance": float(rnd), "runs": []}
    print(f"ASL-NOW: {len(y)} frames; median random-pair feature distance {rnd:.2f}")

    base = cv(hands, y, StratifiedKFold(5, shuffle=True, random_state=SEED), None, "mlp", 5)
    report["random_split"] = base
    print(f"random split      : acc {base['acc_mean']:.3f} ± {base['acc_std']:.3f}  macro-F1 {base['f1_mean']:.3f}")

    for frac in (0.05, 0.10, 0.15):
        t = frac * rnd
        g = pseudo_sessions(X, y, t)
        n_groups = len(set(g))
        sizes = np.bincount(np.unique(g, return_inverse=True)[1])
        r = cv(hands, y, StratifiedGroupKFold(5, shuffle=True, random_state=SEED), g, "mlp", 5)
        r.update({"link_threshold_fraction": frac, "n_groups": n_groups,
                  "largest_group": int(sizes.max()), "singletons": int((sizes == 1).sum())})
        report["runs"].append(r)
        print(f"grouped (t={frac:.2f}): {n_groups} groups (largest {sizes.max()}), "
              f"acc {r['acc_mean']:.3f} ± {r['acc_std']:.3f}  macro-F1 {r['f1_mean']:.3f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
