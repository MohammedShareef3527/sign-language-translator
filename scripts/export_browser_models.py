"""Export the trained letter classifiers for in-browser inference.

Writes frontend/public/classifiers/{asl,isl}_letters.json (format "signa.classifier/1") and
tests/fixtures/classifier_parity.json (landmarks + the probabilities scikit-learn gives for them),
which frontend/src/lib/classifier.test.ts uses to check the TypeScript forward pass.

The browser model is the same model, not a re-training: StandardScaler statistics and the
MLP / logistic-regression weights are copied as float32. The export refuses to write if the
float32 forward pass computed here differs from predict_proba by more than 1e-4 on real frames.

Re-run after retraining:  python scripts/export_browser_models.py
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.datasets import load_extracted  # noqa: E402
from ml.features import FEATURES  # noqa: E402

OUT_DIR = ROOT / "frontend" / "public" / "classifiers"
FIXTURE = ROOT / "tests" / "fixtures" / "classifier_parity.json"
FORMAT = "signa.classifier/1"
TOLERANCE = 1e-4
META_KEYS = ("task", "model", "train_data", "test", "cv", "evaluation", "cross_dataset_nitr")


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def tensor(a: np.ndarray) -> dict:
    a = np.asarray(a)
    return {"shape": list(a.shape), "data": b64(a)}


def export(folder: str) -> tuple[dict, object]:
    src = ROOT / "models" / folder / "model.joblib"
    meta = json.loads((ROOT / "models" / folder / "metadata.json").read_text())
    pipe = joblib.load(src)
    scaler, clf = pipe.steps[0][1], pipe.steps[-1][1]
    assert type(scaler).__name__ == "StandardScaler", folder
    name = type(clf).__name__
    if name == "MLPClassifier":
        assert clf.out_activation_ == "softmax", "only multi-class softmax MLPs are supported"
        layers = [{"W": tensor(W), "b": tensor(b), "activation": clf.activation}
                  for W, b in zip(clf.coefs_, clf.intercepts_)]
        layers[-1]["activation"] = "softmax"
    elif name == "LogisticRegression":
        assert clf.coef_.shape[0] == len(clf.classes_) > 2, "multinomial logistic regression expected"
        layers = [{"W": tensor(clf.coef_.T), "b": tensor(clf.intercept_), "activation": "softmax"}]
    else:
        raise SystemExit(f"{folder}: unsupported classifier {name}")
    doc = {
        "format": FORMAT,
        "feature_version": meta["feature_version"],
        "classes": [str(c) for c in clf.classes_],
        "scaler": {"mean": tensor(scaler.mean_), "scale": tensor(scaler.scale_)},
        "layers": layers,
        "source": {"file": f"models/{folder}/model.joblib", "sha256": hashlib.sha256(src.read_bytes()).hexdigest()},
        "metadata": {k: meta[k] for k in META_KEYS if k in meta},
    }
    return doc, pipe


def forward32(doc: dict, x: np.ndarray) -> np.ndarray:
    """The browser's computation, in float32, from the exported document only."""
    dec = lambda t: np.frombuffer(base64.b64decode(t["data"]), dtype="<f4").reshape(t["shape"])
    h = ((x.astype(np.float32) - dec(doc["scaler"]["mean"])) / dec(doc["scaler"]["scale"])).astype(np.float32)
    for layer in doc["layers"]:
        h = h @ dec(layer["W"]) + dec(layer["b"])
        if layer["activation"] == "relu":
            h = np.maximum(h, 0)
        elif layer["activation"] == "softmax":
            h = np.exp(h - h.max(axis=-1, keepdims=True))
            h = h / h.sum(axis=-1, keepdims=True)
        elif layer["activation"] != "identity":
            raise SystemExit(f"unsupported activation {layer['activation']}")
    return h


def largest(hands):
    return max(hands, key=lambda h: float(np.ptp(h[:, 0]) * np.ptp(h[:, 1])))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    asl_samples = json.loads((ROOT / "tests" / "fixtures" / "asl_now_samples.json").read_text())["samples"]
    isl_hands, _, _ = load_extracted("isl_viit_letters.npz")
    nitr_hands, _, _ = load_extracted("nitr_landmarks.npz")
    frames = {
        "asl": [[np.asarray(s["hand"], np.float32)] for s in asl_samples]
               + [[np.asarray(h, np.float32) for h in hs] for hs in nitr_hands],
        "isl": [[np.asarray(h, np.float32) for h in hs] for hs in isl_hands],
    }
    cases = []
    for lang, folder in (("asl", "asl_letters"), ("isl", "isl_letters")):
        doc, pipe = export(folder)
        feat = FEATURES[doc["feature_version"]]
        X = np.stack([feat(largest(hs)) if doc["feature_version"].startswith("single") else feat(hs)
                      for hs in frames[lang]]).astype(np.float64)
        ref, got = pipe.predict_proba(X), forward32(doc, X)
        err = float(np.abs(ref - got).max())
        if err > TOLERANCE:
            raise SystemExit(f"{lang}: float32 export differs from predict_proba by {err:.2e} (> {TOLERANCE})")
        out = OUT_DIR / f"{folder}.json"
        out.write_text(json.dumps(doc, separators=(",", ":")))
        print(f"{lang}: wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB), "
              f"max |p_browser - p_sklearn| = {err:.1e} over {len(X)} frames")
        rng = np.random.default_rng(0)
        for i in rng.choice(len(X), min(6, len(X)), replace=False):
            hs = [np.round(h, 6).astype(np.float32) for h in frames[lang][i]]  # what the fixture stores
            x = feat(largest(hs)) if doc["feature_version"].startswith("single") else feat(hs)
            cases.append({"lang": lang, "hands": [h.tolist() for h in hs],
                          "expected": np.round(pipe.predict_proba(np.asarray(x, np.float64)[None])[0], 7).tolist()})
    FIXTURE.write_text(json.dumps({
        "about": "predict_proba of models/*/model.joblib for real frames, for the browser classifier parity test. "
                 "Landmarks from ASL-NOW (MIT) and the VIIT ISL dataset (CC BY 4.0); see data/ATTRIBUTION.md. "
                 "Regenerate: python scripts/export_browser_models.py",
        "cases": cases,
    }))
    print(f"wrote {FIXTURE.relative_to(ROOT)} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
