"""Run MediaPipe HandLandmarker over a folder of labelled images and save the landmarks.

Expected layout: <root>/<LABEL>/<image>.jpg|png
Output: a .npz with
  hands   object array, one entry per image: array (n_hands, 21, 3), n_hands in {0,1,2}
  labels  str array
  paths   str array (relative to root)

Usage:
  python scripts/extract_landmarks.py <image_root> <out.npz>
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = Path(__file__).resolve().parents[1] / "models" / "mediapipe" / "hand_landmarker.task"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main(root: str, out: str) -> None:
    root_p = Path(root)
    files = sorted(p for p in root_p.rglob("*") if p.suffix.lower() in EXTS)
    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
    )
    hands_all, labels, paths = [], [], []
    with vision.HandLandmarker.create_from_options(opts) as lm:
        for i, f in enumerate(files):
            bgr = cv2.imread(str(f))
            if bgr is None:
                continue
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = lm.detect(img)
            hs = np.array([[[p.x, p.y, p.z] for p in h] for h in res.hand_landmarks], np.float32)
            hands_all.append(hs.reshape(-1, 21, 3))
            labels.append(f.parent.name)
            paths.append(str(f.relative_to(root_p)))
            if i % 1000 == 0:
                print(f"{i}/{len(files)}", flush=True)
    arr = np.empty(len(hands_all), dtype=object)
    arr[:] = hands_all
    np.savez_compressed(out, hands=arr, labels=np.array(labels), paths=np.array(paths))
    n = np.array([len(h) for h in hands_all])
    print(f"saved {len(n)} images -> {out}; hands detected: 0={int((n == 0).sum())} "
          f"1={int((n == 1).sum())} 2={int((n == 2).sum())}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
