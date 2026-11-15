# Third-party data attribution

Raw downloads live in `data/external/` (git-ignored). Derived landmark files in `data/processed/`
and the trained models in `models/` are derived from the datasets below.

## ASL-NOW fingerspelling
- Source: https://huggingface.co/datasets/sid220/asl-now-fingerspelling (revision `9b3c96ae`)
- Author: sid220 — License: MIT (DOI 10.57967/hf/1494)
- Used for: training and in-dataset testing of `models/asl_letters`.
- Download: `python scripts/download_asl_now.py`

## Multimodal ISL Dataset for English and Marathi Alphabets
- Source: https://data.mendeley.com/datasets/2tj6c7pzfk/1
- Authors: Hambir, Khandagale, Cherian, Gaikwad (Vishwakarma Institute of Information Technology, Pune)
- License: CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/
- Used: English RGB images (A–Z) → MediaPipe landmarks (`data/processed/isl_viit_letters.npz`);
  training and cross-validation of `models/isl_letters`. Changes: landmarks extracted, padded
  duplicates removed.

## ISL Hand Gesture Dataset (NIT Rourkela)
- Source: https://data.mendeley.com/datasets/n34wm8sb3x/1 — Contributor: Sougatamoy Biswas
- License: CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/
- Note: despite the dataset name, the images show one-handed **ASL** fingerspelling handshapes
  (verified by inspection of all 26 classes). Used only as an ASL cross-dataset test set,
  never for training. Changes: landmarks extracted (`data/processed/nitr_landmarks.npz`).

## MediaPipe Hand Landmarker model
- `models/mediapipe/hand_landmarker.task` — Google, Apache License 2.0
- https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
