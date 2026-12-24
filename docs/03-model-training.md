# Phase 4–5 — Model training and evaluation (2026-11-15)

All numbers below come from actual runs (`reports/*/train_log.txt`, `reports/*/results.json`).
Reproduce with `python -m ml.train_asl` and `python -m ml.train_isl` (seed 42).

## Pipeline

1. **Landmarks:** MediaPipe Hand Landmarker (`models/mediapipe/hand_landmarker.task`, the same
   model the web app runs), 21 points × (x, y, z) per hand.
2. **Features (`ml/features.py`):** translate to the wrist, scale by palm size (wrist → middle-finger
   knuckle), add the 10 fingertip-to-fingertip distances. This removes hand position and distance from the camera.
   - ASL: one hand → 73 features.
   - ISL: up to two hands ordered left-to-right + presence flags + relative wrist offset → 152 features.
3. **Augmentation (`ml/augment.py`), training data only:** mirror (left-handed signers), ±15° rotation,
   0.8–1.25 aspect-ratio stretch (different webcams), landmark jitter.
4. **Models compared:** logistic regression, k-NN, random forest, RBF-SVM (calibrated), MLP (256-128),
   each with and without augmentation. Selection uses validation data only. Ties (within 0.005
   macro-F1) go to the faster model.

Why not LSTM/Transformer: every target here is a *static* handshape and the data is single frames.
Sequence models need video sequences of dynamic signs (word-level phase).

## ASL letters — `models/asl_letters` (MLP, 5× augmentation)

| Evaluation | n | Accuracy | Macro P | Macro R | Macro F1 |
|---|---|---|---|---|---|
| ASL-NOW held-out test (evaluated once) | 319 | **0.978** | 0.979 | 0.982 | **0.980** |
| Cross-dataset: NITR images, different signer + camera | 485 | **0.351** | 0.429 | 0.281 | **0.328** |

- Split: 70/15/15 stratified random. **ASL-NOW has no signer IDs**, so test frames may come from
  signers seen in training. The 97.8% is an in-distribution number, not a new-user number.
- Train accuracy 0.997 vs val 0.969 → mild overfitting, limited by augmentation + early stopping.
- Weakest test letters: A (F1 0.86), P (0.91), S (0.92). A/S/E/M/N/T are closed-fist shapes.
- The cross-dataset set is skewed: MediaPipe found hands in only 485 of 14,347 NITR images (tight crops
  with the hand cut off at the edge), and 438 of those are "C". Most errors are C→O. Per class: G 15/19, S 11/13, J 0/6.
- Confidence helps: on NITR, keeping predictions with confidence ≥ 0.9 gives 85% accuracy on the kept
  8% of frames (≥ 0.8: 72% on 17%). The live app must use a confidence threshold.
- Latency: 1.1 ms per frame (features + predict_proba, CPU).

## ISL letters — `models/isl_letters` (logistic regression, 10× augmentation)

| Evaluation | n | Accuracy | Macro F1 |
|---|---|---|---|
| Repeated stratified 5-fold CV (×3) | 451 | **0.972 ± 0.018** | **0.971 ± 0.019** |

- Data: 455 unique photos after removing 65 padded duplicates. 451 have ≥ 1 hand detected; 14–20 per letter.
- **Participant IDs are unavailable**, so the same 4 people appear in training and test folds, often from the
  same photo session. **This estimate is optimistic** for a new signer.
- Weakest letters (out-of-fold): P (F1 0.89), N (0.91), K (0.92), S (0.92).
- C, I, L, O, U, V are detected with one hand most of the time, which matches ISL (they are one-handed).
- Latency: 0.64 ms per frame.

## What these results do and do not show

- They show the pipeline learns real handshape distinctions (the old `model.pkl` learned nothing).
- They do **not** show performance on new users. The only independent ASL test was 35%, and no
  independent ISL test exists yet.
- **Next step:** record a signer-independent test set (several people, different rooms/lighting, never
  used for training), via a recording mode in the web app. Target: ≥ 3 people × 26 letters × ~20
  frames per language. Those recordings can then also be used for training with a proper by-signer split.

## Experiment: joint-angle features (`single_hand_v2`, 2026-12-23) — not adopted

`ml/features.py` defines `single_hand_v2` / `two_hand_v2`: v1 plus 15 finger-joint bend angles and
4 spread angles between neighbouring fingers. Angles are invariant to in-plane rotation, scale,
position and mirroring, so the hope was better transfer to new signers and cameras.
ASL was retrained with the unchanged protocol (selected: MLP, 5× augmentation):

| ASL | v1 (shipped) | v2 |
|---|---|---|
| ASL-NOW held-out test: accuracy / macro F1 | 0.978 / 0.980 | 0.984 / 0.987 |
| NITR cross-dataset: accuracy / macro F1 | 0.351 / 0.328 | 0.202 / 0.406 |
| NITR, confidence ≥ 0.8: accuracy on kept (kept) | 0.72 (17%) | 0.16 (39%) |
| NITR letters other than C: accuracy (n = 47) | 0.55 | 0.47 |

v2 fits the training signers slightly better but did **not** transfer better. The macro-F1 gain on
NITR comes from "B", which has a single frame. v2 confidently calls this signer's C an O, which matters
because the app relies on the confidence threshold. The shipped models stay on v1. Re-run this comparison
once signer-independent recordings exist: NITR is effectively a one-letter test (438 of 485 frames are C).
To try it: set `FEATURE_VERSION` in `ml/train_asl.py` / `ml/train_isl.py`. The backend loads any
version listed in `ml.features.FEATURES`.

## Not yet supported

- J and Z are motion letters. The models classify them from a single frame (a snapshot of the motion).
- No "no sign / resting hand" class. The app must handle this with the confidence threshold and smoothing.
- Word-level signs and continuous signing need different (video) data: ASL PopSign/Kaggle ISLR (needs
  your Kaggle account), ISL INCLUDE (56.8 GB).
