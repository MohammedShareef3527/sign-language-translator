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

## Experiment: does the random split leak near-duplicate frames? (2026-12-24)

Each ASL-NOW frame's nearest neighbour is ~10× closer than a random pair of frames, which suggests burst
capture. ASL-NOW has no signer or session IDs, so `python -m ml.experiments.asl_leakage` builds
pseudo-sessions: frames of the same letter closer than *t* × the median random-pair distance are
linked into one group. It then compares 5-fold CV with random folds to folds that keep each group
together. Same model config as shipped (MLP, 5× augmentation).

| Split | Groups (largest) | Accuracy | Macro F1 |
|---|---|---|---|
| Random (as in `train_asl.py`) | — | 0.970 ± 0.009 | 0.971 |
| Grouped, t = 0.05 | 1991 (8) | 0.968 ± 0.010 | 0.970 |
| Grouped, t = 0.10 | 1236 (41) | 0.954 ± 0.016 | 0.952 |
| Grouped, t = 0.15 | 663 (66) | 0.869 ± 0.075 | 0.849 |

Exact-burst duplicates barely matter. Holding out whole clusters of similar frames costs 2–10 points.
At t = 0.15 a cluster can hold genuinely different poses, so that row partly measures unseen-pose
variation rather than leakage. Conclusion: the published 97.8% is somewhat optimistic; a fair
in-dataset figure is roughly 0.87–0.97. The real problem is the gap to new signers (0.35 on NITR),
which leakage does not explain. No model change follows from this. Future training on recordings
must split by signer (recordings carry signer codes, so this is straightforward).

## Personal calibration (2026-12-24) — adopted, opt-in per user

The shared models fail on new signers (ASL: 35% on NITR). Instead of retraining, a user can record
8 frames per letter on the `/calibrate` page. In the browser, these samples are combined with the
shared model: the user's nearest samples per letter give Gaussian-kernel evidence, merged by
weighted product with the model's probabilities (`ml/personalize.py` has the full method;
`frontend/src/lib/personalize.ts` is an exact port, checked by parity tests). Samples stay in the
browser's localStorage. Nothing is trained or uploaded.

Evaluation: `python -m ml.experiments.calibration_nitr`. NITR is the only data in the project from a
signer the model never saw. For each letter with more than *k* frames, *k* frames are calibration
samples and the rest are the test set. 30 random draws; same test frames before and after.

| NITR, k = 3 (6 letters calibrated) | Shared model | + calibration (w = 0.7) |
|---|---|---|
| Accuracy | 0.352 | **0.985** |
| Macro recall over the 7 present letters | 0.279 | **0.541** |
| Accepted by the app's 0.8 gate and correct | 0.116 | **0.974** |
| Accepted by the 0.8 gate and wrong | 0.040 | 0.003 |

How the method was chosen, and why these numbers are optimistic:
- A first design mixed probabilities linearly and let calibration move probability only between
  calibrated letters. It did nothing on NITR (accuracy 0.352 → 0.348), because the model's errors go
  to letters this signer never calibrated (C is read as O 223 times, as Q 71 times). Capping
  each letter's distance and giving uncalibrated letters a neutral distance fixed this.
- A linear-distance softmax gave the right letter but flat probabilities (few frames passed the
  0.8 gate). A Gaussian kernel fixed that. `d0` = 4 and `w` = 0.7 were picked on this same
  data from a 3×3×3 grid. `w` = 0.9 scored higher on macro recall (0.705) but was not chosen, to
  avoid fitting one signer.
- Parameters were tuned on the test signer, calibration and test frames come from one photo session,
  and accuracy is dominated by C. Expect lower numbers in real use, and re-run the comparison with
  recordings from several people (ideally calibrate in one session and test in another).
- With k = 10 only C, G and S have enough frames to be calibrated, so macro recall drops (0.40): the
  uncalibrated letters are no better than before. Calibrating all letters matters.

The `/calibrate` page also shows each user their own before/after on their samples (leave-one-out),
plus a per-letter quality rating that flags letters whose samples look like another letter.

## Confidence calibration (2026-12-26) — tooling only, nothing applied

The translator accepts a letter only at ≥ 80% confidence, so confidence has to mean what it says.
`python -m ml.experiments.confidence_nitr` measures the shipped ASL model on NITR, the one
unseen-signer set (485 frames, 438 of them C, one signer):

| NITR, shipped ASL model | Value |
|---|---|
| Accuracy | 0.351 |
| Expected calibration error (ECE) | 0.264 |
| Confidence 0.4–0.5: accuracy (n) | 0.20 (128) |
| Confidence 0.7–0.8: accuracy (n) | 0.32 (56) |
| Confidence 0.9–1.0: accuracy (n) | 0.85 (41) |
| 0.8 gate: frames kept / accepted and wrong | 16.9% / 4.7% of all frames |

The model is overconfident on this signer. Temperature scaling (`ml/calibration.py`) divides the
log-probabilities by one number T and never changes the top letter. Fitted *on NITR itself*, T = 3.08
brings ECE to 0.083, but the 0.8 gate then keeps only 2.1% of frames: the translator would almost never
accept a letter. That fit uses the test signer, so it is an upper bound and is not applied anywhere.
The lesson: calibration can make confidence honest, but it does not make the model work for a new
signer; personal calibration and signer-diverse training data address that.

How a temperature will be judged: `scripts/evaluate_recordings.py` now reports ECE, NLL and the gate's
outcomes on recordings, and, with 2+ signers, fits T on the other signers and scores it on the held-out
one (leave-one-signer-out). Only a T that helps held-out signers should be considered for the app, and
the gate threshold would then need re-tuning with it.

## Not yet supported

- J and Z are motion letters. The models classify them from a single frame (a snapshot of the motion).
- No "no sign / resting hand" class. The app must handle this with the confidence threshold and smoothing.
- Word-level signs and continuous signing need different (video) data: ASL PopSign/Kaggle ISLR (needs
  your Kaggle account), ISL INCLUDE (56.8 GB).
