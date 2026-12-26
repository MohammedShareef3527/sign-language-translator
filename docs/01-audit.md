# Phase 1 audit (2026-11-14)

> Historical record of the first audit, kept as written. The current state and plan are in
> `04-upgrade-audit.md`; architecture in `07-architecture.md`.

## The two original folders

`SignLanguageTranslator` (local) and `SignLanguageTranslator-GitHub` (clone of
github.com/Hcivic3527/sign-language-translator, commit `13afd77`) contained the **same code**:
six files byte-identical, `realtime_translator.py` differing by one trailing space.

Differences: the local folder also had `dataset/A.csv`, a working `test_voice.py` (empty in the
GitHub copy) and two virtualenvs (`venv`, `venv311` — the latter lacked scikit-learn/joblib).

Decision: the GitHub folder is the primary project (it has the remote and history). The dataset and
`test_voice.py` were copied in. A backup commit `f10a5ac` was made in the local folder before any change.

## Model finding

`model.pkl` is a `RandomForestClassifier` (200 trees, 42 features) whose `classes_ == ['A']`.
Every tree has depth 0. It predicted "A" with probability 1.0 for 1,000 uniform-random inputs and for
an all-zeros input. It was trained on a single class, so no recognition was ever learned, and any
accuracy reported by `train_model.py` (1.0) was meaningless.

## Dataset finding

1 class, 1,041 rows, no NaNs, no exact or 3-dp duplicates — but the median distance between
consecutive rows is ~35x smaller than between random rows (continuous burst capture, one session).
Raw coordinates; hand confined to x ≈ 0.70–0.90. One signer → signer-independent evaluation impossible.

## Code issues (original scripts, now in `legacy/`)

- `collect_data.py`: `cv2.waitKey` called twice per frame (dropped key presses); no normalization;
  no signer/session metadata; letter hardcoded.
- `train_model.py`: random frame-level split leaks near-identical frames into test; no per-class metrics;
  silently trains on one class.
- `realtime_translator.py`: no confidence threshold, no "no sign" class, blocking TTS freezes video.
- `SignLanguageTranslator.py` (now `legacy/rule_based_translator.py`): hand-written A/B/C rules;
  "C" rule actually matches an L-like shape; thumb test only valid for one handedness.
- No README, no requirements file, empty `.gitignore`, no web frontend/backend, no speech-to-text.
