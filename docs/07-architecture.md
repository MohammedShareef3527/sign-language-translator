# Architecture

Signa recognises fingerspelled letters (A–Z) in **ASL** and **ISL** from a webcam. Everything needed
to translate runs in the browser; a small Python server is only needed to collect test recordings.

```mermaid
flowchart LR
  subgraph Browser
    cam[Camera] --> mp[MediaPipe Hand Landmarker<br/>WASM, GPU or CPU]
    mp -->|21 points per hand| feat[features.ts<br/>wrist-relative, palm-scaled]
    feat --> clf[classifier.ts<br/>exported MLP / logistic regression]
    clf --> cal{Personal<br/>calibration?}
    cal -->|optional, local samples| fuse[personalize.ts]
    cal --> smooth
    fuse --> smooth[recognizer.ts<br/>smoothing, 0.8 gate, hold 0.8 s]
    smooth --> text[Text, word suggestions,<br/>speech output, history]
  end
  subgraph "Python server (optional)"
    api[FastAPI backend/app.py]
    rec[(data/recordings<br/>consented landmarks)]
  end
  clf -. model files missing .-> api
  mp -. recording mode only .-> api --> rec
  subgraph "Offline (Python)"
    data[(ASL-NOW, VIIT)] --> train[ml/train_asl.py, ml/train_isl.py] --> models[(models/*)]
    models --> export[scripts/export_browser_models.py] --> clf
    rec --> evals[scripts/evaluate_recordings.py<br/>scripts/evaluate_motion_baseline.py]
  end
```

## Runtime: one frame, start to finish

1. **Hand tracking** (`frontend/src/lib/handTracker.ts`): MediaPipe 0.10.14, self-hosted WASM and model
   (`/mediapipe/wasm`, `/models/hand_landmarker.task`). ASL tracks 1 hand, ISL 2.
2. **Features** (`frontend/src/lib/features.ts`): a tested port of `ml/features.py`. Translate to the
   wrist, scale by palm size, add fingertip distances (ASL 73 features; ISL 152 for up to two hands).
3. **Classifier** (`frontend/src/lib/classifier.ts`): the trained scikit-learn model exported to JSON
   (`frontend/public/classifiers/*.json`). Parity tests compare it with `predict_proba`. If the files
   can't load, frames go to `POST /api/predict`, which runs the original model.
4. **Personal calibration** (optional, `personalize.ts`): the user's own samples, stored in
   localStorage, are fused with the model's probabilities.
5. **Smoothing** (`recognizer.ts`): exponential moving average; a letter is added only after it stays
   ≥ 80% for 0.8 s, and repeating it needs a relaxed hand in between.
6. **Output**: editable text, "Did you mean" suggestions from each letter's probabilities
   (`wordSuggest.ts`, never applied automatically), speech output and voice replies (Web Speech API),
   history in localStorage.

Camera lifecycle: `useSignRecognition` owns the loop; `cameraSession.ts` makes sure a start abandoned
mid-load (page left, stop pressed) or a failed model load never leaves the camera on.

## Pages

| Route | Purpose | Needs the server |
|---|---|---|
| `/` | Landing page (three.js scene, lazy-loaded) | No |
| `/translate` | Live translator | No |
| `/calibrate` | Personal calibration (8 frames per letter, local only) | No |
| `/learn` | Lessons, webcam practice, quiz, progress (local only) | No |
| `/record` | Still-frame test recordings (consented, signer codes) | Yes |
| `/record/sequences` | Movement recordings for J/Z research | Yes |

## Backend (`backend/`)

FastAPI, no database. Endpoints: `GET /api/health`, `POST /api/predict` (fallback), the recording
endpoints (`/api/recordings`, `/api/sequences`, off unless `SIGNA_RECORDINGS` is on), and
`GET /models/hand_landmarker.task`. In production it also serves the built frontend: page routes fall
back to `index.html`, while unknown `/api` paths and missing files get real 404s.

## Machine learning (`ml/`, `scripts/`)

| Piece | File |
|---|---|
| Feature versions (registry; old models keep working) | `ml/features.py` |
| Training and model selection | `ml/train_asl.py`, `ml/train_isl.py` |
| Augmentation | `ml/augment.py` |
| Personal calibration (reference implementation) | `ml/personalize.py` |
| Confidence calibration tools (temperature scaling, ECE) | `ml/calibration.py` |
| Temporal recordings loader | `ml/sequences.py` |
| J/Z trajectory features (baseline, not deployed) | `ml/trajectory.py` |
| Export for the browser | `scripts/export_browser_models.py` |
| Evaluation on recordings | `scripts/evaluate_recordings.py`, `scripts/evaluate_motion_baseline.py` |
| Experiments | `ml/experiments/` (leakage, calibration on NITR, confidence on NITR) |

Model details and every reported number: `03-model-training.md`.

## Keeping Python and the browser in step

The same logic exists twice (Python for training and evaluation, TypeScript for the app), so tests pin them together:

| Check | Test |
|---|---|
| Features (`features.ts` vs `ml/features.py`) | `personalize.test.ts` with `tests/fixtures/personalize_parity.json` |
| Exported classifier vs scikit-learn `predict_proba` | `classifier.test.ts` with `tests/fixtures/classifier_parity.json`; `tests/test_browser_models.py` fails if a model was retrained but not exported |
| Personal calibration | `personalize.test.ts` with `tests/fixtures/personalize_parity.json` |
| Sequence validation rules | `sequence.test.ts` (browser rules equal the server's) |

## Technology

| Layer | Stack |
|---|---|
| Frontend | React 19, TypeScript 7, Vite 8, React Router 7, motion, three.js |
| Hand tracking | MediaPipe Tasks Vision 0.10.14 (browser), MediaPipe 0.10.14 (Python, training only) |
| Backend | Python 3.11, FastAPI, Uvicorn, NumPy, scikit-learn 1.9, joblib |
| Tests | pytest (backend, ML), `node --test` (frontend logic, Node 22.18+) |
| Delivery | Docker (multi-stage), GitHub Actions (tests, build, image smoke test), static-host configs |
