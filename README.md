# Signa — Sign Language Translator

Real-time fingerspelling recognition (letters A–Z) for **ASL** (American Sign Language) and
**ISL** (Indian Sign Language) from a webcam, as a web app.

Hand tracking (MediaPipe) **and** the letter classifiers run **in the browser**: translation, calibration
and Learning mode work as a static site with no server, and camera video never leaves the browser.
The Python backend is needed only for recording mode (test data), and as a fallback for
classification if the exported model files can't be loaded.

## Status

| Area | Status |
|---|---|
| ASL letters model | Trained (MLP). 97.8% on held-out ASL-NOW test frames; **35% on a different signer/camera** (see `docs/03-model-training.md`). |
| ISL letters model | Trained (logistic regression). 97.2% ± 1.8 in 5-fold CV — optimistic, same 4 signers across folds. |
| Translator web app | Working: camera, live landmarks, confidence, hold-to-accept smoothing, text editing, speech output, voice replies (Chrome/Edge), history, and "Did you mean" word suggestions from the model's runner-up letters (offered, never applied automatically; benefit not yet measured). |
| Personal calibration | Working: `/calibrate` records 8 frames per letter, stored only in this browser; the translator blends them with the shared model (toggle in the header). On the one unseen-signer set available (NITR) it lifted ASL accuracy from 35% to 98%. That is a small, optimistic proxy (see `docs/03-model-training.md`). |
| Learning mode | Working: `/learn` has lessons that show one real dataset frame per letter, webcam practice with live feedback, a timed quiz (it can focus on weak letters), and progress tracking, all stored in this browser. The demonstrations have **not** been reviewed by a fluent signer; feedback is only as good as the recognizer. |
| Recording mode (signer-independent test data) | Working: `/record` saves consented landmark frames; `python scripts/evaluate_recordings.py` scores them. Recording is on locally and off in the Docker image (`SIGNA_RECORDINGS`); uploads are capped at 1 MB and disk use at 1 GB. |
| Recording mode v2 (movement sequences) | Working: `/record/sequences` records timestamped landmark sequences (2 s held letters, 3 s for J/Z), with a replay review, quality checks shared with the server, and upload/disk limits. **Data collection only: there is no J/Z motion model yet** (see `docs/05-temporal-recordings.md`). |
| In-browser inference | Working: the same trained models, exported to JSON (`scripts/export_browser_models.py`) and checked against scikit-learn (max probability difference 2.5e-6 on 1,000+ real frames). |
| Landing page | "Paper Sky": procedural WebGL sky + real-landmark hand (three.js, lazy-loaded, pauses off-screen, still frame for reduced motion, CSS fallback). |

Real-world accuracy on new signers has **not** been measured yet — that needs the recording mode.
The full audit and upgrade plan is in `docs/04-upgrade-audit.md`.

## Run it

Requires Python 3.11 and Node 20+.

```bash
# one-time setup
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt      # Windows (use .venv/bin/pip elsewhere)
cd frontend && npm install && npm run build && cd ..

# start (serves the app and the API on one port)
.venv\Scripts\python -m uvicorn backend.app:app --port 8000
```

Open http://127.0.0.1:8000, choose **Start translating**, allow the camera.

Without Python: `cd frontend && npm install && npm run dev` (or `npm run build && npm run preview`)
gives the translator, calibration and Learning mode. Recording mode then reports that its service is unavailable.

### Development (hot reload)

```bash
.venv\Scripts\python -m uvicorn backend.app:app --port 8000 --reload   # terminal 1
cd frontend && npm run dev                                               # terminal 2 → http://127.0.0.1:5180
```

### Tests

```bash
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest tests -q        # backend API + features
cd frontend && npm test                         # smoothing, features, classifier and calibration parity
```

GitHub Actions (`.github/workflows/ci.yml`) runs both test suites and the frontend build on every
push to `main` and on pull requests.

## Deploy

The `Dockerfile` builds the frontend and serves it with the API from one small container
(server dependencies only: `requirements-server.txt`; no MediaPipe/OpenCV on the server).

```bash
docker build -t signa .
docker run -p 8000:8000 signa        # http://localhost:8000
```

It listens on `$PORT`, so it runs as-is on container hosts such as Render, Railway, Fly.io or
Google Cloud Run. Browsers only allow the camera on `https://` (or `localhost`), which these hosts
provide. Recording mode is **off** in the container (`SIGNA_RECORDINGS=off`): a public server should
not accept files from anyone, and container disks are wiped on redeploy. Set `SIGNA_RECORDINGS=on`
only for a private deployment with a persistent volume at `/app/data/recordings`.

### Static hosting (no server)

`cd frontend && npm run build` writes a self-contained site to `frontend/dist/`: the app, MediaPipe's WASM,
`models/hand_landmarker.task` and the exported classifiers (about 9 MB in all, mostly the hand model).
Any static host works (Netlify, Vercel, GitHub Pages, S3, ...) if it serves it over `https://` and
sends unknown paths to `index.html` (the app uses client-side routes such as `/translate`).
Recording mode is not available on a static host.

## How recognition works

1. MediaPipe Hand Landmarker (browser, GPU when available) → 21 points per hand.
   ASL tracks 1 hand (≈50 ms/frame on an Intel UHD laptop GPU); ISL tracks 2 (≈100 ms/frame).
2. The browser converts points to wrist-relative, palm-scaled features (`frontend/src/lib/features.ts`,
   a tested port of `ml/features.py`) and runs the exported classifier (`frontend/src/lib/classifier.ts`)
   for class probabilities. If the exported model can't be loaded it sends the points to `POST /api/predict`,
   which runs the original scikit-learn model.
3. If the user has calibrated, their own samples are blended with the model's probabilities in the browser
   (`frontend/src/lib/personalize.ts`, an exact port of `ml/personalize.py`).
4. The browser smooths probabilities over time (`frontend/src/lib/recognizer.ts`). A letter is
   added only after it stays ≥ 80% confident for 0.8 s; repeating a letter requires relaxing the
   hand in between. Lower-confidence guesses are shown as "Unsure" and never added.

## Retrain the models

```bash
python scripts/download_asl_now.py                      # ASL-NOW (MIT)
python -m ml.train_asl                                  # -> models/asl_letters, reports/asl_letters
python -m ml.train_isl                                  # -> models/isl_letters, reports/isl_letters
```

After retraining, export the models for the browser: `python scripts/export_browser_models.py`
(a test fails until you do). ISL source images must be downloaded manually first — see `docs/02-datasets.md` and `data/ATTRIBUTION.md`.

## Project layout

```
backend/         FastAPI app (prediction API, recordings API, serves the built frontend)
frontend/        React + Vite + TypeScript web app
ml/              Features, augmentation, dataset loaders, training scripts, personal calibration, experiments/
models/          Trained classifiers + MediaPipe hand_landmarker.task
data/            Processed landmarks, attribution; external/ and recordings/ are git-ignored
reports/         Training logs, metrics, confusion matrices
docs/            Audit, dataset licensing, training report, upgrade plan, temporal recording format
legacy/          Original desktop scripts (archived)
tests/           Backend tests, parity fixtures for the browser code
```

## Author

**Mohammed Shamsul Qhadri Shareef**
GitHub: [@MohammedShareef3527](https://github.com/MohammedShareef3527)
