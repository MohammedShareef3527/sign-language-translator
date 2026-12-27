# Signa — Sign Language Translator

[![CI](https://github.com/MohammedShareef3527/sign-language-translator/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MohammedShareef3527/sign-language-translator/actions/workflows/ci.yml)

Real-time **fingerspelling recognition** (letters A–Z) for **ASL** (American Sign Language) and **ISL**
(Indian Sign Language) from a webcam, as a web app.

Hand tracking (MediaPipe) **and** the letter classifiers run **in the browser**: translation, personal
calibration and Learning mode work as a static site with no server, and camera video never leaves the
browser tab. A small Python server is only needed to collect consented test recordings.

| Landing page | Translator (before camera access) |
|---|---|
| ![Landing page](docs/screenshots/landing.png) | ![Translator](docs/screenshots/translator.png) |
| **Learning mode** | **Translator on a phone (390 px)** |
| ![Learning mode](docs/screenshots/learning-mode.png) | <img src="docs/screenshots/translator-mobile.png" alt="Translator on a phone" width="260"> |

Screenshots are of the real app (headless Chrome, so they show the pages before the camera is allowed).

## What works, and how well

| Feature | Status |
|---|---|
| Live translator (ASL/ISL letters, confidence, hold-to-accept, text editing, speech output, voice replies in Chrome/Edge, history) | Working |
| "Did you mean" word suggestions from each letter's runner-up probabilities (offered, never applied automatically) | Working; benefit not measured |
| Personal calibration: 8 frames per letter, stored only in this browser | Working |
| Learning mode: lessons with real dataset poses, webcam practice, timed quiz, weak-letter practice, progress | Working; poses **not yet reviewed by a fluent signer** |
| Recording mode: consented still frames (`/record`) and movement sequences (`/record/sequences`) | Working; **no recordings collected yet** |
| In-browser inference, with the server as fallback | Working; parity-tested against scikit-learn |
| J/Z movement recognition | **Not supported.** Evaluation tooling is ready, waiting for real recordings |
| Confidence calibration (temperature scaling) | **Not applied.** Tooling ready; measured overconfidence on an unseen signer |

Model results (details and caveats in [docs/03-model-training.md](docs/03-model-training.md)):

| Model | In-dataset | New signer |
|---|---|---|
| ASL letters (MLP, 73 landmark features) | 97.8% on held-out ASL-NOW frames (319 frames; about 87–97% when near-duplicate frames are kept out of the test split) | **35%** on the one available unseen-signer set (NITR: 1 signer, 7 letters, 90% of frames are "C") |
| ISL letters (logistic regression, 152 features) | 97.2% ± 1.8 in 5-fold CV (same 4 signers in every fold: optimistic) | **Not measured**: no independent ISL data yet |
| ASL + personal calibration (3 frames per letter) | — | On NITR, macro recall over the 7 letters 0.28 → 0.54 (accuracy 35% → 98%, dominated by "C"). Optimistic: same session, parameters picked on this data |

**Real-world accuracy on new signers has not been measured.** That needs recordings from several
people, which the recording mode exists to collect.

## How it works

```
camera ─> MediaPipe (browser) ─> 21 points per hand ─> features.ts ─> classifier.ts ─┬─> smoothing ─> text
                                                                    personal calibration ┘   (≥ 80% for 0.8 s)
```

1. MediaPipe Hand Landmarker (GPU when available) finds 21 points per hand; ASL tracks 1 hand, ISL 2.
2. Points become wrist-relative, palm-scaled features (`frontend/src/lib/features.ts`, a tested port of `ml/features.py`).
3. The trained model, exported to JSON, gives class probabilities in the browser (`classifier.ts`).
4. Optional personal calibration blends in the user's own samples (`personalize.ts`).
5. Smoothing adds a letter only after it stays ≥ 80% confident for 0.8 s; repeating it needs a relaxed hand.

Full architecture, data flow and module map: [docs/07-architecture.md](docs/07-architecture.md).

**Tech stack:** React 19, TypeScript, Vite, MediaPipe Tasks Vision · Python 3.11, FastAPI, scikit-learn,
NumPy · pytest, `node --test` · Docker, GitHub Actions.

## Run it locally

Requires Python 3.11 and Node.js 22.18 or newer.

```bash
# one-time setup
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt      # Windows (use .venv/bin/pip elsewhere)
cd frontend && npm install && npm run build && cd ..

# start (serves the app and the API on one port)
.venv\Scripts\python -m uvicorn backend.app:app --port 8000
```

Open http://127.0.0.1:8000, choose **Start translating** and allow the camera.

Without Python: `cd frontend && npm install && npm run dev` gives the translator, calibration and
Learning mode; recording mode then says that it needs the server.

Development with hot reload: run the backend with `--reload` in one terminal and `cd frontend && npm run dev`
in another (http://127.0.0.1:5180; `/api` is proxied to port 8000).

## Tests

```bash
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest tests -q        # API, features, parity, calibration, sequences, trajectories
cd frontend && npm test                         # smoothing, features, classifier parity, camera lifecycle, hosting rules
cd frontend && npm run build                    # type check + production build
```

GitHub Actions (`.github/workflows/ci.yml`) runs the backend tests, the frontend tests and build, and
builds the Docker image and smoke-tests it (`scripts/docker_smoke_test.sh`), on pushes to `main` and on pull requests.

## Deploy

- **Static site** (translator, calibration, Learning mode): `cd frontend && npm run build` → `frontend/dist`.
  Rewrite rules for Vercel (`frontend/vercel.json`) and Netlify (`frontend/public/_redirects`) are included.
  They have been unit-tested, but not yet tried on a real host.
- **Docker** (everything, recording mode off by default): `docker build -t signa . && docker run -p 8000:8000 signa`.
  Listens on `$PORT`, runs as a non-root user.

Hosts, environment variables and how to collect recordings safely: [docs/08-deployment.md](docs/08-deployment.md).

## Privacy

Video is processed in the browser and never uploaded. Calibration samples, history and Learning progress
stay in the browser's local storage. Hand-point coordinates reach the server only in recording mode, after
explicit consent, under a signer code rather than a name. Details: [docs/09-security-and-privacy.md](docs/09-security-and-privacy.md).

## Retrain the models

```bash
python scripts/download_asl_now.py                      # ASL-NOW (MIT)
python -m ml.train_asl                                  # -> models/asl_letters, reports/asl_letters
python -m ml.train_isl                                  # -> models/isl_letters, reports/isl_letters
python scripts/export_browser_models.py                 # required after retraining (a test fails until you do)
```

ISL source images must be downloaded manually first; see [docs/02-datasets.md](docs/02-datasets.md) and
[data/ATTRIBUTION.md](data/ATTRIBUTION.md). Evaluate on recordings with `python scripts/evaluate_recordings.py`
and, for J/Z, `python scripts/evaluate_motion_baseline.py`.

## Limitations

- Accuracy on people outside the training data is low (ASL 35% on the one test available) and unmeasured for ISL.
  Personal calibration helps but has only been tested on a small, optimistic proxy.
- J and Z are movement letters, but the models read them from a single frame.
- Model confidence is overconfident on an unseen signer (ECE 0.26 on NITR).
- Learning mode's demonstration poses have not been checked by fluent ASL or ISL signers ([checklist](docs/06-lesson-pose-review.md)).
- Fingerspelling only: no word-level signs or continuous signing.
- Developed in Chrome and Edge; other browsers are unverified. Voice replies need Chrome or Edge.

## Roadmap

Deploy the static site and verify it → collect recordings from several signers → measure new-signer
accuracy → confidence calibration and J/Z movement recognition, adopted only if they help held-out
signers → fluent-signer review of Learning mode. The full plan, with status:
[docs/04-upgrade-audit.md](docs/04-upgrade-audit.md).

## Documentation

| Doc | Contents |
|---|---|
| [01-audit](docs/01-audit.md) | First audit of the original scripts (historical) |
| [02-datasets](docs/02-datasets.md) | Datasets used, licences, research notes |
| [03-model-training](docs/03-model-training.md) | Training, evaluation, experiments, every reported number |
| [04-upgrade-audit](docs/04-upgrade-audit.md) | Upgrade audit, status table, roadmap |
| [05-temporal-recordings](docs/05-temporal-recordings.md) | Movement recording format, validation, J/Z evaluation plan |
| [06-lesson-pose-review](docs/06-lesson-pose-review.md) | Learning-mode poses for a fluent signer to review |
| [07-architecture](docs/07-architecture.md) | Architecture, data flow, module map, parity tests |
| [08-deployment](docs/08-deployment.md) | Static hosting, Docker, environment variables, compatibility |
| [09-security-and-privacy](docs/09-security-and-privacy.md) | What data goes where, recording-mode safety, hardening |

## Project layout

```
backend/         FastAPI app (prediction fallback, recordings API, serves the built frontend)
frontend/        React + Vite + TypeScript web app; static-host configs
ml/              Features, training, personal and confidence calibration, sequences, trajectories, experiments/
models/          Trained classifiers + MediaPipe hand_landmarker.task
data/            Processed landmarks, attribution; external/ and recordings/ are git-ignored
reports/         Training logs, metrics, confusion matrices, experiment results
scripts/         Dataset download, exports, evaluation, Docker smoke test
docs/            Documentation (see above) and screenshots
legacy/          Original desktop scripts (archived)
tests/           Backend and ML tests, parity fixtures for the browser code
```

Datasets: ASL-NOW (MIT), VIIT multimodal ISL (CC BY 4.0), NIT Rourkela images (CC BY 4.0, ASL test only),
MediaPipe Hand Landmarker (Apache 2.0); see [data/ATTRIBUTION.md](data/ATTRIBUTION.md). No licence has been
chosen for the project's own code yet.

## Author

**Mohammed Shamsul Qhadri Shareef**
GitHub: [@MohammedShareef3527](https://github.com/MohammedShareef3527)
