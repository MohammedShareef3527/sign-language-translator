# Upgrade audit and plan (2026-12-24, status updated 2026-12-26)

Sections 1–3 are the audit as of 2026-12-24, with items marked where they have since been fixed.
Section 4 is the living status table; section 5 the roadmap for what remains.

Scope: every source file in `backend/`, `ml/`, `frontend/src/`, `scripts/`, `tests/`, the Docker and CI
configuration, model metadata, dataset licences and git state on branch `consolidation`.
Numbers come from runs made for this audit (`reports/experiments/`) or from existing reports.

## 1. What exists and works

| Area | State |
|---|---|
| ASL letters | MLP on 73 landmark features, trained on ASL-NOW (MIT, 2,122 single frames, no signer IDs). |
| ISL letters | Logistic regression on 152 one/two-hand features, VIIT dataset (CC BY 4.0, ~18 photos per letter, 4 signers, no IDs). |
| Translator | Browser MediaPipe → classifier (at the time: `POST /api/predict`; since 2026-12-25 in the browser, server as fallback) → smoothing (`recognizer.ts`: EMA, ≥ 0.8 for 0.8 s, release-to-repeat). Shows the top guess plus 2 alternatives, speech output, voice reply, history, keyboard shortcuts, accessible live regions. |
| Recording mode | `/record`: consented, coded-signer landmark capture to `data/recordings/` + `scripts/evaluate_recordings.py`. **No recordings exist yet.** |
| Landing | Paper Sky WebGL scene, lazy-loaded, reduced-motion aware. |
| Engineering | Versioned feature registry, backend + frontend tests, Dockerfile, GitHub Actions workflow, attribution file. |

Worth preserving: the privacy model (only landmarks leave the camera, and only to our own server), the
honest reporting habit, the shared feature code between training and serving, the confidence gate and
release-to-repeat logic, and route-level code splitting.

## 2. Problems found

### Machine learning (most important)
1. **New-signer accuracy is the real problem.** ASL is 0.35 on NITR. With confidence ≥ 0.8 it keeps 17% of
   frames, and 28% of those are wrong. On a new person the translator mostly says "Unsure" or adds wrong letters.
2. **The in-dataset ASL figure is somewhat optimistic.** Frames come in near-duplicate bursts and the split is
   random. Holding out clusters of similar frames gives 0.87–0.97 instead of 0.978 (see
   `docs/03-model-training.md`). Smaller than problem 1, but the 97.8% should not be quoted alone.
3. **The cross-dataset test is a one-letter test.** 438 of NITR's 485 usable frames are C. Only 7 letters are present.
4. **ISL has no independent test at all.** CV folds share the 4 signers; there is no second ISL source.
5. **No temporal data exists anywhere.** ASL-NOW stores J and Z as single frames. Recording mode saves frames
   150 ms apart while the user holds still. So no LSTM/GRU/trajectory model can be trained or evaluated
   for J/Z until motion sequences are recorded. Building one now would be untestable.
6. Class imbalance is mild (53–155 frames per letter; Z and J have the most). Selection already uses macro-F1.
   Not a priority.
7. Model probabilities are uncalibrated. The MLP is overconfident on new signers (problem 1), which defeats
   the confidence gate.

### Backend and security
- *(Fixed 2026-12-25: upload size and disk caps added.)* With recordings enabled, `POST /api/recordings` is unauthenticated with no per-signer cap: anyone who can reach
  the server can fill its disk. Acceptable on `127.0.0.1`; the Docker image turns it off. Add a cap
  before any shared deployment.
- *(Fixed 2026-12-26: 32 KB limit before parsing.)* No request-size limit or rate limit on `/api/predict`
  (it validates after parsing). Rate limiting is still left to the host or a proxy.
- The Dockerfile passes `--forwarded-allow-ips='*'`. That is safe only behind a proxy; the app does not use client IPs, so the impact is low.

### Frontend
- *(Fixed 2026-12-25: classification runs in the browser.)* Every frame cost an HTTP round trip to the backend.
- Build warning: a chunk over 500 kB (the MediaPipe vision bundle, already only loaded by the camera pages).
- *(Fixed 2026-12-26.)* Minor: `Translate.tsx` flash timeout is not cleared on unmount.

### Engineering
- *(Fixed: the branch was pushed and PR #1 opened; CI passed on 2026-12-26.)* **CI has never run.**
- *(Addressed 2026-12-26: CI builds and smoke-tests the image; see section 4.)* **Docker is unverified:** Docker is not installed on this machine.
- *(Fixed 2026-12-26.)* No `.gitattributes`: git warns about LF/CRLF on every commit.
- The Starlette `TestClient` deprecation warning (it currently runs on `httpx`).

## 3. Recommended architecture

Keep the current split, but move per-user intelligence into the browser:

```
camera → MediaPipe (browser) → features.ts ─┬─> /api/predict (shared model) ─┐
                                            └─> personal calibration (local) ┴─> fusion → smoothing → text
                                     later: motion module (J/Z) on a short landmark buffer
```

- **Personal calibration runs client-side** (done). Samples never leave the device.
- **Next step for deployment:** export the MLP/logistic-regression weights to JSON and run inference in TypeScript.
  The backend then becomes optional (recordings only), and the app can be a static site that works offline.
  `features.ts` and its parity tests, written for calibration, are the prerequisite and now exist.
- **Evaluation:** every number that claims "new users" must come from signers never seen in training
  or calibration selection. Recordings carry signer codes, which makes this possible.

## 4. Plan and status

| # | Item | Status |
|---|---|---|
| 0 | Commit pending work as a baseline; this audit | **Done** (`5e09318`) |
| 1 | Personal calibration (ASL + ISL): guided capture, quality rating, per-letter redo/remove, before/after, local storage, translator toggle | **Done.** NITR proxy: 0.35 → 0.98 accuracy, macro recall 0.28 → 0.54. See `03-model-training.md`. |
| 2 | Split-leakage check | **Done.** Modest effect, documented; no model change. |
| 3 | Learning mode: lessons using real landmark poses, randomised quiz, webcam practice with instant feedback, score tracking | **Done.** `/learn`. Poses: medoid frame per letter (`scripts/export_lesson_poses.py`), not mirrored; left-handed toggle. Quiz is 20 s per letter, with hints and an optional bias towards weak letters. Calibration is deliberately off here, so it can't learn to accept a wrong shape. Still needs: signer review of the poses (fist letters such as A read poorly as a 2D skeleton), and motion demos for J/Z. |
| 4 | Recording mode v2: capture motion sequences (for J/Z); upload and disk caps | **Done.** `/record/sequences`, format `signa.sequence/1`, server validation, 1 MB upload limit, disk caps also on v1 recordings. See `05-temporal-recordings.md`. No data recorded yet. |
| 5 | J/Z motion recognition: trajectory baseline first; a GRU only if it beats the baseline on held-out signers | Blocked on data from 4 |
| 6 | Confidence calibration (temperature scaling), evaluated on recordings | After recordings exist |
| 7 | Word-level correction using the full probability vector (M/N/S/T, C/O confusions) | **Done** (2026-12-25) as suggestions only: each accepted letter keeps its smoothed probabilities, and up to 3 same-length dictionary words (547 common words) whose every letter the model found plausible are offered under "Did you mean". The text never changes by itself. **Benefit not measured**: there is no word-level test data; the recordings would be the place to measure it. |
| 8 | In-browser inference + static deployment | **Done** (2026-12-25). Exported JSON models, TypeScript forward pass with parity tests, server fallback, `npm run build` gives a static site. The backend is now needed only for recordings. Not yet tried on a real static host. |
| 9 | Push branch, open PR, see CI run; verify the Docker build | **Done** for CI: PR #1, CI green on 2026-12-26. Docker: a CI job builds the image and runs `scripts/docker_smoke_test.sh`; it passed on 4bed38e (run 52053757682, 2026-12-27), with backend and frontend green too. Not built on this machine (no Docker). |
| 10 | Bug fixes found in the 2026-12-26 audit | **Done**, each with a regression test: camera left on after leaving a page during model loading or after a failed model load (`cameraSession.ts`); backend 404 handling (API error details lost, missing assets answered with `index.html` + 200, broken SPA routing once a `404.html` exists); recording pages on a static host; translator timers; History drawer focus. |
| 11 | Static-host configuration | **Done** (`frontend/vercel.json`, `frontend/public/_redirects`, `404.html`), unit-tested. **Not yet deployed to a real host.** |
| 12 | Confidence-calibration tooling | **Done** (`ml/calibration.py`, leave-one-signer-out in `evaluate_recordings.py`). Measured on NITR: ECE 0.264 (overconfident). No temperature applied; needs recordings. |
| 13 | J/Z trajectory baseline and evaluation | **Tooling done** (`ml/trajectory.py`, `scripts/evaluate_motion_baseline.py`), tested on synthetic sequences only. **No J/Z recognition** until real recordings show it beats the static baseline. |
| 14 | Learning-mode pose review checklist | **Done** (`docs/06-lesson-pose-review.md`); the review itself needs fluent ASL and ISL signers. |
| 15 | Docs: architecture, deployment, security and privacy | **Done** (`07`, `08`, `09`). |

### What needs people, not code
- **Recordings from at least 3 signers per language** (26 letters × ~20 frames). Every signer-independent number,
  the confidence-calibration work and J/Z depend on this. An ISL signer should also confirm which
  ISL letters involve motion; the current models treat all ISL letters as static.
- Lesson content for Learning mode should be reviewed by a fluent signer before it is presented as teaching material.

## 5. Roadmap (2026-12-26)

In priority order. "Human" marks steps that need people or decisions, not code.

### 5.1 Deploy and verify (next)
- **Objective:** a public HTTPS demo of the static site, and the Docker image confirmed by CI.
- **Files:** none expected; `frontend/vercel.json` or `frontend/public/_redirects` if a host needs changes.
- **Approach:** *Human:* pick a host and connect the repository (Vercel or Netlify free tier; root `frontend`).
  Then run the manual checks in `08-deployment.md`.
- **Risks:** host-specific rewrite syntax; about 17 MB to download (hand model + one WASM build) before the camera starts, slow on mobile data.
- **Testing:** direct loads of every route, `/api/health` and a missing asset return 404, camera works over HTTPS,
  translator on a real phone.

### 5.2 Signer data collection (blocks 5.3–5.5)
- **Objective:** signer-independent test data: ≥ 3 signers per language for still frames; ≥ 5 signers with
  5+ takes of J and Z for movement.
- **Files:** none (`/record`, `/record/sequences` exist); recordings stay in git-ignored `data/recordings/`.
- **Approach:** *Human:* recruit consenting signers, run supervised sessions locally (`SIGNA_RECORDINGS=on`),
  two lighting settings each; `scripts/summarize_sequences.py` tracks progress.
- **Risks:** consent and data protection (codes, not names; local storage); signing quality without expert review.
- **Testing:** `scripts/evaluate_recordings.py` and `scripts/summarize_sequences.py` run cleanly on the data.

### 5.3 Honest new-signer numbers and generalisation
- **Objective:** replace the NITR proxy with real per-signer accuracy, macro F1 and confusions; then try
  improvements (training on recordings with signer-grouped splits, re-testing `single_hand_v2`).
- **Files:** `ml/train_asl.py`, `ml/train_isl.py`, `docs/03-model-training.md`; models only if they win.
- **Approach:** evaluate the shipped models first; any new model must beat them on held-out signers, never on
  training accuracy.
- **Risks:** few signers → noisy estimates; overfitting to the recorded signers.
- **Testing:** leave-one-signer-out reports; browser parity tests after any re-export.

### 5.4 Confidence calibration
- **Objective:** a temperature (and re-tuned gate) that helps held-out signers, or evidence that it doesn't.
- **Files:** `ml/calibration.py` (done), then `scripts/export_browser_models.py`, `frontend/src/lib/classifier.ts`,
  `recognizer.ts` if adopted.
- **Approach:** leave-one-signer-out results from `evaluate_recordings.py`; adopt only if accepted-wrong drops
  without making acceptance rare (NITR shows that risk).
- **Risks:** a T fitted on few signers; the gate and the 0.8 s hold interact.
- **Testing:** pooled and per-signer ECE and gate outcomes before/after; parity tests for the browser change.

### 5.5 J/Z movement recognition
- **Objective:** recognise J and Z from movement if, and only if, it beats the static model on held-out signers.
- **Files:** `ml/trajectory.py`, `scripts/evaluate_motion_baseline.py` (done); later a browser port and a
  short landmark buffer in `useSignRecognition.ts`.
- **Approach:** run the baseline on real data; try DTW templates next; a GRU only with enough data and a win.
- **Risks:** left-handed signers (mirrored paths); frame rate on slow devices; confusing J with I.
- **Testing:** per-letter precision/recall on held-out signers; parity tests for any browser port.

### 5.6 Learning mode
- **Objective:** demonstrations a fluent signer has approved, and motion demos for J/Z.
- **Files:** `docs/06-lesson-pose-review.md`, `scripts/export_lesson_poses.py`, `frontend/src/pages/learn/`.
- **Approach:** *Human:* ASL and ISL signers fill in the review table; replace rejected frames; record
  motion demos with `/record/sequences` and replay them with the existing `SequenceReplay` component.
- **Risks:** presenting unreviewed material as teaching (the page now says it is unreviewed).
- **Testing:** reviewer sign-off per letter; `npm test`.

### 5.7 Accessibility and responsive design
- **Objective:** confirm usability on real devices and with assistive technology.
- **Files:** `frontend/src/styles.css`, page components as findings require.
- **Approach:** checked so far: no horizontal overflow at 320, 390 and 1280 px; focus outline; labelled
  controls; live regions; History drawer focus trap. *Human:* screen-reader pass (NVDA, VoiceOver) and real phones.
- **Risks:** camera permission flows differ on iOS Safari.
- **Testing:** manual checklist; repeat the 320/390/1280 px overflow check after layout changes.

### 5.8 Documentation and portfolio
- **Objective:** keep README and docs matching the code; add a live-recognition screenshot or short clip.
- **Approach:** *Human:* a real camera session (the current screenshots show the pages before camera access).
