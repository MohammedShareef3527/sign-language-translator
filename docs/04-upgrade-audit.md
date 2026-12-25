# Upgrade audit and plan (2026-12-24)

Scope: every source file in `backend/`, `ml/`, `frontend/src/`, `scripts/`, `tests/`, the Docker and CI
configuration, model metadata, dataset licences and git state on branch `consolidation`.
Numbers come from runs made for this audit (`reports/experiments/`) or from existing reports.

## 1. What exists and works

| Area | State |
|---|---|
| ASL letters | MLP on 73 landmark features, trained on ASL-NOW (MIT, 2,122 single frames, no signer IDs). |
| ISL letters | Logistic regression on 152 one/two-hand features, VIIT dataset (CC BY 4.0, ~18 photos per letter, 4 signers, no IDs). |
| Translator | Browser MediaPipe → `POST /api/predict` → smoothing (`recognizer.ts`: EMA, ≥ 0.8 for 0.8 s, release-to-repeat). Shows the top guess plus 2 alternatives, speech output, voice reply, history, keyboard shortcuts, accessible live regions. |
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
- No request-size limit or rate limit on `/api/predict` (it validates after parsing). Rely on the host or a
  proxy for public deployments.
- The Dockerfile passes `--forwarded-allow-ips='*'`. That is safe only behind a proxy; the app does not use client IPs, so the impact is low.

### Frontend
- *(Fixed 2026-12-25: classification runs in the browser.)* Every frame cost an HTTP round trip to the backend.
- Build warning: a chunk over 500 kB (the MediaPipe vision bundle, already only loaded by the camera pages).
- Minor: `Translate.tsx` flash timeout is not cleared on unmount.

### Engineering
- **CI has never run:** `consolidation` (now 7 commits ahead) has never been pushed, and `origin/main` is the initial commit.
- **Docker is unverified:** Docker is not installed on this machine.
- No `.gitattributes`: git warns about LF/CRLF on every commit.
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
| 9 | Push branch, open PR, see CI run; verify the Docker build on a machine with Docker | Needs the owner's go-ahead (push) and Docker |

### What needs people, not code
- **Recordings from at least 3 signers per language** (26 letters × ~20 frames). Every signer-independent number,
  the confidence-calibration work and J/Z depend on this. An ISL signer should also confirm which
  ISL letters involve motion; the current models treat all ISL letters as static.
- Lesson content for Learning mode should be reviewed by a fluent signer before it is presented as teaching material.
