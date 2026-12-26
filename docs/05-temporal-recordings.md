# Recording mode v2: temporal recordings (2026-12-25)

**Status:** data collection only. No temporal model exists, and J/Z recognition is **not** supported
yet. The shipped ASL and ISL classifiers are unchanged and still read J and Z from a single frame.
`python scripts/summarize_sequences.py` shows how much data has been recorded.

## Why

Every dataset in this project stores single frames. J and Z are drawn in the air, so a single frame
can't tell them apart reliably from I and from a pointing hand. Training or even honestly evaluating
a motion recognizer needs **sequences**: consecutive landmark frames with timestamps, from many people.
Recording mode v1 (`/record`) captures still frames and stays as it is; v2 (`/record/sequences`) captures movements.

## What is recorded

For each take: the 21 MediaPipe hand landmarks per tracked hand for every processed camera frame, the
frame's time, and MediaPipe's left/right label per hand. Frames with no hand are kept, as an empty list,
so tracking gaps stay visible. **No video, images or audio** are stored or sent. Takes are recorded for
all 26 letters, not only J and Z, because a motion recognizer must also learn what "not J" looks like.

| Letter type | Window | Instruction shown |
|---|---|---|
| Held shape (24 ASL letters, all 26 ISL) | 2 s | Form the letter before the countdown ends and hold it steady |
| Movement (ASL J, Z) | 3 s | Start in the first position, trace the letter once, stop early if done |

ISL has no movement letters configured: which ISL letters involve motion has not been confirmed by an ISL
signer. Add them to `RULES["motion_letters"]["isl"]` once confirmed.

## Format `signa.sequence/1`

One JSON object per line in `data/recordings/sequences/<lang>/<signer>.jsonl` (git-ignored).

| Field | Set by | Meaning |
|---|---|---|
| `schema` | client, checked | Always `"signa.sequence/1"`. A change of meaning needs a new version. |
| `id` | server | 32 hex characters; used for deletion |
| `created` | server | UTC ISO-8601 time of saving |
| `lang` | client | `"asl"` or `"isl"` |
| `label` | client, checked | A letter the served model for `lang` knows |
| `kind` | server | `"motion"` or `"static"`, from `RULES["motion_letters"]` |
| `signer` | client, checked | Signer code, 1–24 of `A–Z a–z 0–9 _ -`. Not a name. |
| `setting` | client | Free text up to 60 characters (e.g. "Dim room") |
| `consent` | client, checked | Must be `true` |
| `tracked_hands` | client | 1 (ASL) or 2 (ISL): how many hands MediaPipe was asked to find |
| `frame_count`, `duration_ms`, `visible_frames` | server | Computed from `frames`, never taken from the client |
| `frames[]` | client | `{"t": ms since the first frame, "hands": [[[x, y, z] × 21], …], "handedness": ["Left" or "Right", …]}` |

Coordinates are MediaPipe's normalised image coordinates (x, y in 0–1 of the *unmirrored* camera image;
z relative depth), rounded to 5 decimals. `handedness` is MediaPipe's own label and has not been verified.

## Validation

The server (`backend/sequences.py`) refuses a take that breaks any rule. The browser runs identical checks
first (`frontend/src/lib/sequence.ts`), so the user is asked to redo it instead of uploading.
`frontend/src/lib/sequenceRules.json` must equal the server's `RULES`, which a test enforces.

| Rule | Value | Response |
|---|---|---|
| Schema, field types, signer pattern, setting length, 21 points × 3 finite numbers under 10 in magnitude, ≤ 2 hands per frame, ≤ 180 frames | — | 422 |
| Consent given | `true` | 400 |
| Letter known to the model | — | 400 |
| Frames | ≥ 8 | 400 |
| First timestamp | 0–250 ms | 400 |
| Timestamps strictly increasing | — | 400 |
| Duration (first to last frame) | 0.6–6 s | 400 |
| Frames with a hand | ≥ 60% | 400 |
| Longest gap between frames with a hand | ≤ 500 ms | 400 |
| Hands in a frame ≤ `tracked_hands`; one handedness label per hand | — | 400 |

Advisory warnings, shown in the browser only (the user may still save): a movement letter whose
fingertip moved less than one palm length; a held letter whose wrist moved more than four palm lengths; a
letter whose reference pose has two hands but where two were seen in under half the frames; under 8 fps.

## Limits and privacy

| Limit | Default | Setting |
|---|---|---|
| Request body for `/api/recordings` and `/api/sequences` | 1 MB (413) | `SIGNA_MAX_UPLOAD_BYTES` |
| Takes per signer per letter per language | 50 (507) | `RULES["max_takes_per_letter"]` |
| One signer's file | 25 MB (507) | `SIGNA_RECORDINGS_MAX_SIGNER_MB` |
| Whole `data/recordings/` folder (v1 + v2) | 1 GB (507) | `SIGNA_RECORDINGS_MAX_MB` |

Measured sizes: a 3 s one-hand take at 20–30 fps is about 36–54 KB, a 2 s two-hand ISL take at 10 fps about
23 KB, and the largest possible (6 s, 2 hands, 30 fps) about 210 KB, well under the upload limit. Recording is off when `SIGNA_RECORDINGS=off`, as in the Docker image.
There are no accounts: anyone who knows a signer code can see its counts and delete its takes. That is
intended for consented, supervised collection, not for a public server.

## API

| Method and path | Purpose |
|---|---|
| `GET /api/sequences/rules` | The validation rules |
| `POST /api/sequences` | Save one take; returns `id` and the server-computed stats |
| `GET /api/sequences/summary?lang=&signer=` | Takes per letter and the 5 most recent ids per letter |
| `DELETE /api/sequences/{id}?lang=&signer=` | Delete one take |

## Collection protocol (proposed)

- Per signer and language: 5 takes of every letter, in at least two settings (e.g. daylight and lamp).
- Before any J/Z model is trained: **at least 5 signers** with 5+ takes of J and Z each, so whole
  signers can be held out. For ISL, first confirm the movement letters with an ISL signer.
- The page's review step should be used: discard takes where the replay doesn't show the intended sign.

## How the recordings will be used

Status (2026-12-26): the evaluation tooling below exists and is tested on synthetic sequences; **no
real sequences have been recorded, so nothing has been evaluated** and J/Z recognition is not supported.
`python scripts/evaluate_motion_baseline.py` runs it once recordings exist (2+ signers; it warns
below the minimum in `ml/sequences.py`: 5 signers with 5+ takes of J and of Z).

What is implemented:
- `ml/trajectory.py`: per take, the largest hand per frame; wrist, index-tip and pinky-tip paths
  relative to the first frame's wrist, scaled by the median palm size, smoothed over 5 frames (landmark
  jitter otherwise reads as movement) and resampled to 16 time steps; plus path length, displacement,
  extent, turning, and the mean static handshape (181 features).
- `scripts/evaluate_motion_baseline.py`: leave-one-signer-out comparison of (a) the shipped frame model
  with its probabilities averaged over the take and (b) logistic regression on the trajectory features.
  Reports accuracy, macro F1, J and Z precision/recall/F1 and movement-detection rates, overall and per
  held-out signer. Saves no model.

Known gaps of the baseline: left-handed signers trace mirrored paths (no mirroring, because the handedness
label is unverified), and it only handles one hand (enough for ASL J/Z).

The plan this follows:

1. **Splits by signer.** Every take of a signer goes to the same side of a train/test split (grouped
   cross-validation by `signer`). Takes from one session are near-duplicates, as the ASL-NOW leakage
   check showed for frames. Calibration samples (browser-only) are never part of this data.
2. **Fixed time grid.** `ml.sequences.resample` puts each take on a fixed frame rate (30 fps by default)
   using the latest real frame at each step, with a mask for gaps, because frame rates differ by device
   and language (~20 fps for 1 hand, ~10 fps for 2 on the development laptop).
3. **Per-frame features.** The existing `ml.features` v1 features per frame, plus the path of the
   letter's tracing fingertip relative to the palm (pinky for J, index for Z).
4. **Baselines first, in order of complexity.** Each is kept only if it beats the previous one on held-out signers:
   1. the current static classifier (implemented as probabilities averaged over the take);
   2. a linear model on trajectory features (implemented, `ml/trajectory.py`);
   3. nearest-template matching of fingertip paths with dynamic time warping (not implemented);
   4. a small GRU, **only** if the data is large enough and it beats 1–3.
5. **Metrics.** Per-letter precision and recall, macro F1, and confusion matrices, reported separately for
   ASL and ISL, with the number of signers and takes behind each number. J/Z recognition is only described as
   working once it beats the static baseline on held-out signers.
6. **Static letters too.** Held-letter takes are new-signer test data for the existing classifiers
   (`scripts/evaluate_recordings.py` reads still-frame recordings; reading sequence takes is not implemented).

## Known limitations

- Hand tracking rate depends on the device. Below about 8 fps, fast movements are poorly sampled; the page warns.
- MediaPipe's left/right label is stored as reported and may be wrong.
- The recording window is fixed per letter type. A signer who is slower than 3 s for J can stop and redo, but can't extend the window.
- Recordings are only as correct as the signer's signing. There is no expert review step yet.
