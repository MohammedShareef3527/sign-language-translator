# Phase 4 — Dataset research and licensing (2026-11-14)

Licenses below were read on the dataset's own page unless marked otherwise.

## What the shipped project uses (current)

| Dataset | Licence | Used for |
|---|---|---|
| ASL-NOW fingerspelling | MIT | Training and in-dataset test of `models/asl_letters`; Learning mode's ASL poses |
| VIIT multimodal ISL (English A–Z) | CC BY 4.0 | Training and cross-validation of `models/isl_letters`; Learning mode's ISL poses |
| NIT Rourkela "ISL Hand Gesture" | CC BY 4.0 | **ASL** cross-dataset test only (the images show ASL handshapes, checked by inspection); never trained on |
| MediaPipe Hand Landmarker | Apache 2.0 | Hand tracking (browser) and landmark extraction (training) |

Exact sources, revisions and attribution: `data/ATTRIBUTION.md`. Raw downloads stay in `data/external/`
(git-ignored); only derived landmark files (`data/processed/`) and trained models are committed.
Consented recordings made with the app stay in `data/recordings/` (git-ignored) and are personal data.

The rest of this page is the original research (2026-11-14), kept for the record.

## Fingerspelling (static letters) — proposed first target

| Dataset | Lang | License (verified) | Content | Signers | Size | Notes |
|---|---|---|---|---|---|---|
| [ASL-NOW fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) | ASL | MIT | MediaPipe hand landmarks (x,y,z), JSON per sample, A–Z incl. J/Z | "multiple", count not stated | 3.3 MB, ~44.6k rows | Same landmark model we use → direct fit. Signer IDs unknown — must check files. |
| [ISL Hand Gesture Dataset](https://data.mendeley.com/datasets/n34wm8sb3x/1) (NIT Rourkela) | ISL | CC BY 4.0 | RGB images, 26 signs × 550 | not stated | not shown | Page does not say the 26 signs are letters — must verify by inspection. Landmarks to be extracted by us. |
| [ISL English+Marathi static signs](https://data.mendeley.com/datasets/2tj6c7pzfk/1) | ISL | CC BY 4.0 | RGB + rendered keypoints + masks; A–Z, 43 Marathi, 0–9; 20 imgs/class | 4 | not shown | Small but multi-signer and two-hand aware; useful as a second ISL source / cross-dataset test. Some entries padded by duplication — must dedupe. |

## Word-level (isolated signs) — later phase

| Dataset | Lang | License | Content | Size | Access |
|---|---|---|---|---|---|
| [Google ISLR / PopSign ASL v1.0](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/) (Kaggle `asl-signs`) | ASL | CC BY 4.0 (PopSign data card / NeurIPS supplement; Kaggle page not readable — confirm on Kaggle) | MediaPipe Holistic landmark sequences, 250 words | ~40 GB archive | Kaggle account + accept competition rules |
| [INCLUDE](https://zenodo.org/records/4010759) | ISL | CC BY 4.0 | Videos, 263 words, deaf students (St. Louis School for the Deaf, Chennai) | 56.8 GB | Direct download |

## Rejected / not used

- **ASL Citizen** (Microsoft): custom research-only license, no redistribution — incompatible with an app we may publish.
- **Kaggle "ASL Alphabet" / Sign Language MNIST**: effectively single-signer or 28×28 images — poor real-world generalization.
- Indonesian (BISINDO/SIBI) datasets surfaced in searches — different sign language, excluded.

## Attribution obligations

CC BY 4.0 and MIT both require attribution/notice. A `data/ATTRIBUTION.md` will list each dataset used.
