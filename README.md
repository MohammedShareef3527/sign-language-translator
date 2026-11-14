# Sign Language Translator

Real-time sign language recognition from a webcam, targeting **ASL** (American Sign Language)
and **ISL** (Indian Sign Language) fingerspelling, delivered as a web app.

## Current status (honest)

| Area | Status |
|---|---|
| Trained recognition model | **None yet.** `legacy/model.pkl` was trained on a single class ("A") and predicts "A" for any input — it is kept for the record only. |
| Dataset | 1,041 frames of one letter ("A", one signer, one session) in `data/legacy/`. Not enough to train a real model. |
| Web app | Not built yet (planned). |
| Original desktop scripts | Archived in `legacy/` (OpenCV windows, rule-based A/B/C demo, pyttsx3 speech). |

See `docs/` (added as phases complete) for the audit and training reports.

## Project layout

```
legacy/          Original desktop scripts + the 1-class model.pkl (archived, unchanged)
data/legacy/     The only existing recordings (A.csv) — see data/legacy/README.md
data/external/   Downloaded third-party datasets (git-ignored; see licensing notes)
requirements.txt Core ML/data dependencies
```

## Setup

Requires Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

To run the original desktop demos: `pip install -r legacy/requirements.txt`, then from
inside `legacy/`, e.g. `python rule_based_translator.py`.
Note: `legacy/realtime_translator.py` runs but its model always outputs "A".
