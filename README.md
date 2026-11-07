<div align="center">

# Sign Language Translator

**Real-time hand-sign recognition from a webcam, turned into text and speech.**

![Python](https://img.shields.io/badge/Python-0d1117?style=flat-square&logo=python&logoColor=3776AB)
![OpenCV](https://img.shields.io/badge/OpenCV-0d1117?style=flat-square&logo=opencv&logoColor=5C3EE8)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0d1117?style=flat-square&logo=mediapipe&logoColor=0097A7)
![scikit-learn](https://img.shields.io/badge/scikit--learn-0d1117?style=flat-square&logo=scikitlearn&logoColor=F7931E)
![Status](https://img.shields.io/badge/status-in%20development-d29922?style=flat-square&labelColor=0d1117)

</div>

---

## Overview

This project reads hand signs from a webcam and converts them into letters, builds words from those letters, and speaks them aloud. It uses **MediaPipe** to find 21 landmarks on the hand, a **Random Forest** classifier to recognise which letter the hand shape represents, and **pyttsx3** for offline text-to-speech.

The repository contains the complete machine-learning pipeline: collect your own training data, train a model, and run the translator live. It also keeps the first rule-based prototype that came before the ML version.

> **Project status: in development.** The included `model.pkl` was trained on a single letter (**A**), so it will predict "A" for every hand until you collect data for more letters and retrain (see [Installation and Setup](#installation-and-setup)).

## Problem Statement

Most people don't know sign language, which creates a communication gap for Deaf and hard-of-hearing people in everyday situations. A tool that recognises signs with an ordinary webcam and turns them into readable text and speech can help bridge that gap without special hardware.

## Features

- **Live hand tracking** from a webcam with MediaPipe Hands, with the hand skeleton drawn on the video
- **Custom data collection**: record landmark samples for any letter with one key press
- **Model training**: Random Forest classifier (200 trees) with an 80/20 train/test split and accuracy report
- **Real-time prediction** of the current letter, shown on screen
- **Stable input**: a letter is only added to the word after the same prediction holds for more than 15 consecutive frames, which filters out flicker
- **Word building and speech**: each accepted letter is spoken; press **S** to speak the whole word and **C** to clear it
- **Rule-based prototype** (`SignLanguageTranslator.py`): recognises A, B and C from which fingers are raised, without any model
- **Camera test script** to check the webcam before running anything else

## Tech Stack

| Purpose | Library |
|---|---|
| Language | Python 3 |
| Video capture and drawing | OpenCV (`opencv-python`) |
| Hand landmark detection | MediaPipe Hands (`mp.solutions.hands`) |
| Classification | scikit-learn `RandomForestClassifier` |
| Data handling | pandas, csv |
| Model saving and loading | joblib |
| Text-to-speech | pyttsx3 |

## Project Structure

```text
sign-language-translator/
├── camera_test.py              # opens the webcam to check it works (ESC to exit)
├── collect_data.py             # records landmark samples for one letter into dataset/<LETTER>.csv
├── train_model.py              # trains the Random Forest on dataset/*.csv and saves model.pkl
├── realtime_translator.py      # live ML translator: letter → word → speech
├── SignLanguageTranslator.py   # earlier rule-based prototype (A, B, C)
├── model.pkl                   # trained model (currently one class: "A")
├── test_voice.py               # empty placeholder
└── requirements.txt
```

`dataset/` is created automatically by `collect_data.py` and is not part of the repository.

## Installation and Setup

1. **Clone the repository and install dependencies**
   ```bash
   git clone https://github.com/MohammedShareef3527/sign-language-translator.git
   cd sign-language-translator
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. **Check the camera**
   ```bash
   python camera_test.py
   ```
3. **Collect data for each letter.** Open `collect_data.py`, set `LETTER = "A"` (then `"B"`, `"C"` and so on), and run it. Hold the sign in front of the camera and press **S** repeatedly to save samples. Press **ESC** when you have enough. Aim for at least 100 samples per letter, with small changes in angle and distance.
   ```bash
   python collect_data.py
   ```
4. **Train the model.** This reads every CSV in `dataset/`, uses the file name as the label, prints the test accuracy and overwrites `model.pkl`.
   ```bash
   python train_model.py
   ```
5. **Run the translator**
   ```bash
   python realtime_translator.py
   ```

To try the rule-based prototype instead, run `python SignLanguageTranslator.py`.

### Controls

| Key | Action |
|---|---|
| `S` | Speak the current word |
| `C` | Clear the current word |
| `ESC` | Exit |

## Configuration

- **Letter to record:** the `LETTER` constant at the top of `collect_data.py`.
- **Camera backend:** `camera_test.py`, `realtime_translator.py` and `SignLanguageTranslator.py` open the camera with `cv2.VideoCapture(0, cv2.CAP_DSHOW)`. `CAP_DSHOW` is a Windows (DirectShow) setting. On macOS or Linux, change it to `cv2.VideoCapture(0)`. If you have more than one camera, change `0` to the camera's index.
- **Detection confidence:** `min_detection_confidence` and `min_tracking_confidence` are set to `0.7` in each script.
- **Stability threshold:** in `realtime_translator.py`, a letter is accepted after more than 15 matching frames (`prediction_count > 15`).
- **scikit-learn version:** `model.pkl` was saved with scikit-learn 1.9.0. Loading it with a very different version can show warnings or fail; retraining with `train_model.py` fixes that.
- **MediaPipe version:** the code uses MediaPipe's `mp.solutions.hands` API. If your installed MediaPipe release doesn't provide `mp.solutions`, install an earlier release that does.
- **Text-to-speech on Linux:** pyttsx3 needs `espeak` (`sudo apt install espeak`).

No API keys or online services are needed. Everything runs locally.

## How It Works

```text
Webcam frame ─► flip + convert to RGB ─► MediaPipe Hands ─► 21 landmarks (x, y)
                                                               │
                                                     42 numbers per frame
                                                               │
                                        Random Forest (model.pkl) ─► predicted letter
                                                               │
                                    same letter for >15 frames? ─► add to word + speak it
```

1. **Landmark extraction.** For each frame, MediaPipe returns 21 points on the hand (wrist, knuckles, finger joints and tips). The x and y coordinates of all 21 points form a 42-value feature vector.
2. **Data collection.** `collect_data.py` appends one feature vector per **S** key press to `dataset/<LETTER>.csv`.
3. **Training.** `train_model.py` loads every CSV, labels each row with its file name, splits the data 80/20, trains a 200-tree Random Forest, prints the accuracy on the test set and saves the model with joblib.
4. **Real-time inference.** `realtime_translator.py` builds the same 42-value vector for each live frame and calls `model.predict()`. A counter tracks how long the same prediction has lasted; once it passes the threshold, the letter is added to the word and spoken.
5. **Rule-based prototype.** `SignLanguageTranslator.py` compares fingertip positions with lower joints to decide which fingers are raised, then maps the pattern to A (closed fist), B (four or more fingers up) or C (thumb and index only).

## Future Improvements

These are planned ideas, not current features:

- Collect data for the full alphabet and publish the training dataset
- Normalise landmarks relative to the wrist and hand size so predictions don't depend on where the hand is in the frame
- Use the z (depth) coordinate and add two-hand support
- Recognise moving signs such as J and Z with a sequence model
- A simple GUI showing the word, a confidence score and a delete-last-letter button
- Automatic camera selection that works on Windows, macOS and Linux

## Learning Outcomes

- Building a real-time computer-vision loop with OpenCV
- Using MediaPipe hand landmarks as features instead of raw pixels
- Designing a full ML workflow: data collection, labelling, training, evaluation and model persistence
- Training and evaluating a Random Forest classifier with scikit-learn
- Smoothing noisy per-frame predictions with a stability counter
- Adding offline text-to-speech with pyttsx3
- Comparing a hand-written rule-based approach with a learned model

## Author

**Mohammed Shamsul Qhadri Shareef**
GitHub: [@MohammedShareef3527](https://github.com/MohammedShareef3527)
