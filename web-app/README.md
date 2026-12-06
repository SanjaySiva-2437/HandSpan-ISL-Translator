# ISL Translator — Web App

> The real-time translator: camera → MediaPipe → sign segmentation → ONNX model → English text and speech, all inside the browser. No server, no upload, no build step.

[![Live demo](https://img.shields.io/badge/Live%20demo-GitHub%20Pages-2ea44f)](https://sanjaysiva-2437.github.io/isl-translator/)
[![JavaScript](https://img.shields.io/badge/JavaScript-ES%20modules-f7df1e)](https://developer.mozilla.org/docs/Web/JavaScript)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20Vision%20(Web)-0097a7)](https://ai.google.dev/edge/mediapipe)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web%20(WASM)-005ced)](https://onnxruntime.ai)

---

## Overview

The app is a single static page. It runs the same landmark processing as the Python training pipeline (see [`docs/spec.md`](../docs/spec.md)), so the model sees live input in exactly the format it was trained on.

```
Camera frame (30 fps)
   │  MediaPipe Hand Landmarker (2 hands) + Pose Landmarker (lite)
   ▼
142 numbers per frame, shoulder-normalised           ← identical to data-pipeline/extract_landmarks.py
   │  Sign segmenter: starts when a hand is raised, ends on a pause or a hold
   ▼
Clip resampled to 32 frames
   │  ONNX Runtime Web: BiGRU, 263 classes, ~1 ms
   ▼
Top-3 words + confidence  ──►  accepted at ≥50%, or ≥40% when twice the runner-up
   │  Sentence builder (sentence.js)
   ▼
English text + speech (Web Speech API)
```

---

## Features

- **Word mode**: one sign at a time, with the top-3 guesses and confidence bars
- **Sentence mode**: sign word after word, and the app builds an English sentence
  - Words are separated by **lowering the hands** (most accurate) or **holding still** (faster)
  - Lowering the hands for 2 seconds finishes the sentence, which is spoken and kept in a history list
- **ISL → English rules** (`sentence.js`): ISL drops *is/am/are* and articles, puts question words and negation at the end, and puts time words first. Examples:

  | Signed (ISL order) | English |
  |---|---|
  | HELLO I HAPPY | Hello! I am happy. |
  | I HAPPY NOT | I am not happy. |
  | YOU WHERE | Where are you? |
  | HOUSE BIG | The house is big. |
  | TODAY I HAPPY | Today, I am happy. |
  | SHE TEACHER | She is a teacher. |

  Signs the rules cannot place are kept in signing order, and the gloss is always shown next to the English.
- **Framing guide**: checks that the head and both shoulders are visible and at a good distance
- **Collect mode**: record your own examples of any word, or a new gesture, and download them for retraining (see `data-pipeline/merge_clips.py`)
- **Video file test**: run a recorded video through the same pipeline
- **Private by design**: frames are processed on the device and never sent anywhere

---

## Run Locally

```bash
cd web-app
python -m http.server 8000
```

Open `http://localhost:8000` in Chrome and allow the camera. Hardware acceleration must be on (MediaPipe uses the GPU). After changing files, hard-refresh with Ctrl+Shift+R.

## Deploy

Pushing changes under `web-app/` to `master` runs [`.github/workflows/pages.yml`](../.github/workflows/pages.yml), which publishes this folder to GitHub Pages over HTTPS (phones only allow camera access on HTTPS).

## Update the Model

```bash
python ml-model/export/export_onnx.py --weights data/runs/<run>/best.pt --data <dataset.npz> --label-map <label_map.json> \
  --categories data/processed_full/label_categories.json --out web-app/model
```

This writes `model/sign_model.onnx`, `model/labels.json` and `model/meta.json` (each word's category, used by the sentence builder).

---

## Project Structure

```
web-app/
├── index.html        # layout, settings dialog, library imports (MediaPipe, ONNX Runtime Web)
├── style.css         # styles
├── app.js            # camera loop, landmark vector, segmentation, inference, UI, collect mode
├── sentence.js       # ISL gloss -> English rules (pure functions)
├── hukum.mp4         # clip for the custom "Hukum" gesture (MVP button)
└── model/
    ├── sign_model.onnx
    ├── labels.json
    └── meta.json
```

## Browser Support

Chrome or Edge, desktop or Android, with hardware acceleration enabled. An internet connection is needed on first load to fetch MediaPipe and ONNX Runtime from the CDN.

---

*Part of the [ISL Translator](../README.md) project.*
