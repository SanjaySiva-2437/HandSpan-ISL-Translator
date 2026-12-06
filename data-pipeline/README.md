# ISL Translator — Data Pipeline

> From 57 GB of sign language videos to one compact training file: download INCLUDE, extract MediaPipe landmarks in parallel, split the data, and merge clips recorded in the app.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20API-0097a7)](https://ai.google.dev/edge/mediapipe)
[![Dataset](https://img.shields.io/badge/Dataset-INCLUDE%20263%20signs-f2a600)](https://zenodo.org/records/4010759)

---

## Overview

The model never sees video. This pipeline turns every video into a **32 × 142** array of landmarks, using exactly the same processing as the web app, so training data and live camera input match.

```
INCLUDE zips (Zenodo)
   │  download_include.ps1      resumable download + unzip, 45 zips, ~57 GB
   ▼
4,284 videos (1920×1080)
   │  extract_landmarks.py      MediaPipe Hands + Pose, parallel workers, 0 failures
   ▼
4,284 .npy files (T × 142) + manifest.csv
   │  prepare_data.py           32-frame resampling, stratified 70/15/15 split, category labels
   ▼
dataset.npz (55 MB)
   │  merge_clips.py            + your own clips from the app's collect mode, new gestures
   ▼
dataset_plus.npz  ──►  ml-model/training/train.py
```

---

## Landmark Format

Each frame becomes 142 numbers (full spec: [`docs/spec.md`](../docs/spec.md)):

| Index | Content |
|---|---|
| 0–62 | Left-hand slot: 21 points × (x, y, z) |
| 63–125 | Right-hand slot: 21 points × (x, y, z) |
| 126–139 | Pose: nose, shoulders, elbows, wrists × (x, y) |
| 140–141 | Hand-present flags |

All coordinates are **centred on the midpoint of the shoulders and divided by shoulder width**, and x is corrected for the frame's aspect ratio. This makes the features independent of where the signer stands, how far away they are, and the camera resolution. Missing hands are zeros with their flag at 0.

---

## Dataset

**INCLUDE** (AI4Bharat, IIT Madras): 263 isolated ISL word signs in 15 categories, recorded at 1920×1080.

| | Value |
|---|---|
| Videos processed | 4,284 |
| Words | 262 (+ 1 custom gesture) |
| Videos per word | median 15 (range 4–25) |
| Split | 3,044 train / 620 validation / 620 test, stratified per word |
| Videos with hands in under 50% of frames | 170 (kept: the model learns to cope with missed detections) |

Two dataset quirks are handled automatically:

- Some word folders contain an `Extra/` sub-folder with more videos of that word (27 videos). They are counted toward the parent word, not as a class called "Extra".
- "Ex. Monsoon" has no number; it is displayed as "Monsoon".

---

## Usage

Run everything from the repository root with the virtual environment active (`pip install -r requirements.txt`).

**1. Download and unzip INCLUDE** (Windows PowerShell; resumable, safe to stop and re-run)

```powershell
powershell -ExecutionPolicy Bypass -File data-pipeline\download_include.ps1 -Root F:\include_data -DeleteZips
```

**2. Extract landmarks** (about 45 minutes with 6 workers on a 12-thread CPU; finished videos are skipped on re-runs)

```bash
python data-pipeline/extract_landmarks.py --videos F:/include_data/videos --out F:/include_data/landmarks --models F:/include_data/models --workers 6
```

**3. Build the dataset**

```bash
python data-pipeline/prepare_data.py --landmarks F:/include_data/landmarks --out data/processed_full --label-map ml-model/label_maps/label_map_full.json
```

Writes `dataset.npz`, `splits.csv`, `label_categories.json` (word → category, used by the app's sentence builder) and `report.txt`.

**4. Merge your own clips** (optional; the `clips_*.json` files come from the web app's collect mode)

```bash
python data-pipeline/merge_clips.py --dataset data/processed_full/dataset.npz --label-map ml-model/label_maps/label_map_full.json \
  --clips "C:/Users/<you>/Downloads/clips_*.json" --out data/processed_full/dataset_plus.npz --add-new --repeat 6
```

Each word's clips are split into train / validation / held-out test. `--repeat` oversamples the training part, and `--add-new` turns words that are not in INCLUDE (like "Hukum") into new classes. Then continue with [`ml-model/README.md`](../ml-model/README.md).

---

## Project Structure

```
data-pipeline/
├── download_include.ps1   # Zenodo download (aria2c) + unzip, resumable
├── extract_landmarks.py   # MediaPipe Hands + Pose -> T x 142 .npy per video, multiprocessing
├── prepare_data.py        # label map, stratified split, 32-frame dataset.npz, category labels
└── merge_clips.py         # add app-recorded clips and new gestures to a dataset
```

Data is never committed: `data/`, `landmarks/` and `*.npy` are git-ignored.

---

*Part of the [ISL Translator](../README.md) project.*
