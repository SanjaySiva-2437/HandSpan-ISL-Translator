# ISL Translator — Sign Recognition Model

> A compact bidirectional GRU that recognises 263 Indian Sign Language signs from MediaPipe landmark sequences. It reaches 95.9% test accuracy and runs in about 1 ms per sign in the browser.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org)
[![Model](https://img.shields.io/badge/Model-BiGRU%20680k%20params-6a4ce2)](#model-architecture)
[![ONNX](https://img.shields.io/badge/Export-ONNX%202.6%20MB-005ced)](https://onnx.ai)
[![Accuracy](https://img.shields.io/badge/Top--1-95.9%25-brightgreen)](#results)

---

## Overview

This module trains the classifier at the heart of the translator. Instead of learning from raw pixels, the model sees **landmarks**: 21 points per hand plus 7 upper-body points, for each of 32 frames. That makes it small, fast, and largely independent of background, clothing, skin tone and lighting, which matters for a model that has to work on any webcam.

## Problem

Isolated sign recognition on INCLUDE is hard for a small model:

- **263 classes with a median of 15 videos each**, recorded by a handful of signers
- **Many near-identical signs**: I / you / he / she differ mainly in pointing direction; Dress / Clothing, Pen / Pencil and Saturday / Sunday differ by small movements
- **Real-world cameras differ from the dataset**: phones tilt, people sit off-centre, and left-handed signers mirror every sign
- **It must run in a browser**, on phones, in real time

## Solution

- **Landmark input, normalised by the shoulders**, so position and distance to the camera do not matter
- **Pointing-direction features** computed inside the network (finger direction, palm normal, fingertip position, finger extension), targeted at the pronoun confusions
- **Landmark-space augmentation** that simulates camera tilt, turned bodies, high or low cameras, mirroring, missed detections and speed changes
- **A tiny bidirectional GRU** (680k parameters) with mean + max pooling over time, exported to ONNX for the browser

---

## Model Architecture

```mermaid
flowchart LR
    A["Clip<br/>32 × 142"] --> B["+ pointing features<br/>32 × 170"]
    B --> C["Linear 170→192<br/>LayerNorm · GELU · Dropout 0.2"]
    C --> D["Bidirectional GRU<br/>192 per direction"]
    D --> E["Mean ‖ Max over time<br/>768"]
    E --> F["Dropout 0.4<br/>Linear 768→263"]
    F --> G["Softmax<br/>263 signs"]
```

| Component | Detail |
|---|---|
| Input | 32 frames × 142 values (2 hands × 21 × xyz, 7 pose × xy, 2 hand-present flags) |
| Extra features | 28 per frame: index-finger direction, palm normal, fingertip position vs nose/chest, finger extension |
| Frame encoder | Linear → LayerNorm → GELU → Dropout (0.2), width 192 |
| Sequence model | 1-layer bidirectional GRU, 192 units per direction |
| Pooling | Concatenated mean and max over time (768) |
| Classifier | Dropout (0.4) → Linear → 263 classes |
| Parameters | 680,135 |
| Export | ONNX opset 17, 2.6 MB, runs in ONNX Runtime Web |

The extra features are computed inside `forward()`, so the data files and the app's input (32 × 142) never change. The exact landmark layout is in [`docs/spec.md`](../docs/spec.md).

---

## Training Strategy

| Setting | Value |
|---|---|
| Optimiser | AdamW, OneCycle schedule, peak LR 2e-3 |
| Loss | Cross-entropy with label smoothing 0.1 |
| Batch / epochs | 32 / up to 200, early stopping (patience 40) on validation accuracy |
| Split | Stratified 70 / 15 / 15 per word (seed 42) |
| Custom clips | 180 clips recorded in the app (7 words + "Hukum"), repeated ×6 in training, 45 held out for testing |
| Hardware | NVIDIA GeForce RTX 3060, ~15 minutes |

**Augmentation** (applied to landmarks, then re-normalised by the shoulders, exactly like the app does):

```
mirror (left-handed signer, p=0.2)     tilt ±12°        body turned ±25°      camera above/below ±15°
stretch / shear                        landmark jitter  missed hand detections (up to 20%)
hand lost for 3–8 frames               hand leaves top of frame                 speed ×0.75–1.3, trimming
```

---

## Training Evolution

<p align="center">
  <img src="images/training/training_curves.png" width="100%"/>
  <br/>
  <sub>Validation accuracy climbs to 96.7% (epoch 159, saved checkpoint). Training loss stays above validation loss because every training clip is augmented and labels are smoothed: a sign of regularisation, not underfitting.</sub>
</p>

---

## Results

| Metric | Value |
|---|---|
| Classes | 263 |
| Test clips | 661 (616 INCLUDE + 45 custom) |
| **Top-1 accuracy** | **95.9%** |
| Top-5 accuracy | 99.2% |
| Macro precision / recall / F1 | 0.964 / 0.960 / 0.956 |
| Words recognised perfectly | 240 of 263 |
| Custom held-out clips | 100% (45 / 45) |
| CPU inference | ~1 ms per sign (ONNX Runtime, batch 1) |
| Random-guess baseline | 0.4% |

Full numbers: [`results/metrics.md`](results/metrics.md) · [`results/metrics.json`](results/metrics.json)

> **Context:** the INCLUDE paper's best model reported 85.6% with the official split. This project uses a random stratified split where the same signers appear in training and test, so the numbers are not directly comparable. Signer-independent testing is on the roadmap.

### Accuracy by category

<table>
  <tr>
    <td align="center" width="50%">
      <img src="images/evaluation/category_accuracy.png" width="100%"/>
      <br/><sub>Four INCLUDE categories are perfect. Colours, Home and Clothes are hardest: many of their signs share hand shapes and locations.</sub>
    </td>
    <td align="center" width="50%">
      <img src="images/evaluation/category_confusion.png" width="100%"/>
      <br/><sub>Almost all mistakes stay inside their own category, or go to a sign with the same hand position (Colours → Greetings is Green → Hello).</sub>
    </td>
  </tr>
</table>

### Where the model goes wrong

<table>
  <tr>
    <td align="center" width="50%">
      <img src="images/evaluation/top_confusions.png" width="100%"/>
      <br/><sub>The remaining errors are sensible: Dress ↔ Clothing, Pink → Red, Saturday → Sunday, Pen → Pencil.</sub>
    </td>
    <td align="center" width="50%">
      <img src="images/evaluation/per_word_accuracy.png" width="100%"/>
      <br/><sub>240 of 263 words are recognised perfectly on the test set.</sub>
    </td>
  </tr>
</table>

---

## Robustness Experiment

A model that scores well on the dataset can still fail on a real phone. `evaluation/stress_test.py` replays the test set under 15 simulated changes. Comparing the same 40-word model trained with basic and with strong augmentation:

<p align="center">
  <img src="images/evaluation/stress_test.png" width="85%"/>
  <br/>
  <sub>With basic augmentation, accuracy falls to 31% for a left-handed (mirrored) signer and 77% for a tilted camera. Strong augmentation holds 96–97% in every condition.</sub>
</p>

---

## Experiment Log

Every number below comes from a file in [`results/experiments/`](results/experiments).

| Run | Vocabulary | Change | Test top-1 | Notes |
|---|---|---|---|---|
| run 1 | 40 words | Baseline BiGRU, basic augmentation | 95.9% (97 clips) | 30.9% when mirrored |
| run 2 | 40 words | Strong landmark augmentation | 96.9% | 95.9% when mirrored |
| CV baseline | 40 words | 5-fold cross-validation | 97.5% ± 1.4 (682 clips) | 11 of 17 errors are pointing signs |
| CV + features | 40 words | Pointing-direction features | **98.5% ± 1.1** | 7 clips fixed, 0 broken |
| run 4 | 40 words | + own clips for 7 words | 97.7% (132 clips) | own clips 100% |
| run 5 | 41 classes | + "Hukum" custom gesture | 97.9% (142 clips) | own clips 100% |
| **full1** | **263 classes** | **Full INCLUDE dataset, width 192, GPU** | **95.9% (661 clips)** | top-5 99.2%, macro F1 0.956 |

---

## Data

<table>
  <tr>
    <td align="center" width="50%">
      <img src="images/dataset/words_per_category.png" width="100%"/>
      <br/><sub>262 INCLUDE words in 15 categories (plus the custom "Hukum" gesture).</sub>
    </td>
    <td align="center" width="50%">
      <img src="images/dataset/videos_per_word.png" width="100%"/>
      <br/><sub>4,284 videos. Most words have 14 or 20–21 videos; 31 words have only 8 and 2 have just 4, the main limit on accuracy.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="images/dataset/sign_hello.png" width="100%"/>
  <br/><sub>Model input for "Hello": shoulder-centred landmarks across the sign.</sub>
</p>

---

## Reproduce

From the repository root, with the venv active and the dataset prepared ([`data-pipeline/README.md`](../data-pipeline/README.md)):

```bash
# 1. train (uses the GPU automatically)
python ml-model/training/train.py --aug strong --feats dir,palm,pos,ext --hidden 192 \
  --data data/processed_full/dataset_plus.npz --label-map data/processed_full/label_map_plus.json --out data/runs/full1

# 2. figures + metrics for this README  (pip install matplotlib)
python ml-model/evaluation/evaluate.py --run data/runs/full1 --data data/processed_full/dataset_plus.npz \
  --label-map data/processed_full/label_map_plus.json --categories data/processed_full/label_categories.json

# 3. export to the web app (must print PARITY OK)
python ml-model/export/export_onnx.py --weights data/runs/full1/best.pt --data data/processed_full/dataset_plus.npz \
  --label-map data/processed_full/label_map_plus.json --categories data/processed_full/label_categories.json --out web-app/model
```

Optional experiments:

```bash
python ml-model/evaluation/cv_eval.py --data <dataset.npz> --label-map <map.json> --out data/runs/cv1 --feats dir,palm,pos,ext
python ml-model/evaluation/stress_test.py --data <dataset.npz> --label-map <map.json> --weights data/runs/full1/best.pt --out data/runs/full1/stress.txt
python ml-model/training/ensemble.py --data <dataset.npz> --label-map <map.json> --feats dir,palm,pos,ext --n 5 --out data/runs/ens1
```

---

## Project Structure

```
ml-model/
├── training/
│   ├── train.py              # SignNet / FeatNet models, training loop, GPU support
│   ├── augmentation.py       # landmark-space camera / signer augmentation
│   ├── isl_feats.py          # pointing-direction, palm, position, finger-extension features
│   └── ensemble.py           # train and average several seeds
├── evaluation/
│   ├── evaluate.py           # metrics + all README figures from a run
│   ├── cv_eval.py            # stratified k-fold cross-validation
│   ├── cv_utils.py
│   ├── stress_test.py        # 15-condition robustness test
│   └── plot_experiments.py   # robustness comparison chart
├── export/
│   └── export_onnx.py        # ONNX export + PyTorch/ONNX parity check + app metadata
├── label_maps/               # word -> class index (40-word and full vocabularies)
├── images/                   # training/, evaluation/, dataset/ figures
└── results/                  # metrics.json, metrics.md, experiments/ (raw logs of every run)
```

---

## Roadmap

- [ ] Signer-independent evaluation (leave-one-signer-out on INCLUDE, then CISLR)
- [ ] More data for the 33 words with 8 or fewer videos; targeted recording for Colours and Home
- [ ] Transformer / ST-GCN comparison at the same parameter budget
- [ ] Confidence calibration (temperature scaling) for better "not sure" decisions
- [ ] Continuous recognition: train on stitched sequences with a transition class
- [ ] Face and mouth landmarks for non-manual markers

---

*Part of the [ISL Translator](../README.md) project.*
