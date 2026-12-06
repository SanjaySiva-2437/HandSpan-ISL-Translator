# 🤟 ISL Translator — Real-Time Indian Sign Language to Speech

> Sign in front of any webcam or phone camera and get English text and speech back, live, in the browser. 263 signs, 95.9% test accuracy, and the video never leaves your device.

[![Live demo](https://img.shields.io/badge/Live%20demo-GitHub%20Pages-2ea44f)](https://sanjaysiva-2437.github.io/isl-translator/)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-BiGRU-ee4c2c)](https://pytorch.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands%20%2B%20Pose-0097a7)](https://ai.google.dev/edge/mediapipe)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-005ced)](https://onnxruntime.ai)
[![Accuracy](https://img.shields.io/badge/Test%20accuracy-95.9%25%20(263%20signs)-brightgreen)](ml-model/README.md#results)

---

## What is ISL Translator?

Indian Sign Language is used across the subcontinent, yet India has only about 300 certified sign language interpreters (ISLRTC). Most hearing people cannot understand a signer at all. ISL Translator is an end-to-end system that recognises **263 ISL signs** from a normal camera and turns them into **English text and speech** in real time, both single words and short sentences.

It runs **entirely in the browser**. MediaPipe extracts hand and body landmarks from each frame, a compact bidirectional GRU (2.6 MB) classifies the sign with ONNX Runtime Web, and a rule-based sentence builder rewrites ISL word order as English. There is no server and no upload: the camera feed stays on the device, and the app works on laptops and phones.

**Highlights**

- **95.9% top-1 / 99.2% top-5 accuracy** on 661 held-out test clips across 263 classes (macro F1 0.956)
- **~1 ms inference per sign** on a CPU, so recognition feels instant
- **Robust to real cameras**: landmark-space augmentation keeps accuracy at ~96% under tilt, turned bodies, high or low cameras and left-handed signers (a baseline model drops to 31% when mirrored)
- **Sentence mode** splits a stream of signs into words and builds English ("I happy not" → "I am not happy.")
- **Personalisation**: a built-in collect mode records your own clips, which are merged into training (100% on the signer's held-out clips)

---

## Demo

> 🌐 **[Open the live app](https://sanjaysiva-2437.github.io/isl-translator/)** — allow camera access, use Chrome with hardware acceleration on.

<!-- Add screenshots or a GIF once the UI is final, e.g.:
<table>
  <tr>
    <td align="center" width="50%"><img src="screenshots/sentence_mode.png" width="100%"/><br/><sub><b>Sentence mode</b></sub></td>
    <td align="center" width="50%"><img src="screenshots/word_mode.png" width="100%"/><br/><sub><b>Word mode</b></sub></td>
  </tr>
</table>
> 📹 **[Watch the demo video](LINK)**
-->

<p align="center">
  <img src="ml-model/images/dataset/sign_thank_you.png" width="100%"/>
  <br/><sub>What the model actually sees: hand and body landmarks for the sign "Thank you", extracted by MediaPipe.</sub>
</p>

---

## Results at a glance

| Metric | Value |
|---|---|
| Vocabulary | 263 signs in 16 categories (INCLUDE dataset + custom) |
| Top-1 / Top-5 accuracy | **95.9%** / 99.2% (661 test clips) |
| Macro precision / recall / F1 | 0.964 / 0.960 / 0.956 |
| Words recognised perfectly on the test set | 240 of 263 |
| Model | Bidirectional GRU, 680k parameters, 2.6 MB ONNX |
| Inference | ~1 ms per sign on a CPU (ONNX Runtime) |
| Earlier 40-word model, 5-fold cross-validation | 98.5% (682 clips) |

> **Context:** the INCLUDE paper's best model reported 85.6% on the full dataset with its official split. Our numbers use a random stratified split (the same signers can appear in train and test), so they are not directly comparable. A signer-independent evaluation is on the roadmap.

<table>
  <tr>
    <td align="center" width="50%"><img src="ml-model/images/training/training_curves.png" width="100%"/><br/><sub><b>Training curves</b>: best validation accuracy 96.7% at epoch 159</sub></td>
    <td align="center" width="50%"><img src="ml-model/images/evaluation/stress_test.png" width="100%"/><br/><sub><b>Robustness</b>: strong augmentation vs a baseline under camera changes</sub></td>
  </tr>
</table>

Full evaluation, confusion analysis and the experiment log are in **[ml-model/README.md](ml-model/README.md)**.

---

## System Architecture

```mermaid
flowchart LR
    A[Camera<br/>30 fps] --> B[MediaPipe<br/>Hands + Pose]
    B --> C[142 numbers per frame<br/>shoulder-normalised]
    C --> D[Sign segmenter<br/>pause / hold detection]
    D --> E[32-frame clip]
    E --> F[BiGRU classifier<br/>ONNX Runtime Web]
    F --> G[Word + confidence]
    G --> H[Sentence builder<br/>ISL gloss to English]
    H --> I[Text + speech<br/>Web Speech API]
```

Everything in the diagram runs in the user's browser. The training side, in Python, mirrors the same landmark format exactly (see [`docs/spec.md`](docs/spec.md)):

```
INCLUDE videos ──► MediaPipe landmarks ──► 32×142 clips ──► BiGRU training (PyTorch, GPU) ──► ONNX ──► web app
     (data-pipeline/)                                          (ml-model/)                          (web-app/)
```

---

## Repository Structure

| Module | Description | Docs |
|--------|-------------|------|
| [`data-pipeline/`](data-pipeline) | Dataset download, MediaPipe landmark extraction, train/val/test split, merging custom clips | [README →](data-pipeline/README.md) |
| [`ml-model/`](ml-model) | BiGRU model, augmentation, training, cross-validation, robustness tests, ONNX export, results | [README →](ml-model/README.md) |
| [`web-app/`](web-app) | In-browser translator: live landmarks, sign segmentation, ONNX inference, sentence builder, speech | [README →](web-app/README.md) |
| [`docs/`](docs) | Landmark format specification shared by Python and JavaScript | [spec.md →](docs/spec.md) |

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Landmark extraction | MediaPipe Tasks — Hand Landmarker + Pose Landmarker (Python and Web) |
| Model | PyTorch — bidirectional GRU with pointing-direction features |
| Training | Landmark-space augmentation, AdamW + OneCycle, label smoothing, early stopping |
| Evaluation | Stratified 5-fold cross-validation, 15-condition stress test, per-category analysis |
| Deployment format | ONNX (opset 17) — 2.6 MB |
| In-browser inference | ONNX Runtime Web (WebAssembly) |
| Web app | Vanilla JavaScript, HTML, CSS — no build step |
| Speech | Web Speech API |
| Hosting | GitHub Pages via GitHub Actions |
| Dataset | INCLUDE (AI4Bharat / IIT Madras), 4,284 videos |
| Training hardware | NVIDIA GeForce RTX 3060 |

---

## Quickstart

**Just use it:** open the [live app](https://sanjaysiva-2437.github.io/isl-translator/).

**Run the app locally:**

```bash
git clone https://github.com/SanjaySiva-2437/isl-translator.git
cd isl-translator/web-app
python -m http.server 8000      # then open http://localhost:8000 in Chrome
```

**Rebuild the model from scratch:**

1. **Data** → [`data-pipeline/README.md`](data-pipeline/README.md): download INCLUDE, extract landmarks, build the dataset
2. **Model** → [`ml-model/README.md`](ml-model/README.md): train on the GPU, evaluate, export to ONNX
3. **App** → [`web-app/README.md`](web-app/README.md): run and deploy the translator

---

## Roadmap

- [ ] Continuous signing without pauses: train on stitched sign sequences with a "transition" class
- [ ] Sentence-level translation with a sequence model (iSign / ISLTranslate datasets)
- [ ] Signer-independent evaluation on CISLR (different signers and cameras)
- [ ] Facial expression and mouth features for questions and negation
- [ ] Offline mode: bundle MediaPipe and ONNX Runtime so the app works without internet
- [ ] English → ISL direction with an animated avatar
- [ ] Hindi and Tamil speech output

---

## Team

Built by **S. Sanjay Siva** ([@SanjaySiva-2437](https://github.com/SanjaySiva-2437)), SRM Institute of Science and Technology, as a BTech mini-project.

<!-- Add teammates here:
| Name | GitHub |
|------|--------|
| S. Sanjay Siva | [@SanjaySiva-2437](https://github.com/SanjaySiva-2437) |
-->

---

## Acknowledgements

- **INCLUDE dataset**: Sridhar, A., Ganesan, R. G., Kumar, P., & Khapra, M. (2020). *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition.* ACM Multimedia 2020. [Zenodo](https://zenodo.org/records/4010759). The dataset is not redistributed in this repository.
- **MediaPipe** by Google, and **ONNX Runtime** by Microsoft.
