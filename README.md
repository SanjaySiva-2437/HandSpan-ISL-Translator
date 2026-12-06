# ISL Translator

Real-time Indian Sign Language (ISL) to English text and speech, running entirely in the browser.
SRM mini-project.

Camera → MediaPipe hand + pose landmarks → 32-frame clip (32 × 142 numbers) → SignNet (bidirectional GRU, ONNX)
→ word → sentence builder → text + speech. No server: the video never leaves the device.

Live app: https://sanjaysiva-2437.github.io/isl-translator/

## The app

- **Sentences mode** (default): sign one word at a time, lower your hands briefly between words, and lower them
  for 2 seconds to finish the sentence. The signs are shown in signing order (the ISL gloss) and rewritten as
  English by `app/sentence.js` (adds is/am/are and articles, moves question words to the front, puts negation and
  time words in English order). In Settings you can switch to **Hold still** to separate words without lowering your hands.
- **Words mode**: one sign at a time with the top-3 guesses, as before.
- **MVP** button: press, make the glasses gesture, press again to play the Hukum animation.
- **Settings**: confidence threshold, collect mode for recording your own training clips, testing a video file.

## Setup (Windows, PowerShell)

```
python -m venv <path-outside-repo>
<path>\Scripts\Activate.ps1
pip install -r requirements.txt
```

For training on the NVIDIA GPU, install the CUDA build of PyTorch (pick the CUDA version shown on pytorch.org for your driver):

```
pip install torch --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The second line must print `True` and your GPU's name.

## Training on the full INCLUDE dataset (263 words)

1. **Download and unzip** all 15 categories (~57 GB; resumable, safe to stop and re-run):
   ```
   powershell -ExecutionPolicy Bypass -File scripts\download_include.ps1 -Root F:\include_data -DeleteZips
   ```
2. **Extract landmarks** (videos already done are skipped; use your CPU core count minus 2 for `--workers`):
   ```
   python scripts\extract_landmarks.py --videos F:\include_data\videos --out F:\include_data\landmarks --models F:\include_data\models --workers 6
   ```
3. **Prepare the data** (writes a separate label map so the 40-word model stays usable):
   ```
   python scripts\prepare_data.py --landmarks F:\include_data\landmarks --out data\processed_full --label-map label_map_full.json
   ```
4. **Add your own clips and the Hukum gesture** (the clips_*.json files from collect mode):
   ```
   python scripts\merge_clips.py --dataset data\processed_full\dataset.npz --label-map label_map_full.json --clips <folder>\clips_*.json --out data\processed_full\dataset_plus.npz --add-new --repeat 6
   ```
5. **Train on the GPU**:
   ```
   python scripts\train.py --aug strong --feats dir,palm,pos,ext --hidden 192 --data data\processed_full\dataset_plus.npz --label-map data\processed_full\label_map_plus.json --out data\runs\full1
   ```
6. **Export to the app** (`--categories` lets the sentence builder know which words are adjectives, people, time words and so on):
   ```
   python scripts\export_onnx.py --weights data\runs\full1\best.pt --data data\processed_full\dataset_plus.npz --label-map data\processed_full\label_map_plus.json --categories data\processed_full\label_categories.json --out app\model
   ```
   It must end with `PARITY OK`.

## Run the app locally

```
cd app
python -m http.server 8000
```
Open http://localhost:8000 in Chrome (hardware acceleration on) and hard-refresh with Ctrl+Shift+R after changes.

## Files

- `docs/spec.md` – the landmark format; the Python extractor and the app must match it exactly.
- `scripts/` – download, extraction, data prep, training, cross-validation, stress test, export.
- `app/` – the web app (`index.html`, `style.css`, `app.js`, `sentence.js`, `model/`).

## Dataset

INCLUDE (AI4Bharat / IIT Bombay), https://zenodo.org/records/4010759. Not included in this repository; keep it outside the repo.
Licensed for non-commercial research use.
