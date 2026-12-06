"""
Turn a finished training run into README figures and a metrics file.

Reads a run folder from train.py (best.pt, config.json, history.csv) and the dataset it was trained on,
scores the TEST split, and writes:

  ml-model/images/training/training_curves.png      loss + accuracy per epoch (train vs validation)
  ml-model/images/evaluation/category_accuracy.png  test accuracy for each INCLUDE category
  ml-model/images/evaluation/category_confusion.png which categories get mixed up (row-normalised)
  ml-model/images/evaluation/top_confusions.png     the most frequent word -> word mistakes
  ml-model/images/evaluation/per_word_accuracy.png  how many words reach 100%, 90%, ... on the test set
  ml-model/images/dataset/videos_per_word.png       class balance of the dataset
  ml-model/images/dataset/words_per_category.png    vocabulary size per category
  ml-model/images/dataset/sign_<word>.png           what the model sees: landmark frames of one sign
  ml-model/results/metrics.json  +  metrics.md      accuracy, top-5, macro precision/recall/F1, latency, size

Usage (repo root, venv active; needs matplotlib: pip install matplotlib):
  python ml-model\\evaluation\\evaluate.py --run data\\runs\\full1 --data data\\processed_full\\dataset_plus.npz --label-map data\\processed_full\\label_map_plus.json --categories data\\processed_full\\label_categories.json
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "training"))   # train.py, isl_feats.py
import argparse
import csv
import io
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from train import load_model  # noqa: E402

# ---- chart style: white surface, recessive axes, one hue per job (validated reference palette) ----
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"            # categorical slots 1 and 2
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # sequential ramp
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "lines.linewidth": 2,
})
CAT_NAMES = {"Days_and_Time": "Days & time", "Means_of_Transportation": "Transport", "Custom": "Custom (Hukum)"}


def plain(name):
    return re.sub(r"^\s*(\d+|Ex)\.\s*", "", name)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- training curves
def plot_history(hist_csv, out):
    rows = list(csv.DictReader(open(hist_csv)))
    ep = [int(r["epoch"]) for r in rows]
    get = lambda k: [float(r[k]) for r in rows]
    best = int(np.argmax(get("val_acc")))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, title in [(a1, "loss", "Loss"), (a2, "acc", "Accuracy")]:
        ax.plot(ep, get("train_" + key), color=BLUE, label="Training")
        ax.plot(ep, get("val_" + key), color=ORANGE, label="Validation")
        ax.axvline(ep[best], color=INK2, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(title); ax.set_xlabel("Epoch")
        ax.legend(loc="upper right" if key == "loss" else "lower right")
    a1.annotate("best epoch %d" % ep[best], (ep[best], a1.get_ylim()[1] * 0.55), xytext=(-6, 0),
                textcoords="offset points", ha="right", color=INK2, fontsize=9)
    a2.set_ylim(0, 1.02)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    va = get("val_acc")[best]
    a2.annotate(f"{va:.1%}", (ep[best], va), xytext=(-8, 8), textcoords="offset points", ha="right", color=INK, fontsize=10)
    fig.text(0.0, -0.04, "Training loss stays above validation loss because every training clip is randomly augmented "
             "(tilt, mirror, dropped hands) and label smoothing (0.1) is used. The dashed line marks the saved checkpoint.",
             color=INK2, fontsize=9)
    save(fig, out)


# ---------------------------------------------------------------- landmark strip
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]   # indexes into the 7 pose points (nose, shoulders, elbows, wrists)


def plot_sign(clip, word, out, n=8):
    up = ((clip[:, 140] > 0) & (clip[:, 1] < 1.2)) | ((clip[:, 141] > 0) & (clip[:, 64] < 1.2))
    hand = np.where(up)[0]          # sample the part of the clip where a hand is raised (the sign itself)
    lo, hi = (hand[0], hand[-1]) if len(hand) >= 2 else (0, len(clip) - 1)
    frames = np.linspace(lo, hi, n).round().astype(int)
    fig, axes = plt.subplots(1, n, figsize=(2.0 * n, 2.6))
    for ax, t in zip(axes, frames):
        f = clip[t]
        pose = f[126:140].reshape(7, 2)
        ax.set_xlim(-1.8, 1.8); ax.set_ylim(2.4, -1.7); ax.set_aspect("equal"); ax.axis("off")
        for a, b in POSE_EDGES:
            ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], color="#b5b5b5", linewidth=2.5, solid_capstyle="round")
        ax.add_patch(plt.Circle(pose[0], 0.28, fill=False, color="#b5b5b5", linewidth=2))
        for s, col in [(0, ORANGE), (1, BLUE)]:
            if f[140 + s] <= 0:
                continue
            h = f[s * 63:(s + 1) * 63].reshape(21, 3)
            for a, b in HAND_EDGES:
                ax.plot([h[a, 0], h[b, 0]], [h[a, 1], h[b, 1]], color=col, linewidth=1.4)
            ax.scatter(h[:, 0], h[:, 1], s=6, color=col, zorder=3)
        ax.set_title(f"frame {t + 1}", fontsize=9, color=INK2, loc="center", fontweight="normal", pad=2)
    fig.suptitle(f'"{word}": {n} of the 32 landmark frames the model sees (camera view)', x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.subplots_adjust(top=0.80)
    fig.text(0.01, -0.02, "Blue / orange: the two hands (21 points each). Grey: head, shoulders, elbows, wrists. "
             "Coordinates are centred on the shoulders and scaled by shoulder width.", color=INK2, fontsize=9)
    save(fig, out)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path, help="train.py output folder (best.pt, history.csv)")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--label-map", required=True, type=Path)
    ap.add_argument("--categories", type=Path, default=None, help="label_categories.json from prepare_data.py")
    ap.add_argument("--images", type=Path, default=Path("ml-model/images"))
    ap.add_argument("--results", type=Path, default=Path("ml-model/results"))
    ap.add_argument("--signs", default="Hello,Thank you,Mother,Teacher", help="words to draw as landmark strips")
    args = ap.parse_args()

    label_map = json.loads(args.label_map.read_text(encoding="utf-8"))
    names = [n for n, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    disp = [plain(n) for n in names]
    cats_by_name = json.loads(args.categories.read_text(encoding="utf-8")) if args.categories else {}
    cat = [CAT_NAMES.get(cats_by_name.get(n, "Custom"), cats_by_name.get(n, "Custom")) for n in names]

    d = np.load(args.data)
    Xte, yte = d["X_test"].astype(np.float32), d["y_test"].astype(int)
    model = load_model(args.run / "best.pt", len(names))
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(torch.from_numpy(Xte[i:i + 256])) for i in range(0, len(Xte), 256)]).numpy()
    pred = logits.argmax(1)
    top5 = np.argsort(-logits, 1)[:, :5]
    acc = float((pred == yte).mean())
    acc5 = float(np.mean([y in t for y, t in zip(yte, top5)]))

    # precision / recall / F1 per class (classes present in the test split)
    present = sorted(set(yte.tolist()))
    P, R, F = [], [], []
    for c in present:
        tp = int(((pred == c) & (yte == c)).sum()); fp = int(((pred == c) & (yte != c)).sum()); fn = int(((pred != c) & (yte == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        P.append(p); R.append(r); F.append(2 * p * r / (p + r) if p + r else 0.0)
    per_word = {disp[c]: R[i] for i, c in enumerate(present)}

    # latency: one clip, CPU, ONNX Runtime if available (what the browser runs), else PyTorch
    n_params = sum(p.numel() for p in model.parameters())
    lat_ms, engine, onnx_kb = None, "pytorch", None
    try:
        import onnxruntime as ort
        buf = io.BytesIO()
        torch.onnx.export(model, torch.zeros(1, 32, 142), buf, input_names=["clip"], output_names=["logits"],
                          opset_version=17, dynamo=False)
        onnx_kb = len(buf.getvalue()) / 1024
        sess = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
        x = Xte[:1]
        for _ in range(20):
            sess.run(None, {"clip": x})
        t0 = time.perf_counter()
        for _ in range(200):
            sess.run(None, {"clip": x})
        lat_ms, engine = (time.perf_counter() - t0) / 200 * 1000, "onnxruntime"
    except Exception as e:  # noqa: BLE001
        print("onnxruntime timing skipped:", e)
        with torch.no_grad():
            x = torch.from_numpy(Xte[:1])
            for _ in range(10):
                model(x)
            t0 = time.perf_counter()
            for _ in range(100):
                model(x)
            lat_ms = (time.perf_counter() - t0) / 100 * 1000

    # ---- per category
    by_cat = defaultdict(lambda: [0, 0])
    for y, p in zip(yte, pred):
        by_cat[cat[y]][0] += int(y == p); by_cat[cat[y]][1] += 1
    cat_acc = {k: v[0] / v[1] for k, v in by_cat.items()}

    n0 = int(d["n_orig_test"]) if "n_orig_test" in d.files else len(yte)
    metrics = {
        "run": str(args.run), "classes": len(names), "test_clips": int(len(yte)),
        "top1_accuracy": round(acc, 4), "top5_accuracy": round(acc5, 4),
        "top1_include_test_only": round(float((pred[:n0] == yte[:n0]).mean()), 4),
        "macro_precision": round(float(np.mean(P)), 4), "macro_recall": round(float(np.mean(R)), 4),
        "macro_f1": round(float(np.mean(F)), 4),
        "parameters": int(n_params), "onnx_size_kb": round(onnx_kb, 1) if onnx_kb else None,
        "cpu_latency_ms_per_clip": round(lat_ms, 2), "latency_engine": engine,
        "category_accuracy": {k: round(v, 4) for k, v in sorted(cat_acc.items())},
        "words_at_100pct": int(sum(v == 1.0 for v in per_word.values())), "words_in_test": len(per_word),
    }
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    conf = Counter((disp[t], disp[p]) for t, p in zip(yte, pred) if t != p)
    md = ["| Metric | Value |", "|---|---|",
          f"| Classes | {len(names)} |", f"| Test clips | {len(yte)} |",
          f"| Top-1 accuracy | **{acc:.1%}** |", f"| Top-5 accuracy | {acc5:.1%} |",
          f"| Macro precision / recall / F1 | {np.mean(P):.3f} / {np.mean(R):.3f} / {np.mean(F):.3f} |",
          f"| Parameters | {n_params:,} |",
          f"| Model size (ONNX) | {onnx_kb / 1024:.1f} MB |" if onnx_kb else "",
          f"| CPU inference per clip | {lat_ms:.1f} ms ({engine}) |", "",
          "| Category | Test accuracy |", "|---|---|"] + \
         [f"| {k} | {v:.1%} |" for k, v in sorted(cat_acc.items(), key=lambda kv: -kv[1])] + \
         ["", "Most frequent mistakes (true -> predicted):", ""] + [f"- {t} -> {p} ({n}x)" for (t, p), n in conf.most_common(12)]
    (args.results / "metrics.md").write_text("\n".join(l for l in md if l is not None) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "category_accuracy"}, indent=1))

    # ---- figures
    img = args.images
    if (args.run / "history.csv").exists():
        plot_history(args.run / "history.csv", img / "training" / "training_curves.png")

    # category accuracy
    items = sorted(cat_acc.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(items) + 1))
    ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.62)
    for i, (k, v) in enumerate(items):
        ax.text(v + 0.004, i, f"{v:.0%}  (n={by_cat[k][1]})", va="center", fontsize=9, color=INK2, clip_on=False)
    ax.set_xlim(0.7 if min(cat_acc.values()) > 0.75 else 0, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.grid(axis="y", visible=False)
    ax.spines["right"].set_visible(False)
    ax.set_title(f"Test accuracy by category  (overall {acc:.1%}, {len(yte)} clips)")
    save(fig, img / "evaluation" / "category_accuracy.png")

    # category confusion (row normalised, log-ish emphasis on the off-diagonal)
    order = [k for k, _ in sorted(Counter(cat[y] for y in yte).items(), key=lambda kv: -kv[1])]
    idx = {k: i for i, k in enumerate(order)}
    M = np.zeros((len(order), len(order)))
    for y, p in zip(yte, pred):
        M[idx[cat[y]], idx[cat[p]]] += 1
    Mn = M / M.sum(1, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#ffffff"] + BLUES)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(Mn, cmap=cmap, vmin=0, vmax=1); ax.grid(False)
    ax.set_xticks(range(len(order)), order, rotation=45, ha="right"); ax.set_yticks(range(len(order)), order)
    for i in range(len(order)):
        for j in range(len(order)):
            if M[i, j]:
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if Mn[i, j] > 0.55 else INK)
    ax.set_xlabel("Predicted category"); ax.set_ylabel("True category")
    ax.set_title("Where the mistakes go: test clips by true and predicted category")
    save(fig, img / "evaluation" / "category_confusion.png")

    # top word confusions
    top = conf.most_common(12)[::-1]
    if top:
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(top) + 1))
        ax.barh([f"{t}  →  {p}" for (t, p), _ in top], [n for _, n in top], color=BLUE, height=0.62)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True)); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Test clips")
        ax.set_title("Most frequent mistakes (true → predicted)")
        save(fig, img / "evaluation" / "top_confusions.png")

    # per-word accuracy distribution
    bins = [(1.0, 1.01, "100%"), (0.75, 1.0, "75–99%"), (0.5, 0.75, "50–74%"), (0.0, 0.5, "below 50%")]
    counts = [sum(lo <= v < hi for v in per_word.values()) for lo, hi, _ in bins]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar([b[2] for b in bins], counts, color=BLUE, width=0.6)
    for i, c in enumerate(counts):
        ax.text(i, c + max(counts) * 0.02, str(c), ha="center", color=INK, fontsize=10)
    ax.grid(axis="x", visible=False); ax.set_ylabel("Words")
    ax.set_title(f"Test accuracy per word ({len(per_word)} words)")
    save(fig, img / "evaluation" / "per_word_accuracy.png")

    # dataset: videos per word, from splits.csv (written by prepare_data.py next to the dataset): original INCLUDE videos only
    splits = args.data.parent / "splits.csv"
    if splits.exists():
        ytr_all = np.array([int(r["label_id"]) for r in csv.DictReader(open(splits, encoding="utf-8"))])
    else:
        ytr_all = np.concatenate([d["y_train"], d["y_val"], d["y_test"][:n0]])
    cnt = Counter(ytr_all.tolist())
    vals = [cnt.get(i, 0) for i in range(len(names)) if cat[i] != "Custom (Hukum)"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(vals, bins=np.arange(-0.5, max(vals) + 1.5), color=BLUE, edgecolor="white", linewidth=2)
    ax.axvline(np.median(vals), color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(np.median(vals) + 0.3, ax.get_ylim()[1] * 0.92, f"median {np.median(vals):.0f} videos", color=INK2, fontsize=9)
    ax.set_xlabel("Videos per word"); ax.set_ylabel("Words"); ax.grid(axis="x", visible=False)
    ax.set_title(f"Class balance: {sum(vals):,} INCLUDE videos over {len(vals)} words")
    save(fig, img / "dataset" / "videos_per_word.png")

    wc = Counter(c for c in cat if c != "Custom (Hukum)")
    items = sorted(wc.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(items) + 1))
    ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.62)
    for i, (k, v) in enumerate(items):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=9, color=INK2)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Words")
    ax.set_title(f"Vocabulary: {sum(wc.values())} words in {len(wc)} categories")
    save(fig, img / "dataset" / "words_per_category.png")

    for w in [s.strip() for s in args.signs.split(",") if s.strip()]:
        ids = [i for i, n in enumerate(disp) if n.lower() == w.lower()]
        if not ids:
            print("no such word:", w); continue
        k = np.where(yte[:n0] == ids[0])[0]
        if len(k):
            plot_sign(Xte[k[0]], disp[ids[0]], img / "dataset" / f"sign_{re.sub(r'[^a-z0-9]+', '_', w.lower())}.png")


if __name__ == "__main__":
    main()
