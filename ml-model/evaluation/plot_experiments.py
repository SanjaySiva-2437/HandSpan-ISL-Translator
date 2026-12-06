"""
Chart the robustness experiment: stress_test.py results of two runs side by side.

Usage (repo root):
  python ml-model\\evaluation\\plot_experiments.py --a ml-model\\results\\experiments\\run1_stress.txt --a-name "basic augmentation" --b ml-model\\results\\experiments\\run2_stress.txt --b-name "strong augmentation"
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
})


def read(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^(.+?)\s{2,}([\d.]+)%\s*$", line)
        if m and m.group(1).strip() != "condition":
            rows.append((m.group(1).strip(), float(m.group(2)) / 100))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--a-name", default="run A")
    ap.add_argument("--b", required=True); ap.add_argument("--b-name", default="run B")
    ap.add_argument("--out", type=Path, default=Path("ml-model/images/evaluation/stress_test.png"))
    args = ap.parse_args()
    A, B = dict(read(args.a)), read(args.b)
    names = [n for n, _ in B][::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(names) + 1.4))
    y = range(len(names))
    h = 0.36
    ax.barh([i + h / 2 + 0.02 for i in y], [A[n] for n in names], height=h, color=BLUE, label=args.a_name)
    ax.barh([i - h / 2 - 0.02 for i in y], [dict(B)[n] for n in names], height=h, color=ORANGE, label=args.b_name)
    ax.set_yticks(list(y), [n[0].upper() + n[1:] for n in names])
    for i, n in enumerate(names):
        if A[n] < 0.9:   # label only where the gap matters
            ax.text(A[n] + 0.006, i + h / 2 + 0.02, f"{A[n]:.0%}", va="center", fontsize=9, color=INK2)
    ax.set_xlim(0, 1.0); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Robustness: test accuracy under simulated camera and signer changes")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.05), ncol=2)
    fig.text(0.0, -0.06, "40-word model, 97 test clips, 5 random repeats per condition. Strong augmentation trains on "
             "tilted, turned, mirrored clips with hands dropped.", color=INK2, fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight"); plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
