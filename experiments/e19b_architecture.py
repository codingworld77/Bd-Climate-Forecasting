"""Figure 6: CNN-LSTM architecture, drawn to match the layers in models/dl.py.

Shapes follow the implementation: Conv1d(padding=kernel//2) preserves the sequence
length, MaxPool1d(2) halves it.
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bdclimate import figstyle as S  # noqa: E402

FIG = Path(os.environ.get("FIG_DIR", ROOT / "results" / "figures"))
FIG.mkdir(parents=True, exist_ok=True)

INK = "#1a1a1a"
GREY = "#6b6b6b"
PALETTE = {
    "grey": ("#e8e8e8", "#9a9a9a"),
    "blue": ("#d6e4f5", "#7aa3d4"),
    "green": ("#d8eee0", "#7fb894"),
    "orange": ("#fbe3c8", "#e0a969"),
    "purple": ("#e6ddf5", "#a48ac9"),
}


def box(ax, x, y, w, h, title, sub, colour, fs=8.2, sfs=6.4, bold=True):
    fill, edge = PALETTE[colour]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                                linewidth=1.1, edgecolor=edge, facecolor=fill, zorder=2))
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=INK, zorder=3)
    if sub:
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=sfs,
                color=GREY, zorder=3, linespacing=1.25)


def arrow(ax, p0, p1, lw=1.1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                                 linewidth=lw, color=INK, zorder=1, shrinkA=2, shrinkB=2))


def label(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="center", fontsize=7.0, color=GREY,
            style="italic", zorder=3)


def main() -> int:
    fig = plt.figure(figsize=(7.4, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.28,
                          left=0.02, right=0.98, top=0.93, bottom=0.03)

    # ---------------------------------------------------------------- panel a
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a)  Hybrid CNN-LSTM (deep-learning reference)", loc="left",
                 fontsize=8.6, fontweight="bold", color=INK, pad=6)

    blocks = [
        (0.010, "Input window", "12 months x 11 channels", "(12, 11)", "grey"),
        (0.208, "Conv1D", "64 filters, kernel 3, ReLU", "(12, 64)", "blue"),
        (0.406, "MaxPool1D", "pool width 2", "(6, 64)", "blue"),
        (0.604, "LSTM", "64 units, final state h$_T$", "(64)", "green"),
        (0.802, "Dense", "$\\hat{y} = w^T h_T + b$", "(1)", "orange"),
    ]
    w, h, y = 0.188, 0.50, 0.26
    for i, (x, title, sub, shape, colour) in enumerate(blocks):
        box(ax, x, y, w, h, title, sub, colour)
        label(ax, x + w / 2, y - 0.13, shape)
        if i:
            prev = blocks[i - 1][0] + w
            arrow(ax, (prev + 0.004, y + h / 2), (x - 0.004, y + h / 2))
    ax.text(0.010, 0.97, "Channels: RH, Tmax, Tmin, rainfall, cloud, wind, SPI-3, SPI-6, "
            "DTR, sin(month), cos(month)", fontsize=6.4, color=GREY, style="italic", va="top")

    # ---------------------------------------------------------------- panel b
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("(b)  Variants", loc="left", fontsize=8.6, fontweight="bold",
                  color=INK, pad=6)

    variants = [
        ("LSTM", [("Input", "(12, 11)", "grey"), ("LSTM, 64 units", "(64)", "green"),
                  ("Dense", "(1)", "orange")]),
        ("CNN", [("Input", "(12, 11)", "grey"), ("Conv1D 64, k=3, ReLU", "(12, 64)", "blue"),
                 ("MaxPool1D, width 2", "(6, 64)", "blue"),
                 ("Global average pool", "(64)", "blue"), ("Dense", "(1)", "orange")]),
        ("CNN-LSTM + temporal\nattention",
         [("Input", "(12, 11)", "grey"), ("Conv1D -> MaxPool", "(6, 64)", "blue"),
          ("LSTM, all states", "(6, 64)", "green"),
          ("Additive attention", "(64)", "purple"), ("Dense", "(1)", "orange")]),
        ("CNN-LSTM + station\nembedding",
         [("Input", "(12, 11)", "grey"), ("Conv1D -> Pool -> LSTM", "(64)", "green"),
          ("Station ID -> embedding", "(8)", "purple"),
          ("Concatenate", "(72)", "purple"), ("Dense", "(1)", "orange")]),
    ]
    card_w, gap = 0.232, 0.024
    for k, (name, steps) in enumerate(variants):
        x0 = 0.010 + k * (card_w + gap)
        ax2.add_patch(FancyBboxPatch((x0, 0.02), card_w, 0.96,
                                     boxstyle="round,pad=0.006,rounding_size=0.02",
                                     linewidth=1.0, edgecolor="#c8c8c8",
                                     facecolor="white", zorder=1))
        ax2.text(x0 + card_w / 2, 0.90, name, ha="center", va="center", fontsize=7.6,
                 fontweight="bold", color=INK, linespacing=1.2)
        n = len(steps)
        top, bottom = 0.80, 0.10
        step_h = (top - bottom) / n * 0.72
        spacing = (top - bottom) / n
        for j, (title, shape, colour) in enumerate(steps):
            cy = top - j * spacing
            fill, edge = PALETTE[colour]
            ax2.add_patch(FancyBboxPatch((x0 + 0.014, cy - step_h / 2), card_w - 0.028, step_h,
                                         boxstyle="round,pad=0.004,rounding_size=0.012",
                                         linewidth=0.9, edgecolor=edge, facecolor=fill, zorder=2))
            ax2.text(x0 + card_w / 2 - 0.020, cy, title, ha="center", va="center",
                     fontsize=5.9, color=INK, zorder=3)
            ax2.text(x0 + card_w - 0.020, cy, shape, ha="right", va="center", fontsize=5.6,
                     color=GREY, style="italic", zorder=3)
            if j:
                arrow(ax2, (x0 + card_w / 2, cy + spacing - step_h / 2),
                      (x0 + card_w / 2, cy + step_h / 2), lw=0.8)

    S.save(fig, FIG / "fig06_architecture.png")
    print("fig06_architecture.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
