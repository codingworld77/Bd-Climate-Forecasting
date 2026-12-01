"""E19 - schematic diagrams: framework, evaluation protocol and network architecture.

Run: python experiments/e19_diagrams.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bdclimate import figstyle as S  # noqa: E402

R = ROOT / "results"
FIG = Path(os.environ.get("FIG_DIR", R / "figures"))
FIG.mkdir(parents=True, exist_ok=True)

INK = "#22313F"
GREY = "#7F7F7F"
BLUE = "#1B4F72"
TEAL = "#117A65"
OCHRE = "#B9770E"
RED = "#B03A2E"


def save(fig, name: str) -> None:
    S.save(fig, FIG / f"{name}.png")
    print(f"  {name}.png")


def box(ax, x, y, w, h, text, fc="white", ec=INK, fs=6.6, bold=False, tc=INK, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=3, fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, p0, p1, color=INK, lw=0.9, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=7,
                                 linewidth=lw, color=color, linestyle=ls, zorder=1,
                                 shrinkA=1, shrinkB=1))


# ------------------------------------------------------------------ framework
def fig_framework() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # stage 1: data
    ax.text(0.005, 0.97, "Data", fontsize=7.4, fontweight="bold", color=GREY, va="top")
    box(ax, 0.005, 0.70, 0.20, 0.20,
        "BMD monthly archive\n8 variables, 43 stations\n1950-2025", fc="#F4F6F7")
    box(ax, 0.005, 0.40, 0.20, 0.20,
        "Quality control\nbounds, duplicates,\nstationarity, audit", fc="#F4F6F7")
    box(ax, 0.005, 0.10, 0.20, 0.20,
        "Analysis panel\n22 stations × 540 months\nno imputation", fc="#F4F6F7", bold=False)
    arrow(ax, (0.105, 0.70), (0.105, 0.61))
    arrow(ax, (0.105, 0.40), (0.105, 0.31))

    # stage 2: features and models
    ax.text(0.245, 0.97, "Features and models", fontsize=7.4, fontweight="bold", color=GREY, va="top")
    box(ax, 0.245, 0.55, 0.22, 0.32,
        "Predictor construction\nlags 1,2,3,6,12\nrolling means 3,6,12\nSPI-3, SPI-6, DTR\ncalendar terms", fc="#F4F6F7")
    arrow(ax, (0.205, 0.20), (0.245, 0.55), color=GREY, lw=0.7)

    groups = [
        ("Reference\nclimatology, naive,\ntrend + season", GREY, 0.80),
        ("Statistical\nSARIMA, SARIMAX,\nseasonal VAR", BLUE, 0.56),
        ("Machine learning\nRidge, XGBoost", TEAL, 0.32),
        ("Deep learning\nLSTM, CNN, CNN-LSTM,\nattention, embedding", OCHRE, 0.08),
    ]
    for label, colour, y in groups:
        box(ax, 0.515, y, 0.21, 0.18, label, fc=colour, ec=colour, tc="white")
        arrow(ax, (0.465, 0.71), (0.515, y + 0.09), color=colour, lw=0.8)
        # short stub from each model block to a shared merge bus
        ax.plot([0.725, 0.742], [y + 0.09, y + 0.09], color=colour, lw=0.8, zorder=1)
    ax.plot([0.742, 0.742], [0.17, 0.89], color=INK, lw=0.8, zorder=1)
    arrow(ax, (0.742, 0.745), (0.775, 0.745), color=INK, lw=0.9)

    # stage 3: evaluation
    ax.text(0.775, 0.97, "Evaluation", fontsize=7.4, fontweight="bold", color=GREY, va="top")
    box(ax, 0.775, 0.62, 0.215, 0.25,
        "Partitions\nholdout 2016-2025\n5 walk-forward folds\n5 leave-stations-out folds", fc="#F4F6F7")
    box(ax, 0.775, 0.33, 0.215, 0.23,
        "Metrics and tests\nRMSE, R², d, KGE, skill\nDM, bootstrap, Friedman", fc="#F4F6F7")
    box(ax, 0.775, 0.05, 0.215, 0.22,
        "Outputs\nforecasts 2026-2035\nSHAP attribution\nzonal comparison", fc="#F4F6F7")
    for _, colour, y in groups:
        pass
    arrow(ax, (0.882, 0.62), (0.882, 0.56))
    arrow(ax, (0.882, 0.33), (0.882, 0.27))

    save(fig, "fig04_framework")


# ------------------------------------------------------------------- protocol
def fig_protocol() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(1979, 2027)
    ax.set_ylim(1.55, 7.35)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.grid(axis="x", alpha=0.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Year")

    folds = [(2011, 2014), (2014, 2017), (2017, 2020), (2020, 2023), (2023, 2026)]
    fold_y = [5.85, 5.20, 4.55, 3.90, 3.25]
    holdout_y, loso_y = 6.85, 2.10
    height = 0.46

    def bar(y, x0, x1, colour):
        ax.add_patch(Rectangle((x0, y - height / 2), x1 - x0, height, facecolor=colour,
                               edgecolor="white", linewidth=0.6, zorder=3))

    bar(holdout_y, 1981, 2016, GREY)
    bar(holdout_y, 2016, 2026, BLUE)
    for (a, b), y in zip(folds, fold_y):
        bar(y, 1981, a, GREY)
        bar(y, a, b, BLUE)
    bar(loso_y, 1981, 2016, GREY)
    bar(loso_y, 2016, 2026, OCHRE)

    ax.set_yticks([holdout_y] + fold_y + [loso_y])
    ax.set_yticklabels(["Holdout", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5",
                        "Leave-stations-out\n(5 folds)"], fontsize=6.6)
    ax.tick_params(axis="y", length=0)

    ax.axvline(2016, color=RED, lw=0.8, ls="--", zorder=1)
    ax.text(2016.4, 7.22, "test period begins", fontsize=6.0, color=RED, va="center")

    handles = [Rectangle((0, 0), 1, 1, facecolor=GREY, edgecolor="none"),
               Rectangle((0, 0), 1, 1, facecolor=BLUE, edgecolor="none"),
               Rectangle((0, 0), 1, 1, facecolor=OCHRE, edgecolor="none")]
    labels = ["training data", "test period (same stations)",
              "test period (stations withheld)"]
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.42),
              ncol=3, frameon=False, fontsize=6.2, handlelength=1.2, columnspacing=1.4)

    ax.set_xticks([1981, 1986, 1991, 1996, 2001, 2006, 2011, 2016, 2021, 2026])
    ax.tick_params(axis="x", labelsize=6.5)
    save(fig, "fig05_protocol")


# --------------------------------------------------------------- architecture
def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    blocks = [
        (0.010, "Input window", "12 months\n× 11 channels", "(12, 11)", "#F4F6F7", INK),
        (0.185, "Conv1D", "64 filters\nkernel 3, ReLU", "(12, 64)", BLUE, "white"),
        (0.350, "Max-pool", "width 2", "(6, 64)", "#D6E3F0", INK),
        (0.500, "LSTM", "64 units\ntanh", "(64,)", OCHRE, "white"),
        (0.650, "Dense", "1 unit\nlinear", "(1,)", TEAL, "white"),
        (0.800, "Forecast", "RH or temperature\nat t + 1", "ŷ", "#F4F6F7", INK),
    ]
    w, h = 0.155, 0.38
    y = 0.38
    for i, (x, title, sub, shape, fc, tc) in enumerate(blocks):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.02",
                                    linewidth=0.8, edgecolor=fc if fc != "#F4F6F7" else INK,
                                    facecolor=fc, zorder=2))
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=7.2,
                fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=5.7,
                color=tc, zorder=3, linespacing=1.3)
        ax.text(x + w / 2, y - 0.07, shape, ha="center", va="center", fontsize=6.0,
                color=GREY, style="italic")
        if i:
            prev_x = blocks[i - 1][0] + w
            arrow(ax, (prev_x + 0.004, y + h / 2), (x - 0.004, y + h / 2))

    ax.text(0.5, 0.93, "12-month trailing window  →  local feature extraction  →  temporal memory  →  one-step forecast",
            ha="center", fontsize=6.6, color=GREY)
    ax.text(0.010, 0.13,
            "Variants: LSTM only; CNN only; CNN-LSTM (shown); + temporal attention over the 12 months; "
            "+ 8-dimensional station embedding\nconcatenated with the recurrent state.  "
            "Pooling halves the temporal resolution before the recurrent layer.",
            fontsize=6.0, color=INK, va="top", linespacing=1.4)
    save(fig, "fig06_architecture")


def main() -> int:
    for fn in (fig_framework, fig_protocol, fig_architecture):
        fn()
    return 0


if __name__ == "__main__":
    sys.exit(main())
