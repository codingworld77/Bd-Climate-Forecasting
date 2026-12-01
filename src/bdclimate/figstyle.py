"""Shared matplotlib style, palette and figure-saving helper."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import rcParams  # noqa: E402

#: Resolution and vector export are controlled by the environment so that the
#: same figure code can produce working copies and a print set.
DPI = int(os.environ.get("FIG_DPI", "320"))
EXPORT_PDF = os.environ.get("FIG_PDF", "0") == "1"

# ---------------------------------------------------------------- typography
rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "normal",
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 9,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "grid.linestyle": ":",
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "axes.axisbelow": True,
})

# ------------------------------------------------------------------- naming
FAMILY_ORDER = ["Reference", "Statistical", "Machine learning", "Deep learning"]

FAMILY_COLOR = {
    "Reference": "#7F7F7F",
    "Statistical": "#1B4F72",
    "Machine learning": "#117A65",
    "Deep learning": "#B9770E",
}

MODEL_LABEL = {
    "climatology": "Climatology",
    "seasonal_naive": "Seasonal naive",
    "trend_season_ols": "Trend + season regression",
    "sarima": "SARIMA",
    "sarimax_cov": "SARIMA + climate covariates",
    "var": "VAR on seasonal differences",
    "ridge": "Ridge regression",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
    "cnn": "CNN",
    "cnn_lstm": "CNN-LSTM",
    "cnn_lstm_attn": "CNN-LSTM + attention",
    "cnn_lstm_emb": "CNN-LSTM + station embedding",
}

FAMILY_OF = {
    "climatology": "Reference", "seasonal_naive": "Reference", "trend_season_ols": "Reference",
    "sarima": "Statistical", "sarimax_cov": "Statistical", "var": "Statistical",
    "ridge": "Machine learning", "xgboost": "Machine learning",
    "lstm": "Deep learning", "cnn": "Deep learning", "cnn_lstm": "Deep learning",
    "cnn_lstm_attn": "Deep learning", "cnn_lstm_emb": "Deep learning",
}

TARGET_LABEL = {
    "rh": "Relative humidity (%)",
    "tmean": "Air temperature (\u00b0C)",
}
TARGET_SHORT = {"rh": "Relative humidity", "tmean": "Air temperature"}

SPLIT_LABEL = {
    "holdout_2016_2025": "Holdout\n2016-25",
    "wf1_2011_2013": "Fold 1\n2011-13",
    "wf2_2014_2016": "Fold 2\n2014-16",
    "wf3_2017_2019": "Fold 3\n2017-19",
    "wf4_2020_2022": "Fold 4\n2020-22",
    "wf5_2023_2025": "Fold 5\n2023-25",
}

SEASON_LABEL = {
    "dry": "Dry\n(Nov-Mar)",
    "pre_monsoon": "Pre-monsoon\n(Apr-May)",
    "monsoon": "Monsoon\n(Jun-Sep)",
    "other": "Transitional\n(other months)",
}


def shade(color: str, amount: float) -> tuple[float, float, float]:
    """Lighten (amount > 0) or darken (amount < 0) an hex colour."""
    import matplotlib.colors as mc

    r, g, b = mc.to_rgb(color)
    if amount >= 0:
        return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)
    return (r * (1 + amount), g * (1 + amount), b * (1 + amount))


def family_shade(model: str, index: int, total: int) -> tuple[float, float, float]:
    """A distinguishable tint of the family colour for each member."""
    base = FAMILY_COLOR[FAMILY_OF.get(model, "Reference")]
    if total <= 1:
        return shade(base, 0.0)
    step = 0.55 / max(total - 1, 1)
    return shade(base, index * step)


def panel_label(ax, letter: str) -> None:
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig, path) -> None:
    path = str(path)
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=DPI)
    if EXPORT_PDF:
        fig.savefig(path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
