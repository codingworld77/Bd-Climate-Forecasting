"""Feature construction.

For a row dated t the predictors use information available at or before t, and the
target is the value at t + horizon. Sequence models receive an 11-channel window of
12 months; tabular models receive explicit lags and trailing means. Drought
indicators are non-parametric SPI-3 and SPI-6 computed from the rainfall record.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Reference period for climatology and SPI distributions. The earliest part of
#: the record, so it lies inside every walk-forward training window (the first
#: fold trains through 2010).
REF_START, REF_END = 1981, 2000

LAGS = (1, 2, 3, 6, 12)
ROLL_WINDOWS = (3, 6, 12)

#: Channels fed to sequence models, stacked over the input window.
CHANNELS = [
    "rh", "tmax", "tmin", "rain", "cloud", "wind",
    "spi3", "spi6", "dtr", "month_sin", "month_cos",
]

TARGETS = {"rh": "rh", "tmean": "tmean"}


def normal_score(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map ``values`` to standard-normal scores using the reference ECDF.

    ``score = Phi^-1((rank - 0.5) / n)`` with the reference sample providing the
    ranks. Values outside the reference range are clipped to the tails.
    """
    ref = np.sort(reference[~np.isnan(reference)])
    n = ref.size
    if n < 24:
        return np.full_like(values, np.nan, dtype=float)
    ranks = np.searchsorted(ref, values, side="right")
    p = (ranks - 0.5) / n
    p = np.clip(p, 1.0 / (2 * n), 1.0 - 1.0 / (2 * n))
    from scipy.special import ndtri

    return ndtri(p)


def _check_contiguous(g: pd.DataFrame) -> None:
    dates = pd.to_datetime(g["date"]).sort_values()
    expected = pd.period_range(dates.iloc[0], dates.iloc[-1], freq="M").to_timestamp()
    if len(dates) != len(expected) or not (dates.to_numpy() == expected.to_numpy()).all():
        raise ValueError("station series is not contiguous; lag features would be misaligned")


def station_features(g: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build features and targets for one contiguous station series."""
    g = g.sort_values("date").reset_index(drop=True).copy()
    _check_contiguous(g)

    out = pd.DataFrame({"station_id": g["station_id"], "date": g["date"]})
    year = g["date"].dt.year
    ref_mask = (year >= REF_START) & (year <= REF_END)

    # --- raw contemporaneous values (observed at t, used to forecast t+h) ----
    for var in ("rh", "tmax", "tmin", "rain", "cloud", "wind"):
        out[var] = g[var].astype(float)

    out["tmean"] = (g["tmax"] + g["tmin"]) / 2.0
    out["dtr"] = g["tmax"] - g["tmin"]

    # --- calendar ------------------------------------------------------------
    month = g["date"].dt.month
    out["month"] = month
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["t_index"] = np.arange(len(g), dtype=float)

    # --- drought indices (trailing rainfall accumulations) -------------------
    for window in (3, 6):
        roll = g["rain"].astype(float).rolling(window, min_periods=window).sum()
        ref = roll.to_numpy()[ref_mask.to_numpy()]
        out[f"spi{window}"] = normal_score(roll.to_numpy(), ref)

    # --- anomalies relative to the training-period climatology ---------------
    ref_df = pd.DataFrame({
        "month": month[ref_mask],
        "rh": out.loc[ref_mask, "rh"],
        "tmean": out.loc[ref_mask, "tmean"],
        "rain": out.loc[ref_mask, "rain"],
    })
    clim = ref_df.groupby("month").mean()
    for var in ("rh", "tmean", "rain"):
        out[f"{var}_anom"] = out[var] - month.map(clim[var])

    # --- explicit lags and trailing means (tabular models) -------------------
    for var in ("rh", "tmax", "tmin", "rain", "cloud", "wind", "spi6"):
        for lag in LAGS:
            out[f"{var}_lag{lag}"] = out[var].shift(lag)
        for window in ROLL_WINDOWS:
            out[f"{var}_mean{window}"] = out[var].rolling(window, min_periods=window).mean()

    # --- targets: value at t + horizon --------------------------------------
    for name, src in TARGETS.items():
        out[f"y_{name}"] = out[src].shift(-horizon)
    out["horizon"] = horizon
    return out


def build_dataset(panel: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Stack per-station feature frames into one dataset."""
    parts = [station_features(g, horizon=horizon) for _, g in panel.groupby("station_id")]
    return pd.concat(parts, ignore_index=True)


def tabular_columns(df: pd.DataFrame) -> list[str]:
    """Columns usable as predictors in tabular models (no raw future info)."""
    exclude = {"station_id", "date", "month", "y_rh", "y_tmean", "horizon"}
    return [
        c
        for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


def drop_incomplete(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Keep rows with a complete predictor set and both targets present."""
    need = list(dict.fromkeys(columns + ["y_rh", "y_tmean"]))
    return df.dropna(subset=need).reset_index(drop=True)
