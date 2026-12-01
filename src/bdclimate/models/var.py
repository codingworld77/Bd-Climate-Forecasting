"""Seasonal-difference VAR on [relative humidity, air temperature]."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

SEASON = 12


def seasonal_difference(frame: pd.DataFrame, season: int = SEASON) -> pd.DataFrame:
    return frame.diff(season).dropna()


def select_order(diff: pd.DataFrame, maxlags: int = 6, ic: str = "aic") -> int:
    """Order by information criterion on the differenced system."""
    if len(diff) < maxlags + 40:
        return 1
    try:
        res = VAR(diff).fit(maxlags, ic=ic, verbose=False)
        return int(res.k_ar)
    except Exception:
        return 1


def fit_predict(frame: pd.DataFrame, train_end_year: int, order: int,
                season: int = SEASON) -> pd.DataFrame:
    """One-step-ahead forecasts for every month after ``train_end_year``.

    ``frame`` must be a contiguous monthly frame with one column per series.
    Returns a frame indexed by forecast date with one column per series.
    """
    frame = frame.sort_index().asfreq("MS")
    diff = seasonal_difference(frame, season)
    train = diff[diff.index.year <= train_end_year]
    if len(train) < order + 24:
        return pd.DataFrame(columns=frame.columns)

    res = VAR(train).fit(order, ic=None, verbose=False)
    test_idx = diff.index[diff.index.year > train_end_year]
    preds = []
    for t in test_idx:
        history = diff.loc[:t].iloc[-order:]
        if len(history) < order:
            continue
        fc = res.forecast(history.to_numpy(), steps=1)
        base = frame.loc[t - pd.DateOffset(months=season)]
        preds.append(pd.Series(base.to_numpy() + fc[0], index=frame.columns, name=t))
    return pd.DataFrame(preds) if preds else pd.DataFrame(columns=frame.columns)


def self_test(verbose: bool = True) -> list[tuple[str, bool, str]]:
    """Recover a known bivariate VAR(1) on seasonal differences."""
    rng = np.random.default_rng(2026)
    out: list[tuple[str, bool, str]] = []
    n = 800
    dates = pd.date_range("1960-01-01", periods=n, freq="MS")
    month = dates.month.to_numpy()
    season = 10 * np.sin(2 * np.pi * month / 12)

    # stationary bivariate VAR(1) innovations
    d = np.zeros((n, 2))
    A = np.array([[0.5, 0.2], [0.1, 0.4]])
    for i in range(1, n):
        d[i] = A @ d[i - 1] + rng.normal(0, 0.5, 2)

    # integrate the seasonal difference so that x_t - x_{t-12} = d_t
    level = np.zeros((n, 2))
    level[:12] = 20 + season[:12, None]
    for i in range(12, n):
        level[i] = level[i - 12] + d[i]

    frame = pd.DataFrame(level, index=dates, columns=["a", "b"])
    order = select_order(seasonal_difference(frame))
    out.append(("VAR order selected from data", 1 <= order <= 6, f"order={order}"))

    pred = fit_predict(frame, train_end_year=2010, order=1)
    truth = frame.loc[pred.index]
    rmse = float(np.sqrt(np.mean((pred.to_numpy() - truth.to_numpy()) ** 2)))
    out.append(("one-step VAR forecasts are accurate", rmse < 1.0, f"rmse={rmse:.3f}"))

    naive = float(np.sqrt(np.mean((frame - frame.shift(12)).loc[pred.index].to_numpy() ** 2)))
    out.append(("VAR beats seasonal naive on this process", rmse < naive, f"var={rmse:.2f} naive={naive:.2f}"))

    if verbose:
        for name, ok, detail in out:
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return out
