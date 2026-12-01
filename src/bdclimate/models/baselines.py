"""Reference forecasts: climatology, seasonal naive and trend-plus-season regression."""

from __future__ import annotations

import numpy as np
import pandas as pd


def climatology(train: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    """Station-month mean of the training years.

    Falls back to the station mean when a station-month is unseen in training.
    """
    means = train.groupby(["station_id", "month"])[target].mean().rename("pred")
    station_means = train.groupby("station_id")[target].mean().rename("pred_station")
    out = (
        test[["station_id", "month"]]
        .merge(means, left_on=["station_id", "month"], right_index=True, how="left")
        .merge(station_means, left_on="station_id", right_index=True, how="left")
    )
    return out["pred"].fillna(out["pred_station"]).to_numpy(float)


def seasonal_naive(panel: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    """Value observed twelve months earlier (same calendar month, previous year)."""
    lookup = panel.set_index(["station_id", "date"])[target]
    keys = pd.MultiIndex.from_arrays(
        [test["station_id"].to_numpy(), (test["date"] - pd.DateOffset(years=1)).to_numpy()]
    )
    return lookup.reindex(keys).to_numpy(float)


def trend_season_ols(train: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    """Linear trend plus calendar-month dummies, fitted per station.

    This is the linear model that the deep-learning literature typically leaves
    out: it captures trend and seasonality explicitly, so a neural model that
    fails to beat it is not adding value.
    """
    preds = np.full(len(test), np.nan)
    test_pos = {sid: np.flatnonzero(test["station_id"].to_numpy() == sid) for sid in test["station_id"].unique()}
    for sid, grp in train.groupby("station_id"):
        grp = grp.sort_values("date")
        t = (grp["date"].dt.year - 1981) * 12 + grp["date"].dt.month - 1
        X = _design(t.to_numpy(float), grp["month"].to_numpy(int))
        beta, *_ = np.linalg.lstsq(X, grp[target].to_numpy(float), rcond=None)
        idx = test_pos.get(sid)
        if idx is None:
            continue
        sub = test.iloc[idx]
        tt = (sub["date"].dt.year - 1981) * 12 + sub["date"].dt.month - 1
        preds[idx] = _design(tt.to_numpy(float), sub["month"].to_numpy(int)) @ beta
    return preds


def _design(t: np.ndarray, month: np.ndarray) -> np.ndarray:
    """[intercept, trend, 11 month dummies]."""
    dummies = np.zeros((t.size, 11))
    for j, m in enumerate(range(2, 13)):
        dummies[:, j] = (month == m).astype(float)
    return np.column_stack([np.ones(t.size), t, dummies])


def self_test(verbose: bool = True) -> list[tuple[str, bool, str]]:
    """Synthetic checks: each reference must recover a series it can represent."""
    rng = np.random.default_rng(7)
    out: list[tuple[str, bool, str]] = []
    dates = pd.date_range("2000-01-01", periods=120, freq="MS")
    month = dates.month.to_numpy()

    # seasonal_naive must be exact for a perfectly periodic series
    panel = pd.DataFrame({"station_id": 1, "date": dates,
                          "y": np.sin(2 * np.pi * np.arange(120) / 12)})
    test = panel.iloc[24:].copy()
    pred = seasonal_naive(panel, test, "y")
    truth = panel["y"].to_numpy()[12:-12]
    out.append(("seasonal naive exact on periodic series",
                np.allclose(pred, truth), f"max err={np.max(np.abs(pred - truth)):.2e}"))

    # trend_season_ols must recover a pure trend+season process
    y = 20 + 0.01 * np.arange(120) + 5 * np.sin(2 * np.pi * month / 12) + rng.normal(0, 0.1, 120)
    train = pd.DataFrame({"station_id": 1, "date": dates[:84], "month": month[:84], "y": y[:84]})
    test = pd.DataFrame({"station_id": 1, "date": dates[84:], "month": month[84:], "y": y[84:]})
    pred = trend_season_ols(train, test, "y")
    out.append(("trend+season OLS recovers a synthetic process",
                float(np.sqrt(np.mean((pred - test["y"]) ** 2))) < 0.5,
                f"rmse={np.sqrt(np.mean((pred - test['y'])**2)):.3f}"))

    # climatology must reproduce the training mean for a stationary series
    panel2 = pd.DataFrame({"station_id": 1, "date": dates,
                           "month": month, "y": 10 + rng.normal(0, 0.01, 120)})
    train2, test2 = panel2.iloc[:84], panel2.iloc[84:].copy()
    pred = climatology(train2, test2, "y")
    out.append(("climatology close to the true mean", abs(float(np.mean(pred)) - 10) < 0.05,
                f"mean={np.mean(pred):.3f}"))

    if verbose:
        for name, ok, detail in out:
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return out
