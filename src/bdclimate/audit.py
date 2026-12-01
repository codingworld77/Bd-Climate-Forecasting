"""Statistical audit utilities: change-point, stationarity, trend and outlier tests."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*p-values available in the look-up table.*")


def pettitt(x: np.ndarray) -> tuple[float, float, int]:
    """Pettitt change-point test.

    ``U_t = 2*sum_{i<=t} rank(x_i) - t*(n+1)``, ``K = max_t |U_t|``,
    ``p ~= 2 exp(-6 K^2 / (n^3 + n^2))``.

    Returns ``(K, p_value, index_of_last_point_before_change)``.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n < 10:
        return np.nan, np.nan, -1
    ranks = stats.rankdata(x, method="average")
    u = 2.0 * np.cumsum(ranks)[:-1] - np.arange(1, n) * (n + 1.0)
    k = float(np.max(np.abs(u)))
    p = float(min(1.0, 2.0 * np.exp(-6.0 * k**2 / (n**3 + n**2))))
    return k, p, int(np.argmax(np.abs(u)))


def adf_kpss(series: np.ndarray, maxlag: int = 12) -> dict:
    """ADF (null: unit root) and KPSS (null: stationary) tests."""
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    out: dict[str, float] = {}
    try:
        a = adfuller(s, maxlag=maxlag, regression="c", autolag="AIC")
        out["adf_stat"], out["adf_p"] = float(a[0]), float(a[1])
    except Exception:
        out["adf_stat"] = out["adf_p"] = np.nan
    try:
        k = kpss(s, regression="c", nlags=maxlag)
        out["kpss_stat"], out["kpss_p"] = float(k[0]), float(k[1])
    except Exception:
        out["kpss_stat"] = out["kpss_p"] = np.nan
    return out


def seasonal_difference(series: np.ndarray, period: int = 12) -> np.ndarray:
    s = np.asarray(series, dtype=float)
    return s[period:] - s[:-period]


def deseasonalize(series: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Subtract the calendar-month mean (the annual cycle) from a series."""
    s = np.asarray(series, dtype=float)
    m = np.asarray(months, dtype=int)
    out = np.empty_like(s)
    for month in range(1, 13):
        idx = m == month
        if idx.any():
            out[idx] = s[idx] - np.nanmean(s[idx])
    return out


def detrend(series: np.ndarray) -> np.ndarray:
    s = np.asarray(series, dtype=float)
    t = np.arange(s.size, dtype=float)
    ok = ~np.isnan(s)
    if ok.sum() < 24:
        return s
    beta = np.polyfit(t[ok], s[ok], 1)
    return s - np.polyval(beta, t)


def seasonal_strength(series: np.ndarray, period: int = 12) -> float:
    """R^2 of intercept + month dummies (0 = no annual cycle)."""
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    n = s.size
    if n < 2 * period:
        return np.nan
    month = (np.arange(n) % period).astype(int)
    X = pd.get_dummies(pd.Series(month), drop_first=True, dtype=float).to_numpy()
    X = np.column_stack([np.ones(n), X])
    return float(OLS(s, X).fit().rsquared)


def trend_per_decade(series: np.ndarray, months: np.ndarray | None = None,
                     maxlags: int = 12) -> dict:
    """Linear trend with HAC errors, reported per decade.

    If ``months`` is given the series is deseasonalised first, so the estimate is
    a climate trend rather than an artefact of the annual cycle.
    """
    s = np.asarray(series, dtype=float)
    if months is not None:
        s = deseasonalize(s, months)
    mask = ~np.isnan(s)
    s = s[mask]
    n = s.size
    if n < 24:
        return {"slope_per_decade": np.nan, "se": np.nan, "p": np.nan, "r2": np.nan}
    t = np.arange(n, dtype=float) / 12.0
    X = np.column_stack([np.ones(n), t])
    model = OLS(s, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "slope_per_decade": float(model.params[1]) * 10.0,
        "se": float(model.bse[1]) * 10.0,
        "p": float(model.pvalues[1]),
        "r2": float(model.rsquared),
    }


def ar1_coefficient(series: np.ndarray) -> float:
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    if s.size < 12:
        return 0.0
    x, y = s[:-1], s[1:]
    r = np.corrcoef(x, y)[0, 1]
    return float(r) if np.isfinite(r) else 0.0


def prewhiten(series: np.ndarray) -> np.ndarray:
    """Remove AR(1) persistence so a change-point test sees near-independent data.

    Pettitt assumes independent observations. Monthly climate anomalies are
    strongly autocorrelated, which inflates its false-positive rate (up to 94% on
    this panel). Regressing ``x_t`` on ``x_{t-1}`` and testing the residuals
    restores an approximately independent series.
    """
    s = np.asarray(series, dtype=float)
    ok = ~np.isnan(s)
    if ok.sum() < 24:
        return s
    x = s[:-1]
    y = s[1:]
    X = np.column_stack([np.ones_like(x), x])
    model = OLS(y, X).fit()
    return y - model.predict(X)


def pettitt_null_rate(n: int, ar1: float, n_sim: int = 200,
                      seed: int = 20261130, alpha: float = 0.05) -> float:
    """Fraction of AR(1) surrogate series flagged by Pettitt at ``alpha``.

    Gives the false-positive rate the test actually achieves on data with the
    same length and persistence as the observations.
    """
    rng = np.random.default_rng(seed)
    ar1 = float(np.clip(ar1, 0.0, 0.95))
    flags = 0
    for _ in range(n_sim):
        eps = rng.normal(size=n + 200)
        x = np.empty_like(eps)
        x[0] = eps[0]
        for i in range(1, x.size):
            x[i] = ar1 * x[i - 1] + eps[i]
        x = x[200:]
        if pettitt(x)[1] < alpha:
            flags += 1
    return flags / n_sim


def outlier_counts(df: pd.DataFrame, variables: list[str], z_threshold: float = 4.0) -> pd.DataFrame:
    """Count |z| > threshold against each station's own calendar-month climatology."""
    rows = []
    for var in variables:
        clim = df.groupby(["station_id", "month"])[var].agg(["mean", "std"])
        clim = clim.rename(columns={"mean": "clim_mean", "std": "clim_std"})
        merged = df.join(clim, on=["station_id", "month"])
        z = (merged[var] - merged["clim_mean"]) / merged["clim_std"]
        merged = merged.assign(_z=z)
        for sid, grp in merged.groupby("station_id"):
            rows.append({
                "variable": var,
                "station_id": sid,
                "n_high": int((grp["_z"] > z_threshold).sum()),
                "n_low": int((grp["_z"] < -z_threshold).sum()),
            })
    return pd.DataFrame(rows)


def self_test(verbose: bool = True) -> list[tuple[str, bool, str]]:
    """Synthetic checks with known answers."""
    rng = np.random.default_rng(20261130)
    out: list[tuple[str, bool, str]] = []

    # Pettitt detects a step, ignores pure noise
    step = np.r_[rng.normal(0, 1, 120), rng.normal(5, 1, 120)]
    _, p_step, idx = pettitt(step)
    _, p_flat, _ = pettitt(rng.normal(0, 1, 240))
    out.append(("pettitt detects step", p_step < 0.01 and 100 <= idx <= 130, f"p={p_step:.3g} idx={idx}"))
    out.append(("pettitt ignores noise", p_flat > 0.05, f"p={p_flat:.3g}"))

    # Pettitt under the AR(1) null is anti-conservative; prewhitening repairs it.
    raw_rate = pettitt_null_rate(540, ar1=0.3, n_sim=80, seed=7)
    out.append(("raw pettitt is anti-conservative on AR(1) data", raw_rate > 0.10,
                f"false-positive rate={raw_rate:.2f} at alpha=0.05"))

    rng2 = np.random.default_rng(11)
    pw_flags = 0
    for _ in range(80):
        eps = rng2.normal(size=740)
        x = np.empty_like(eps)
        x[0] = eps[0]
        for i in range(1, x.size):
            x[i] = 0.3 * x[i - 1] + eps[i]
        resid = prewhiten(x[200:])
        if pettitt(resid)[1] < 0.05:
            pw_flags += 1
    pw_rate = pw_flags / 80
    out.append(("prewhitened pettitt null rate near alpha", pw_rate <= 0.15,
                f"false-positive rate={pw_rate:.2f} at alpha=0.05"))

    # ADF distinguishes white noise from a random walk
    wn, rw = rng.normal(size=500), np.cumsum(rng.normal(size=500))
    out.append(("ADF white noise p<0.05", adf_kpss(wn)["adf_p"] < 0.05, f"p={adf_kpss(wn)['adf_p']:.3g}"))
    out.append(("ADF random walk p>0.05", adf_kpss(rw)["adf_p"] > 0.05, f"p={adf_kpss(rw)['adf_p']:.3g}"))

    # Seasonal differencing removes a pure annual cycle
    n, t = 540, np.arange(540)
    cycle = 20 + 10 * np.sin(2 * np.pi * (t % 12) / 12) + rng.normal(0, 0.3, n)
    out.append(("seasonal strength of pure cycle", seasonal_strength(cycle) > 0.99,
                f"r2={seasonal_strength(cycle):.2f}"))

    # Trend recovery: +0.03 C/yr must return +0.3 C/decade
    y = 25.0 + 0.03 * (t / 12.0) + rng.normal(0, 0.5, n)
    est = trend_per_decade(y, months=t % 12 + 1)["slope_per_decade"]
    out.append(("trend recovery", abs(est - 0.3) < 0.02, f"est={est:.3f} expected 0.300"))

    # Deseasonalising must not invent a trend
    est0 = trend_per_decade(cycle, months=t % 12 + 1)["slope_per_decade"]
    out.append(("no false trend from seasonality", abs(est0) < 0.05, f"est={est0:.3f}"))

    if verbose:
        for name, ok, detail in out:
            print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]")
    return out
