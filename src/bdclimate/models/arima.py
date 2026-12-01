"""SARIMAX fitting and rolling one-step-ahead forecasting.

The model is fitted on the training window and extended over the test window with
fixed parameters; filtered predictions from the extended result are one-step-ahead
forecasts conditioned on observed history.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

SPEC_WINDOW_END = 2010
SEASONAL_PERIOD = 12


def choose_d(endog: np.ndarray) -> int:
    """d = 0 when the seasonally differenced series is already stationary."""
    s = np.asarray(endog, dtype=float)
    if s.size <= SEASONAL_PERIOD + 12:
        return 0
    sd = s[SEASONAL_PERIOD:] - s[:-SEASONAL_PERIOD]
    try:
        p = adfuller(sd, maxlag=12, regression="c", autolag="AIC")[1]
    except Exception:
        return 0
    return 0 if p < 0.05 else 1


def build_frame(station: pd.DataFrame, target: str, predictors: list[str]) -> pd.DataFrame:
    """Endog plus predictors lagged by one month, on a monthly DatetimeIndex."""
    g = station.sort_values("date").set_index("date").asfreq("MS")
    frame = pd.DataFrame({"y": g[target].astype(float)})
    for col in predictors:
        frame[f"x_{col}"] = g[col].astype(float).shift(1)
    return frame


def _fit(endog: np.ndarray, exog: np.ndarray | None, order, seasonal_order):
    model = SARIMAX(
        endog,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False, maxiter=120)


def select_order(frame: pd.DataFrame, spec_end: int = SPEC_WINDOW_END,
                 p_range=(0, 1, 2), q_range=(0, 1, 2),
                 P_range=(0, 1), Q_range=(0, 1)) -> dict:
    """Grid search by AIC on the specification window only."""
    spec = frame[frame.index.year <= spec_end].dropna()
    d = choose_d(spec["y"].to_numpy())
    exog = spec.filter(like="x_").to_numpy() if any(c.startswith("x_") for c in spec) else None
    best = {"order": (1, d, 1), "seasonal_order": (1, 1, 1, SEASONAL_PERIOD), "aic": np.inf}
    for p in p_range:
        for q in q_range:
            for P in P_range:
                for Q in Q_range:
                    order = (p, d, q)
                    sorder = (P, 1, Q, SEASONAL_PERIOD)
                    try:
                        res = _fit(spec["y"].to_numpy(), exog, order, sorder)
                        if np.isfinite(res.aic) and res.aic < best["aic"]:
                            best = {"order": order, "seasonal_order": sorder, "aic": float(res.aic)}
                    except Exception:
                        continue
    return best


def forecast_one_step(frame: pd.DataFrame, order, seasonal_order,
                      train_end: str, test_start: str, test_end: str,
                      train_end_year: int | None = None) -> pd.Series:
    """Fit on the training window, then one-step-ahead forecasts over the test window.

    The evaluation window must be **contiguous** with the training window. ``extend``
    simply appends observations, so any gap would shift every later forecast by one
    month; ``test`` therefore starts the month after the last training month, and
    ``test_start`` only marks where reported predictions begin.
    """
    complete = frame.dropna()
    train = complete[complete.index <= pd.Timestamp(train_end)]
    if train_end_year is not None:
        train = complete[complete.index.year <= train_end_year]
    if len(train) < 60:
        return pd.Series(dtype=float)
    test = complete[(complete.index > train.index[-1]) & (complete.index <= pd.Timestamp(test_end))]
    if test.empty:
        return pd.Series(dtype=float)

    exog_cols = [c for c in complete.columns if c.startswith("x_")]
    # Standardise the exogenous block with *training* statistics. Without this,
    # rainfall (0-500 mm) dominates the likelihood and the coefficients become
    # numerically unstable, which measurably worsened out-of-sample error.
    if exog_cols:
        mu = train[exog_cols].mean()
        sd = train[exog_cols].std().replace(0, 1.0)
        train_x = ((train[exog_cols] - mu) / sd).to_numpy()
        test_x = ((test[exog_cols] - mu) / sd).to_numpy()
    else:
        train_x = test_x = None

    res = _fit(train["y"].to_numpy(), train_x, order, seasonal_order)

    # Extend with the test-window observations and take filtered (one-step) predictions.
    # ``extend`` returns a result without a date index, so positions are used.
    full_y = np.concatenate([train["y"].to_numpy(), test["y"].to_numpy()])
    full_x = np.vstack([train_x, test_x]) if exog_cols else None
    extended = res.extend(full_y, exog=full_x)
    start = len(train)
    end = len(full_y) - 1
    pred = extended.get_prediction(start=start, end=end, dynamic=False).predicted_mean
    pred = pd.Series(np.asarray(pred, dtype=float), index=test.index)
    return pred


def self_test(verbose: bool = True) -> list[tuple[str, bool, str]]:
    """Recover a known AR(1) process and confirm predictions are one-step ahead."""
    rng = np.random.default_rng(2026)
    out: list[tuple[str, bool, str]] = []
    n = 1200
    raw = np.zeros(n)
    for i in range(1, n):
        raw[i] = 0.6 * raw[i - 1] + rng.normal(0, 0.5)
    y = raw[200:]  # drop the burn-in transient
    dates = pd.date_range("1990-01-01", periods=y.size, freq="MS")
    frame = pd.DataFrame({"y": y}, index=dates)
    train_last = frame.index[599]
    test_first = frame.index[600]
    test_last = frame.index[899]
    train = frame.loc[:train_last]

    # No seasonal structure in this synthetic series, so no seasonal differencing.
    res = _fit(train["y"].to_numpy(), None, (1, 0, 0), (0, 0, 0, 0))
    names = list(res.param_names)
    phi = float(res.params[names.index("ar.L1")])
    out.append(("AR(1) coefficient recovered", abs(phi - 0.6) < 0.10, f"phi={phi:.3f} n_train={len(train)}"))

    pred = forecast_one_step(frame, (1, 0, 0), (0, 0, 0, 0),
                             train_last.strftime("%Y-%m-%d"),
                             test_first.strftime("%Y-%m-%d"),
                             test_last.strftime("%Y-%m-%d"))
    # A one-step-ahead forecast of an AR(1) should track y closely; a dynamic
    # forecast would decay to the mean and fail this test.
    actual = frame.loc[pred.index, "y"]
    rmse_val = float(np.sqrt(np.mean((pred - actual) ** 2)))
    corr = float(np.corrcoef(pred, actual)[0, 1])
    out.append(("one-step forecasts track the observed series", rmse_val < 0.7 and corr > 0.5,
                f"rmse={rmse_val:.3f} r={corr:.3f}"))

    naive_rmse = float(np.sqrt(np.mean((frame["y"].shift(1) - frame["y"]).loc[pred.index] ** 2)))
    out.append(("AR(1) beats the random-walk benchmark", rmse_val < naive_rmse,
                f"arima={rmse_val:.3f} vs naive={naive_rmse:.3f}"))

    if verbose:
        for name, ok, detail in out:
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return out
