"""Gradient-boosted regression with a temporal validation split for early stopping."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:  # pragma: no cover - import guard
    from xgboost import XGBRegressor

    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False


FEATURE_COLUMNS_EXCLUDE = {"station_id", "date", "month", "y_rh", "y_tmean", "horizon"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in FEATURE_COLUMNS_EXCLUDE and pd.api.types.is_numeric_dtype(df[c])
    ]


def _xy(df: pd.DataFrame, target_col: str, cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    X = df[cols].copy()
    X["station_id"] = df["station_id"].astype("category")
    return X, df[target_col].to_numpy(float)


def fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str,
    params: dict | None = None,
    val_months: int = 60,
    seed: int = 20261130,
) -> np.ndarray:
    """Fit on ``train`` with a temporal validation slice, predict ``test``."""
    if not HAS_XGB:
        raise ImportError("xgboost is required for the GBM baseline")
    cols = feature_columns(train)
    train = train.sort_values(["station_id", "date"])
    cutoff = train["date"].max() - pd.DateOffset(months=val_months)
    fit_rows = train[train["date"] <= cutoff]
    val_rows = train[train["date"] > cutoff]
    if len(val_rows) < 50:  # too little validation data: fall back to all rows
        fit_rows, val_rows = train, None

    X_fit, y_fit = _xy(fit_rows, target_col, cols)
    base = dict(
        n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=5,
        objective="reg:squarederror", tree_method="hist", random_state=seed,
        enable_categorical=True, early_stopping_rounds=50 if val_rows is not None else None,
    )
    base.update(params or {})
    model = XGBRegressor(**base)
    if val_rows is not None:
        X_val, y_val = _xy(val_rows, target_col, cols)
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_fit, y_fit, verbose=False)

    X_test, _ = _xy(test, target_col, cols)
    return np.asarray(model.predict(X_test), dtype=float)


def self_test(verbose: bool = True) -> list[tuple[str, bool, str]]:
    """A nonlinear synthetic target must be fitted better than a linear one."""
    rng = np.random.default_rng(2026)
    out: list[tuple[str, bool, str]] = []
    if not HAS_XGB:
        out.append(("xgboost available", False, "not installed"))
        return out

    n = 1200
    dates = pd.date_range("1985-01-01", periods=n, freq="MS")
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    month = dates.month.to_numpy()
    y = 3 * np.sin(x1) + 0.8 * x2 ** 2 + 2 * np.cos(2 * np.pi * month / 12) + rng.normal(0, 0.3, n)
    df = pd.DataFrame({
        "station_id": 1, "date": dates, "month": month,
        "month_sin": np.sin(2 * np.pi * month / 12), "month_cos": np.cos(2 * np.pi * month / 12),
        "x1": x1, "x2": x2, "y_rh": y, "y_tmean": y,
    })
    train, test = df.iloc[:900], df.iloc[900:]
    pred = fit_predict(train, test, "y_rh", val_months=60)
    rmse = float(np.sqrt(np.mean((pred - test["y_rh"].to_numpy()) ** 2)))
    linear = np.column_stack([np.ones(len(test)), test["x1"], test["x2"], test["month"]])
    beta, *_ = np.linalg.lstsq(
        np.column_stack([np.ones(len(train)), train["x1"], train["x2"], train["month"]]),
        train["y_rh"].to_numpy(), rcond=None)
    lin_rmse = float(np.sqrt(np.mean((linear @ beta - test["y_rh"].to_numpy()) ** 2)))
    out.append(("GBM beats a linear model on a nonlinear target", rmse < lin_rmse,
                f"gbm={rmse:.2f} linear={lin_rmse:.2f}"))
    out.append(("GBM error is small in absolute terms", rmse < 0.8, f"rmse={rmse:.3f}"))

    if verbose:
        for name, ok, detail in out:
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return out
