"""Metrics, skill scores and significance tests (Diebold-Mariano, block bootstrap)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _clean(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[ok], y_pred[ok]


def rmse(y_true, y_pred) -> float:
    y, p = _clean(y_true, y_pred)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y_true, y_pred) -> float:
    y, p = _clean(y_true, y_pred)
    return float(np.mean(np.abs(y - p)))


def pearson_r(y_true, y_pred) -> float:
    y, p = _clean(y_true, y_pred)
    if y.size < 3 or np.std(y) == 0 or np.std(p) == 0:
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])


def r2(y_true, y_pred) -> float:
    """Coefficient of determination, 1 - SSE/SST."""
    y, p = _clean(y_true, y_pred)
    sst = np.sum((y - y.mean()) ** 2)
    if sst == 0:
        return np.nan
    return float(1.0 - np.sum((y - p) ** 2) / sst)


def willmott_d(y_true, y_pred) -> float:
    """Willmott's index of agreement (the reference paper's *d*)."""
    y, p = _clean(y_true, y_pred)
    denom = np.sum((np.abs(p - y.mean()) + np.abs(y - y.mean())) ** 2)
    if denom == 0:
        return np.nan
    return float(1.0 - np.sum((y - p) ** 2) / denom)


def nse(y_true, y_pred) -> float:
    """Nash-Sutcliffe efficiency (identical to r2 over the evaluated sample)."""
    return r2(y_true, y_pred)


def kge(y_true, y_pred) -> float:
    """Kling-Gupta efficiency and its correlation / variability / bias parts."""
    y, p = _clean(y_true, y_pred)
    if y.size < 3:
        return np.nan
    r = np.corrcoef(y, p)[0, 1]
    alpha = np.std(p) / np.std(y) if np.std(y) > 0 else np.nan
    beta = np.mean(p) / np.mean(y) if np.mean(y) != 0 else np.nan
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def kge_parts(y_true, y_pred) -> dict:
    y, p = _clean(y_true, y_pred)
    if y.size < 3:
        return {"r": np.nan, "alpha": np.nan, "beta": np.nan}
    return {
        "r": float(np.corrcoef(y, p)[0, 1]),
        "alpha": float(np.std(p) / np.std(y)) if np.std(y) > 0 else np.nan,
        "beta": float(np.mean(p) / np.mean(y)) if np.mean(y) != 0 else np.nan,
    }


def smape(y_true, y_pred) -> float:
    y, p = _clean(y_true, y_pred)
    denom = np.abs(y) + np.abs(p)
    mask = denom > 0
    if not mask.any():
        return np.nan
    return float(np.mean(2 * np.abs(p[mask] - y[mask]) / denom[mask]) * 100)


def pbias(y_true, y_pred) -> float:
    y, p = _clean(y_true, y_pred)
    if np.sum(y) == 0:
        return np.nan
    return float(100 * np.sum(p - y) / np.sum(y))


def skill_score(mse_model: float, mse_reference: float) -> float:
    """1 - MSE_model / MSE_reference (positive = better than the reference)."""
    if mse_reference <= 0:
        return np.nan
    return float(1.0 - mse_model / mse_reference)


def all_metrics(y_true, y_pred, reference: np.ndarray | None = None) -> dict:
    """Full metric dictionary for one model/target/subset."""
    y, p = _clean(y_true, y_pred)
    out = {
        "n": int(y.size),
        "rmse": rmse(y, p),
        "mae": mae(y, p),
        "r": pearson_r(y, p),
        "r2": r2(y, p),
        "d": willmott_d(y, p),
        "nse": nse(y, p),
        "kge": kge(y, p),
        "smape": smape(y, p),
        "pbias": pbias(y, p),
        "bias": float(np.mean(p - y)) if y.size else np.nan,
    }
    if reference is not None:
        ref, p2 = _clean(reference, p)
        if ref.size and y.size:
            out["skill_vs_climatology"] = skill_score(float(np.mean((p2 - ref) ** 2)),
                                                      float(np.mean((y - ref) ** 2)))
        else:
            out["skill_vs_climatology"] = np.nan
    return out


def diebold_mariano(err1: np.ndarray, err2: np.ndarray, h: int = 1, power: int = 2) -> dict:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample fix.

    ``err1`` and ``err2`` are forecast errors from two models on the same target
    and sample. Positive statistic means model 2 has smaller loss.
    """
    e1, e2 = _clean(err1, err2)
    n = e1.size
    if n < 24:
        return {"dm": np.nan, "p": np.nan, "n": n}
    d = np.abs(e1) ** power - np.abs(e2) ** power
    mean_d = float(np.mean(d))
    # Newey-West style long-run variance with lag h-1
    gamma0 = float(np.mean((d - mean_d) ** 2))
    var = gamma0
    for lag in range(1, h):
        cov = float(np.mean((d[lag:] - mean_d) * (d[:-lag] - mean_d)))
        var += 2 * (1 - lag / h) * cov
    if var <= 0:
        # Identical loss sequences: no evidence of a difference.
        if abs(mean_d) < 1e-12:
            return {"dm": 0.0, "p": 1.0, "n": n}
        return {"dm": np.nan, "p": np.nan, "n": n}
    dm = mean_d / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_adj = dm * hln
    p = float(2 * (1 - stats.norm.cdf(abs(dm_adj))))
    return {"dm": float(dm_adj), "p": p, "n": n}


def block_bootstrap_delta(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block: int = 12,
    n_boot: int = 1000,
    seed: int = 20261130,
) -> dict:
    """Bootstrap CI for RMSE(a) - RMSE(b) using a moving block bootstrap.

    Blocks preserve within-year autocorrelation that an i.i.d. bootstrap would
    destroy, which matters for monthly series.
    """
    y, a = _clean(y_true, pred_a)
    _, b = _clean(np.asarray(y_true, float)[: len(y)], np.asarray(pred_b, float)[: len(y)])
    n = y.size
    if n < 4 * block:
        return {"delta": np.nan, "lo": np.nan, "hi": np.nan}
    delta = rmse(y, a) - rmse(y, b)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    ya, aa, bb = y[idx], a[idx], b[idx]
    diffs = np.sqrt(np.mean((ya - aa) ** 2, axis=1)) - np.sqrt(np.mean((ya - bb) ** 2, axis=1))
    return {
        "delta": float(delta),
        "lo": float(np.percentile(diffs, 2.5)),
        "hi": float(np.percentile(diffs, 97.5)),
        "p_two_sided": float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))),
    }


def self_test(verbose: bool = True) -> list[tuple[str, bool, str]]:
    rng = np.random.default_rng(20261130)
    out: list[tuple[str, bool, str]] = []

    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out.append(("rmse of exact copy is 0", rmse(y, y) == 0, ""))
    out.append(("rmse of +1 offset is 1", abs(rmse(y, y + 1) - 1) < 1e-12, ""))
    out.append(("mae of +1 offset is 1", abs(mae(y, y + 1) - 1) < 1e-12, ""))
    out.append(("r2 of exact copy is 1", abs(r2(y, y) - 1) < 1e-12, ""))
    out.append(("r2 of mean predictor is 0", abs(r2(y, np.full_like(y, y.mean()))) < 1e-12, ""))
    out.append(("d of exact copy is 1", abs(willmott_d(y, y) - 1) < 1e-12, ""))
    out.append(("kge of exact copy is 1", abs(kge(y, y) - 1) < 1e-12, ""))

    # doubling the spread must reduce alpha and therefore KGE
    out.append(("kge penalises variance inflation", kge(y, y * 2) < 1, f"kge={kge(y, y*2):.2f}"))

    # DM test: identical models -> p near 1; clearly worse model -> p small
    e_same = rng.normal(size=400)
    same = diebold_mariano(e_same, e_same)
    worse = diebold_mariano(rng.normal(0, 1, 400), rng.normal(0, 3, 400))
    out.append(("DM identical models p>0.9", same["p"] > 0.9, f"p={same['p']:.3f}"))
    out.append(("DM worse model detected", worse["p"] < 0.01, f"p={worse['p']:.2g}"))

    # bootstrap: model A is strictly worse -> CI entirely above zero
    yb = rng.normal(size=600)
    boot = block_bootstrap_delta(yb, yb + rng.normal(0, 2, 600), yb + rng.normal(0, 1, 600), n_boot=200)
    out.append(("bootstrap CI excludes 0 for a clear difference",
                boot["lo"] > 0, f"delta={boot['delta']:.2f} [{boot['lo']:.2f},{boot['hi']:.2f}]"))

    if verbose:
        for name, ok, detail in out:
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return out


def metrics_table(frame: pd.DataFrame, group_cols: list[str], target_col: str = "y_true",
                  pred_col: str = "y_pred") -> pd.DataFrame:
    """Aggregate metrics over groups (model, target, split, season, ...)."""
    rows = []
    for keys, grp in frame.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row.update(all_metrics(grp[target_col], grp[pred_col]))
        rows.append(row)
    return pd.DataFrame(rows)
