"""Panel-aware inference for model comparisons (M1).

Single source of truth for the two inferential procedures used in the manuscript:

1. Station-wise Diebold-Mariano tests on chronological paired loss differentials, with a
   Bartlett HAC variance, the Harvey-Leybourne-Newbold small-sample correction, and Holm
   correction across stations within a contrast.
2. A station-clustered moving-block bootstrap of the pooled RMSE difference: stations are
   resampled as clusters, months are resampled within station in blocks, and both models are
   scored on the same resampled observations.

The two answer different questions. The first asks at how many stations the difference is
detectable; the second asks how large the pooled difference is when between-station and
within-station dependence are approximately accounted for.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BLOCK = 12          # months; a design choice matching the annual cycle, not fitted
N_BOOT = 2000
SEED = 20261201
CONTRASTS = (("sarima", "climatology"), ("cnn_lstm", "sarima"))
TARGETS = ("rh", "tmean")


def stationwise_dm(err_a, err_b, h: int = 1):
    """Diebold-Mariano statistic for one station's chronological loss differentials."""
    d = np.asarray(err_a, float) ** 2 - np.asarray(err_b, float) ** 2
    n = len(d)
    if n < 12:
        return np.nan, np.nan
    dbar = d.mean()
    dc = d - dbar
    lam = float(np.dot(dc, dc) / n)
    for lag in range(1, h):
        lam += 2 * (1 - lag / h) * float(np.dot(dc[lag:], dc[:-lag]) / n)
    if lam <= 0:
        return np.nan, np.nan
    stat = dbar / np.sqrt(lam / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))


def holm(pvals):
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj


def moving_block_idx(n: int, block: int, rng) -> np.ndarray:
    """Indices for one moving-block resample of a series of length n."""
    starts = rng.integers(0, max(1, n - block + 1), size=int(np.ceil(n / block)))
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return np.clip(idx, 0, n - 1)


def cluster_bootstrap(by_station, n_boot: int = N_BOOT, block: int = BLOCK, rng=None):
    """Stations as clusters; months resampled within station; paired errors preserved."""
    rng = rng or np.random.default_rng(SEED)
    sites = list(by_station)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(len(sites), size=len(sites), replace=True)
        sse_a = sse_b = cnt = 0.0
        for j in pick:
            ea, eb = by_station[sites[j]]
            idx = moving_block_idx(len(ea), block, rng)
            sse_a += float(np.sum(ea[idx] ** 2))
            sse_b += float(np.sum(eb[idx] ** 2))
            cnt += len(idx)
        out[b] = np.sqrt(sse_a / cnt) - np.sqrt(sse_b / cnt)
    return out


def load_pairs(root: Path, target: str) -> pd.DataFrame:
    """Predictions for one target, deep-model seeds averaged to one value per row."""
    frames = []
    for name in ("e3_baselines", "e5_dl"):
        f = root / "results" / "predictions" / f"{name}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f))
    df = pd.concat(frames, ignore_index=True)
    df = df[df.target == target]
    return (df.groupby(["split", "model", "station_id", "date"], as_index=False)
              .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")))


def analyse(root: Path, target: str, a: str, b: str, n_boot: int = N_BOOT, seed: int = SEED):
    """Return (station-level table, bootstrap table) for one contrast."""
    df = load_pairs(root, target)
    if a not in set(df.model) or b not in set(df.model):
        return None
    pa = df[df.model == a].set_index(["split", "station_id", "date"])["y_pred"]
    pb = df[df.model == b].set_index(["split", "station_id", "date"])["y_pred"]
    yt = df[df.model == a].set_index(["split", "station_id", "date"])["y_true"]
    j = pa.index.intersection(pb.index)

    dm_rows, station_rows, boot_rows = [], [], []
    for split in sorted({i[0] for i in j}):
        ids = [i for i in j if i[0] == split]
        per_station, stats_, pvals, sids = {}, [], [], []
        for sid in sorted({i[1] for i in ids}):
            sub = sorted([i for i in ids if i[1] == sid], key=lambda t: t[2])
            ea = yt.loc[sub].to_numpy() - pa.loc[sub].to_numpy()
            eb = yt.loc[sub].to_numpy() - pb.loc[sub].to_numpy()
            per_station[sid] = (ea, eb)
            stat, p = stationwise_dm(ea, eb)
            stats_.append(stat)
            pvals.append(p)
            sids.append(sid)
        pvals = np.asarray(pvals)
        adj = np.full(len(pvals), np.nan)
        ok = np.isfinite(pvals)
        if ok.any():
            adj[ok] = holm(pvals[ok])
        for sid, st, pv, av in zip(sids, stats_, pvals, adj):
            station_rows.append({"split": split, "target": target, "model": a,
                                 "reference": b, "station_id": sid, "dm_stat": st,
                                 "p_raw": pv, "p_holm": av,
                                 "significant": bool(np.isfinite(av) and av < 0.05)})
        dm_rows.append({"target": target, "model": a, "reference": b, "split": split,
                        "n_stations": len(pvals),
                        "stations_sig_holm": int(np.nansum(adj < 0.05)),
                        "median_raw_p": float(np.nanmedian(pvals))})

        boot = cluster_bootstrap(per_station, n_boot=n_boot, rng=np.random.default_rng(seed))
        rmse_a = float(np.sqrt(np.mean(np.concatenate([v[0] for v in per_station.values()]) ** 2)))
        rmse_b = float(np.sqrt(np.mean(np.concatenate([v[1] for v in per_station.values()]) ** 2)))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        boot_rows.append({"target": target, "model": a, "reference": b, "split": split,
                          "rmse_model": round(rmse_a, 3), "rmse_ref": round(rmse_b, 3),
                          "diff": round(rmse_a - rmse_b, 3), "ci_lo": round(lo, 3),
                          "ci_hi": round(hi, 3), "ci_excludes_zero": bool(lo * hi > 0),
                          "n_boot": n_boot, "block": BLOCK, "seed": seed})

    return (pd.DataFrame(dm_rows), pd.DataFrame(station_rows), pd.DataFrame(boot_rows))


def run_all(root: Path, n_boot: int = N_BOOT, seed: int = SEED):
    """Run every target x contrast. Returns (summary, station-level, bootstrap) tables."""
    parts = []
    for target in TARGETS:
        for a, b in CONTRASTS:
            got = analyse(root, target, a, b, n_boot=n_boot, seed=seed)
            if got:
                parts.append(got)
    if not parts:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    return (pd.concat([p[0] for p in parts], ignore_index=True),
            pd.concat([p[1] for p in parts], ignore_index=True),
            pd.concat([p[2] for p in parts], ignore_index=True))
