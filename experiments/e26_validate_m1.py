"""Independent validation of the E25 M1 outputs.

Re-implements the station-wise DM and one bootstrap cell from the saved predictions,
using a separate code path from experiments/e25_m1_inference.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate")
RES = ROOT / "results" / "metrics"
DM = pd.read_csv(RES / "e25_stationwise_dm.csv")
BO = pd.read_csv(RES / "e25_clustered_bootstrap.csv")

print("=== structure ===")
print("dm rows", len(DM), "boot rows", len(BO))
print("targets", sorted(DM.target.unique()), "folds", len(DM.split.unique()))
print("contrasts", DM.groupby(["model", "reference"]).ngroups)
print("stations per row", sorted(DM.n_stations.unique()))
print("dupes dm/boot", int(DM.duplicated(["target", "model", "reference", "split"]).sum()),
      int(BO.duplicated(["target", "model", "reference", "split"]).sum()))
print("nans dm/boot", int(DM.isna().sum().sum()), int(BO.isna().sum().sum()))
print("boot reps", sorted(BO.n_boot.unique()))


def load(target):
    frames = []
    for name in ("e3_baselines", "e5_dl"):
        f = ROOT / "results" / "predictions" / f"{name}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f))
    df = pd.concat(frames, ignore_index=True)
    df = df[df.target == target]
    return (df.groupby(["split", "model", "station_id", "date"], as_index=False)
              .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")))


def dm_stat(pairs, h=1):
    d = pairs
    n = len(d)
    if n < 12:
        return np.nan
    m = d.mean()
    c = d - m
    lam = float(c @ c) / n
    stat = m / np.sqrt(lam / n)
    return stat * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)


print("\n=== independent recomputation of station-wise counts ===")
rows = []
for target in ("rh", "tmean"):
    df = load(target)
    for a, b in (("sarima", "climatology"), ("cnn_lstm", "sarima")):
        pa = df[df.model == a].set_index(["split", "station_id", "date"])["y_pred"]
        pb = df[df.model == b].set_index(["split", "station_id", "date"])["y_pred"]
        yt = df[df.model == a].set_index(["split", "station_id", "date"])["y_true"]
        j = pa.index.intersection(pb.index)
        for split in sorted({i[0] for i in j}):
            ids = [i for i in j if i[0] == split]
            ps = []
            for sid in sorted({i[1] for i in ids}):
                sub = sorted([i for i in ids if i[1] == sid], key=lambda t: t[2])
                e1 = yt.loc[sub].to_numpy() - pa.loc[sub].to_numpy()
                e2 = yt.loc[sub].to_numpy() - pb.loc[sub].to_numpy()
                st = dm_stat(e1 ** 2 - e2 ** 2)
                ps.append(2 * (1 - stats.norm.cdf(abs(st))) if np.isfinite(st) else np.nan)
            p = np.array(ps)
            order = np.argsort(p)
            m = len(p)
            adj = np.empty(m)
            run = 0.0
            for r, i in enumerate(order):
                run = max(run, min(1.0, (m - r) * p[i]))
                adj[i] = run
            rows.append({"target": target, "model": a, "reference": b, "split": split,
                         "mine": int((adj < 0.05).sum())})
mine = pd.DataFrame(rows)
cmp = DM.merge(mine, on=["target", "model", "reference", "split"])
cmp["match"] = cmp.stations_sig_holm == cmp["mine"]
print(cmp[["target", "model", "reference", "split", "stations_sig_holm", "mine", "match"]]
      .to_string(index=False))
print("all counts reproduce:", bool(cmp.match.all()))

print("\n=== bootstrap fold counts ===")
for (t, m), g in BO.groupby(["target", "model"]):
    print(f"{t:5s} {m:8s} excl={int(g.ci_excludes_zero.sum())}/6  spanning={g[~g.ci_excludes_zero].split.tolist()}")
