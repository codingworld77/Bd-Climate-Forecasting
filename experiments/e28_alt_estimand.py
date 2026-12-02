"""Diagnostic: equal-weighted station-mean estimand vs pooled RMSE difference.

Writes only new files under results/diagnostics/; official outputs untouched.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate")
sys.path.insert(0, str(ROOT / "src"))
from bdclimate import inference as I  # noqa: E402

OUT = ROOT / "results" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
BLOCK, NBOOT, SEED = 12, 2000, 20261201


def station_arrays(df, a, b):
    """Per-station paired errors, chronological."""
    pa = df[df.model == a].set_index(["split", "station_id", "date"])["y_pred"]
    pb = df[df.model == b].set_index(["split", "station_id", "date"])["y_pred"]
    yt = df[df.model == a].set_index(["split", "station_id", "date"])["y_true"]
    j = pa.index.intersection(pb.index)
    out = {}
    for split in sorted({i[0] for i in j}):
        per = {}
        for sid in sorted({i[1] for i in j if i[0] == split}):
            sub = sorted([i for i in j if i[0] == split and i[1] == sid], key=lambda t: t[2])
            per[sid] = (yt.loc[sub].to_numpy() - pa.loc[sub].to_numpy(),
                        yt.loc[sub].to_numpy() - pb.loc[sub].to_numpy())
        out[split] = per
    return out


def pooled(per):
    a = np.concatenate([v[0] for v in per.values()])
    b = np.concatenate([v[1] for v in per.values()])
    return float(np.sqrt(np.mean(a ** 2)) - np.sqrt(np.mean(b ** 2)))


def station_mean(per):
    vals = [float(np.sqrt(np.mean(v[0] ** 2)) - np.sqrt(np.mean(v[1] ** 2))) for v in per.values()]
    return float(np.mean(vals))


def boot_station_mean(per, rng):
    sites = list(per)
    out = np.empty(NBOOT)
    for k in range(NBOOT):
        pick = rng.choice(len(sites), size=len(sites), replace=True)
        vals = []
        for j in pick:
            ea, eb = per[sites[j]]
            idx = I.moving_block_idx(len(ea), BLOCK, rng)
            vals.append(np.sqrt(np.mean(ea[idx] ** 2)) - np.sqrt(np.mean(eb[idx] ** 2)))
        out[k] = float(np.mean(vals))
    return out


rows = []
for target in ("rh", "tmean"):
    df = I.load_pairs(ROOT, target)
    for a, b in (("sarima", "climatology"), ("cnn_lstm", "sarima")):
        if a not in set(df.model) or b not in set(df.model):
            continue
        for split, per in station_arrays(df, a, b).items():
            rng = np.random.default_rng(SEED)
            dp, ds = pooled(per), station_mean(per)
            bt = boot_station_mean(per, rng)
            lo, hi = np.percentile(bt, [2.5, 97.5])
            rows.append({"target": target, "model": a, "reference": b, "split": split,
                         "pooled_delta": round(dp, 3), "station_mean_delta": round(ds, 3),
                         "boot_mean": round(float(bt.mean()), 3),
                         "boot_median": round(float(np.median(bt)), 3),
                         "boot_sd": round(float(bt.std()), 3),
                         "ci_lo": round(float(lo), 3), "ci_hi": round(float(hi), 3),
                         "ci_contains_estimate": bool(lo <= ds <= hi),
                         "ci_excludes_zero": bool(lo * hi > 0),
                         "abs_bias": round(abs(float(bt.mean()) - ds), 3)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "alternative_station_mean_bootstrap.csv", index=False)

old = pd.read_csv(ROOT / "results" / "metrics" / "e6_clustered_bootstrap.csv")
m = res.merge(old[["target", "model", "reference", "split", "diff", "ci_lo", "ci_hi",
                   "ci_excludes_zero"]], on=["target", "model", "reference", "split"],
              suffixes=("_alt", "_old"))
m["conclusion_change"] = m.ci_excludes_zero_alt != m.ci_excludes_zero_old
m.to_csv(OUT / "alternative_estimand_comparison.csv", index=False)

print(res.to_string(index=False))
print("\ncells:", len(res))
print("alt intervals containing estimate:", int(res.ci_contains_estimate.sum()), "/", len(res))
print("alt intervals excluding zero:", int(res.ci_excludes_zero.sum()), "/", len(res))
print("conclusion changes vs official:", int(m.conclusion_change.sum()))
print("changed cells:", m.loc[m.conclusion_change, ["target", "model", "split"]].to_dict("records"))
print("max abs bias:", float(res.abs_bias.max()))
