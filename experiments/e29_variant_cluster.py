"""Variant B: cluster bootstrap of station-level RMSE differences WITHOUT within-station blocks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate")
sys.path.insert(0, str(ROOT / "src"))
from bdclimate import inference as I  # noqa: E402

OUT = ROOT / "results" / "diagnostics"
NBOOT, SEED = 2000, 20261201
rows = []

for target in ("rh", "tmean"):
    df = I.load_pairs(ROOT, target)
    for a, b in (("sarima", "climatology"), ("cnn_lstm", "sarima")):
        pa = df[df.model == a].set_index(["split", "station_id", "date"])["y_pred"]
        pb = df[df.model == b].set_index(["split", "station_id", "date"])["y_pred"]
        yt = df[df.model == a].set_index(["split", "station_id", "date"])["y_true"]
        j = pa.index.intersection(pb.index)
        for split in sorted({i[0] for i in j}):
            per = {}
            for sid in sorted({i[1] for i in j if i[0] == split}):
                sub = sorted([i for i in j if i[0] == split and i[1] == sid], key=lambda t: t[2])
                per[sid] = (yt.loc[sub].to_numpy() - pa.loc[sub].to_numpy(),
                            yt.loc[sub].to_numpy() - pb.loc[sub].to_numpy())
            vals = np.array([np.sqrt(np.mean(v[0] ** 2)) - np.sqrt(np.mean(v[1] ** 2))
                             for v in per.values()])
            est = float(vals.mean())
            rng = np.random.default_rng(SEED)
            idx = rng.integers(0, len(vals), size=(NBOOT, len(vals)))
            bt = vals[idx].mean(axis=1)
            lo, hi = np.percentile(bt, [2.5, 97.5])
            rows.append({"target": target, "model": a, "split": split,
                         "estimate": round(est, 3), "boot_mean": round(float(bt.mean()), 3),
                         "boot_sd": round(float(bt.std()), 3),
                         "ci_lo": round(float(lo), 3), "ci_hi": round(float(hi), 3),
                         "contains": bool(lo <= est <= hi),
                         "excludes_zero": bool(lo * hi > 0),
                         "bias": round(abs(float(bt.mean()) - est), 3)})

r = pd.DataFrame(rows)
r.to_csv(OUT / "variant_cluster_only_bootstrap.csv", index=False)
print(r.to_string(index=False))
print("\ncontains estimate:", int(r.contains.sum()), "/", len(r))
print("excludes zero:", int(r.excludes_zero.sum()), "/", len(r))
print("max bias:", float(r.bias.max()))
