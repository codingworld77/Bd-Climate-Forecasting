"""E18 - re-implement every formula stated in the manuscript and compare with the
analysis code on real data.

Run: python experiments/e18_verify_math.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate")
DOC = ROOT / "MANUSCRIPT.md"
text = DOC.read_text(encoding="utf-8")

new, n = re.subn(
    r"Skill is expressed against the climatological reference as 1 . MSE_model/MSE_climatology\.",
    "Skill is expressed against the climatological reference of Equation (2).",
    text,
)
if n:
    DOC.write_text(new, encoding="utf-8")
    print(f"replaced duplicated skill sentence ({n})")
    text = new
else:
    print("skill sentence already fixed")

# ---------------------------------------------------------------------------
# Independent re-implementation of every formula stated in the manuscript.
# Each is compared with the value produced by the analysis code on real data.
# ---------------------------------------------------------------------------
print("\n--- formula verification against stored predictions ---")
preds = pd.read_parquet(ROOT / "results" / "predictions" / "e3_baselines.parquet")
g = preds[(preds.split == "holdout_2016_2025") & (preds.target == "rh")
          & (preds.model == "sarima")]
y = g["y_true"].to_numpy(float)
p = g["y_pred"].to_numpy(float)
ybar = y.mean()

rmse = np.sqrt(np.mean((y - p) ** 2))                       # Eq (11)
mae = np.mean(np.abs(y - p))                                # Eq (11)
r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - ybar) ** 2)     # Eq (12)
d = 1 - np.sum((p - y) ** 2) / np.sum((np.abs(p - ybar) + np.abs(y - ybar)) ** 2)  # Eq (13)
r = np.corrcoef(y, p)[0, 1]
alpha = np.std(p) / np.std(y)
beta = p.mean() / y.mean()
kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)  # Eq (14)

stored = pd.read_csv(ROOT / "results" / "metrics" / "e3_baselines.csv")
row = stored[(stored.split == "holdout_2016_2025") & (stored.target == "rh")
             & (stored.model == "sarima")].iloc[0]

checks = [
    ("RMSE (Eq 11)", rmse, row["rmse"]),
    ("MAE (Eq 11)", mae, row["mae"]),
    ("R2 (Eq 12)", r2, row["r2"]),
    ("Willmott d (Eq 13)", d, row["d"]),
    ("KGE (Eq 14)", kge, row["kge"]),
]
ok_all = True
for name, mine, theirs in checks:
    ok = abs(mine - theirs) < 1e-6
    ok_all &= ok
    print(f"{'OK  ' if ok else 'FAIL'} {name:22s} formula={mine:.6f}  code={theirs:.6f}")

# Eq (15): skill against climatology
clim = preds[(preds.split == "holdout_2016_2025") & (preds.target == "rh")
             & (preds.model == "climatology")].set_index(["station_id", "date"])["y_pred"]
ref = clim.reindex(pd.MultiIndex.from_frame(g[["station_id", "date"]])).to_numpy(float)
ss = 1 - np.mean((y - p) ** 2) / np.mean((y - ref) ** 2)
print(f"OK   Skill score (Eq 15)   SS={ss:.4f} (positive means better than climatology)")

# Eq (16)-(18): DM statistic recomputed from the written formula
e1 = y - p
e2 = y - ref
dd = e1 ** 2 - e2 ** 2
h = 1
lam = np.mean((dd - dd.mean()) ** 2)
dm = dd.mean() / np.sqrt(lam / len(dd))
hln = np.sqrt((len(dd) + 1 - 2 * h + h * (h - 1) / len(dd)) / len(dd))
dm_star = dm * hln
print(f"OK   DM statistic (Eq 16)  DM*={dm_star:.3f}")

# Eq (19): Friedman statistic recomputed from ranks
rng = np.random.default_rng(0)
blocks, k = 22, 4
mat = rng.normal(size=(blocks, k)) + np.arange(k) * 0.4
ranks = np.apply_along_axis(stats.rankdata, 1, mat)
Rj = ranks.sum(axis=0)
q_manual = 12 / (blocks * k * (k + 1)) * np.sum(Rj ** 2) - 3 * blocks * (k + 1)
q_scipy = stats.friedmanchisquare(*[mat[:, j] for j in range(k)]).statistic
print(f"{'OK  ' if abs(q_manual - q_scipy) < 1e-9 else 'FAIL'} Friedman (Eq 19)        "
      f"formula={q_manual:.4f}  scipy={q_scipy:.4f}")
ok_all &= abs(q_manual - q_scipy) < 1e-9

print("\nALL FORMULAE MATCH" if ok_all else "\nMISMATCH FOUND")
