"""Independent cross-check of E1 trend estimates using a different estimator.

Compares the HAC monthly deseasonalised slope with a plain regression on annual
means for three stations. Methods differ (monthly vs annual, HAC vs OLS), so the
two should agree in sign and rough magnitude, not to the third decimal.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bdclimate import audit  # noqa: E402

pa = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
pa["tmean"] = (pa.tmax + pa.tmin) / 2

rows = []
for sid in (10208, 11111, 11921):
    g = pa[pa.station_id == sid].sort_values("date")
    assert len(g) == 540, f"station {sid} not in panel A (rows={len(g)})"
    monthly = audit.trend_per_decade(g["tmean"].to_numpy(), g["month"].to_numpy())["slope_per_decade"]
    annual = g.groupby("year")["tmean"].mean()
    x = annual.index.to_numpy(float)
    slope_annual = float(np.polyfit(x, annual.to_numpy(), 1)[0]) * 10
    rows.append({"station_id": sid, "monthly_hac": round(monthly, 3), "annual_ols": round(slope_annual, 3),
                 "diff": round(monthly - slope_annual, 3)})

df = pd.DataFrame(rows)
print(df.to_string(index=False))
ok = (np.sign(df.monthly_hac) == np.sign(df.annual_ols)).all() and (df["diff"].abs() < 0.08).all()
print(f"\nCROSS-CHECK {'PASS' if ok else 'FAIL'}: sign agreement and |difference| < 0.08 C/decade")

# Panel A integrity re-check
print(f"panel A rows: {len(pa)} (expected {22*540})")
print(f"stations: {pa.station_id.nunique()}  dates: {pa.date.min():%Y-%m} .. {pa.date.max():%Y-%m}")
