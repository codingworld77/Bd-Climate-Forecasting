"""Reselect SARIMA orders *without* exogenous regressors.

The original selection grid included covariates; the covariate block degraded
out-of-sample error, so the reported baseline is a plain seasonal ARIMA and its
orders must be chosen under that specification. Writes
``results/tables/e3_sarima_orders.csv``.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdclimate.models import arima  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

RESULTS = ROOT / "results" / "tables"
RESULTS.mkdir(parents=True, exist_ok=True)


def main() -> int:
    t0 = time.time()
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    panel["tmean"] = (panel["tmax"] + panel["tmin"]) / 2

    frames = {}
    for target in ("rh", "tmean"):
        for sid, g in panel.groupby("station_id"):
            s = g.sort_values("date").set_index("date").asfreq("MS")[target].astype(float)
            frames[(int(sid), target)] = pd.DataFrame({"y": s})

    keys = list(frames)
    print(f"selecting orders for {len(keys)} station-target pairs (no exog)")
    selected = Parallel(n_jobs=7, verbose=0)(
        delayed(arima.select_order)(frames[k]) for k in keys
    )
    rows = [
        {"station_id": sid, "target": target,
         "order": str(res["order"]), "seasonal_order": str(res["seasonal_order"]), "aic": res["aic"]}
        for (sid, target), res in zip(keys, selected)
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e3_sarima_orders.csv", index=False)
    print(df.groupby(["target", "order"]).size().rename("stations").reset_index().to_string(index=False))
    print(f"done in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
