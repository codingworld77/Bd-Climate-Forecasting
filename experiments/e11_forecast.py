"""E11 - forecasts to 2035 with prediction intervals.

The best-performing model (per-station SARIMA) is refitted on the full 1982-2025
record and extrapolated 120 months. Intervals come from the state-space forecast
variance at the 90 % level.

This is a *persistence* forecast: it assumes the fitted structure and the recent
level continue. It is not a climate-change projection and must not be read as one.

Run: python experiments/e11_forecast.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdclimate import panel as P  # noqa: E402
from bdclimate.models import arima  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402

RESULTS = ROOT / "results"
HORIZON = 120          # 2026-01 .. 2035-12
ALPHA = 0.10           # 90 % intervals
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def load_orders(target: str) -> dict[int, dict]:
    path = RESULTS / "tables" / "e3_sarima_orders.csv"
    df = pd.read_csv(path)
    df = df[df.target == target]
    return {int(r["station_id"]): {"order": eval(r["order"]), "seasonal_order": eval(r["seasonal_order"])}
            for _, r in df.iterrows()}


def main() -> int:
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    panel["tmean"] = (panel["tmax"] + panel["tmin"]) / 2
    meta = P.station_metadata()

    rows = []
    skipped = []
    for target in ("rh", "tmean"):
        orders = load_orders(target)
        for sid, g in panel.groupby("station_id"):
            sid = int(sid)
            if sid not in orders:
                skipped.append((sid, target, "no order"))
                continue
            s = g.sort_values("date").set_index("date").asfreq("MS")[target].astype(float)
            try:
                model = SARIMAX(s, order=orders[sid]["order"],
                                seasonal_order=orders[sid]["seasonal_order"],
                                trend="c", enforce_stationarity=False,
                                enforce_invertibility=False)
                res = model.fit(disp=False, maxiter=120)
                fc = res.get_forecast(steps=HORIZON)
                mean = np.asarray(fc.predicted_mean, dtype=float)
                ci = np.asarray(fc.conf_int(alpha=ALPHA), dtype=float)
            except Exception as exc:
                skipped.append((sid, target, str(exc)[:40]))
                continue
            future = pd.date_range(s.index[-1] + pd.DateOffset(months=1), periods=HORIZON, freq="MS")
            rows.append(pd.DataFrame({
                "station_id": sid, "target": target, "date": future,
                "mean": mean, "lower": ci[:, 0], "upper": ci[:, 1],
            }))
        print(f"  {target}: {sum(1 for r in rows if r.target.iloc[0] == target)} series forecast")

    fc = pd.concat(rows, ignore_index=True)
    fc = fc.merge(meta[["station_id", "division"]], on="station_id", how="left")
    fc.to_csv(RESULTS / "metrics" / "e11_forecasts_2026_2035.csv", index=False)
    print(f"forecasts: {len(fc):,} rows, {fc.station_id.nunique()} stations, "
          f"{fc.date.min():%Y-%m}..{fc.date.max():%Y-%m}")
    if skipped:
        print(f"skipped {len(skipped)}: {skipped[:5]}")

    # ---------------- verification -----------------------------------------
    check("interval ordering lower <= mean <= upper",
          bool((fc.lower <= fc["mean"]).all() and (fc["mean"] <= fc.upper).all()))
    check("all stations forecast for both targets",
          bool(fc.groupby("target").station_id.nunique().eq(22).all()),
          str(fc.groupby("target").station_id.nunique().to_dict()))

    # interval width must grow with horizon
    width = (fc.upper - fc.lower)
    fc["horizon"] = fc.groupby(["station_id", "target"]).cumcount() + 1
    corr = fc.groupby(["station_id", "target"]).apply(
        lambda d: np.corrcoef(d["horizon"], (d.upper - d.lower))[0, 1], include_groups=False
    )
    check("interval width grows with horizon", float(np.nanmean(corr)) > 0.8,
          f"mean correlation {float(np.nanmean(corr)):.2f}")

    # the seasonal cycle must survive ten years out
    fc["month"] = fc["date"].dt.month
    clim = panel.groupby(["station_id", "month"])[["rh", "tmean"]]
    for target in ("rh", "tmean"):
        sub = fc[fc.target == target]
        got = sub.groupby("month")["mean"].mean()
        base = panel.groupby("month")[target].mean()
        r = float(np.corrcoef(got.reindex(base.index), base)[0, 1])
        check(f"{target}: forecast annual cycle matches observed climatology (r > 0.9)", r > 0.9, f"r={r:.3f}")

    # sanity: 2026 levels should sit near the recent decade's range
    for target in ("rh", "tmean"):
        recent = panel[panel.year >= 2016][target]
        early = fc[(fc.target == target) & (fc.date.dt.year <= 2027)]["mean"]
        check(f"{target}: 2026-27 forecast inside recent observed range",
              bool(early.between(recent.min() - 5, recent.max() + 5).all()),
              f"forecast [{early.min():.1f},{early.max():.1f}] vs observed [{recent.min():.1f},{recent.max():.1f}]")

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    with open(RESULTS / "metrics" / "e11_checks.json", "w", encoding="utf-8") as fh:
        json.dump([{"name": n, "passed": ok, "detail": d} for n, ok, d in CHECKS], fh, indent=2)
    print(f"\nchecks: {len(CHECKS)-n_fail}/{len(CHECKS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
