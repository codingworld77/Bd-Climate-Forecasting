"""E9 - where the models fail: seasons, extremes, and anomalous years.

Reuses the stored predictions; no model is refitted.

Run: python experiments/e9_regimes.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdclimate import evaluate as E  # noqa: E402

RESULTS = ROOT / "results"
KEYS = ["split", "target", "station_id", "date"]
FOCUS = ["climatology", "sarima", "xgboost", "cnn_lstm"]
CHECKS: list[tuple[str, bool, str]] = []

#: El Nino years within the test periods (NOAA ONI, weak-to-strong episodes).
EL_NINO_YEARS = {2015, 2016, 2018, 2019, 2023, 2024}


def season_of(month: pd.Series) -> pd.Series:
    out = pd.Series("other", index=month.index, dtype=object)
    out[month.isin([6, 7, 8, 9])] = "monsoon"
    out[month.isin([11, 12, 1, 2, 3])] = "dry"
    out[month.isin([4, 5])] = "pre_monsoon"
    return out


def load() -> pd.DataFrame:
    parts = []
    for name in ("e3_baselines", "e4_gbm", "e5_dl"):
        df = pd.read_parquet(RESULTS / "predictions" / f"{name}.parquet")
        if "seed" in df.columns:
            df = (df.groupby(KEYS + ["model"], as_index=False)
                    .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
        parts.append(df[KEYS + ["model", "y_true", "y_pred"]])
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    df = load()

    def check(name: str, ok: bool, detail: str = "") -> None:
        CHECKS.append((name, bool(ok), detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))

    df = df[df.model.isin(FOCUS)].copy()
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["season"] = season_of(df["month"])

    check("all focus models present", set(df.model) == set(FOCUS), f"{sorted(df.model.unique())}")

    rows = []
    for (target, season), grp in df.groupby(["target", "season"]):
        row = {"target": target, "season": season, "n": len(grp) // len(FOCUS)}
        for model, g in grp.groupby("model"):
            row[f"rmse_{model}"] = E.rmse(g["y_true"], g["y_pred"])
        rows.append(row)
    seasonal = pd.DataFrame(rows)
    seasonal.to_csv(RESULTS / "metrics" / "e9_seasonal.csv", index=False)
    print("\nseasonal RMSE:\n", seasonal.round(3).to_string(index=False))

    # ---------------- extremes ---------------------------------------------
    ext_rows = []
    for target, grp in df.groupby("target"):
        for station, g in grp.groupby("station_id"):
            q_hi = g["y_true"].quantile(0.95)
            q_lo = g["y_true"].quantile(0.05)
            g = g.assign(
                regime=np.where(g["y_true"] >= q_hi, "top5",
                                np.where(g["y_true"] <= q_lo, "bottom5", "middle"))
            )
            ext_rows.append(g)
    ext = pd.concat(ext_rows, ignore_index=True)
    rows = []
    for (target, regime), grp in ext.groupby(["target", "regime"]):
        row = {"target": target, "regime": regime, "n": len(grp) // len(FOCUS)}
        for model, g in grp.groupby("model"):
            row[f"rmse_{model}"] = E.rmse(g["y_true"], g["y_pred"])
        rows.append(row)
    extremes = pd.DataFrame(rows)
    extremes.to_csv(RESULTS / "metrics" / "e9_extremes.csv", index=False)
    print("\nextreme-month RMSE:\n", extremes.round(3).to_string(index=False))

    # extremes should be harder than the middle of the distribution
    for target in ("rh", "tmean"):
        piv = extremes[extremes.target == target].set_index("regime")
        if {"top5", "middle"} <= set(piv.index):
            check(f"{target}: extremes are harder than the middle",
                  bool(piv.loc["top5", "rmse_sarima"] > piv.loc["middle", "rmse_sarima"]),
                  f"top5={piv.loc['top5', 'rmse_sarima']:.2f} middle={piv.loc['middle', 'rmse_sarima']:.2f}")

    # ---------------- El Nino years ----------------------------------------
    df["elnino"] = df["year"].isin(EL_NINO_YEARS)
    rows = []
    for (target, flag), grp in df.groupby(["target", "elnino"]):
        row = {"target": target, "el_nino": bool(flag), "n": len(grp) // len(FOCUS)}
        for model, g in grp.groupby("model"):
            row[f"rmse_{model}"] = E.rmse(g["y_true"], g["y_pred"])
        rows.append(row)
    enso = pd.DataFrame(rows)
    enso.to_csv(RESULTS / "metrics" / "e9_enso.csv", index=False)
    print("\nEl Nino vs other years:\n", enso.round(3).to_string(index=False))

    # ---------------- verdict ----------------------------------------------
    for target in ("rh", "tmean"):
        s = seasonal[seasonal.target == target].set_index("season")
        best = {season: min(("climatology", "sarima", "xgboost", "cnn_lstm"),
                            key=lambda m: s.loc[season, f"rmse_{m}"]) for season in s.index}
        print(f"\n{target}: best model by season -> {best}")
        check(f"{target}: sarima is best or second best in every season",
              all(s.loc[season, "rmse_sarima"] <= sorted(
                  s.loc[season, [f"rmse_{m}" for m in ("climatology", "sarima", "xgboost", "cnn_lstm")]]
              )[1] for season in s.index),
              f"seasons: {list(s.index)}")

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    with open(RESULTS / "metrics" / "e9_checks.txt", "w", encoding="utf-8") as fh:
        for n, ok, d in CHECKS:
            fh.write(f"{'PASS' if ok else 'FAIL'}\t{n}\t{d}\n")
    print(f"\nchecks: {len(CHECKS)-n_fail}/{len(CHECKS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
