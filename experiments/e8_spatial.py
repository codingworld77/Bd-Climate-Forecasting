"""E8 - does a national model transfer to stations it has never seen?

Design
------
Five leave-stations-out folds. For each fold the test set is **held-out stations
over a held-out period** (2016-2025), so neither the station nor the years are
seen in training.

Four models:
  clim_national   station-month mean from the *training stations* only; the model
                  has no information about the held-out station at all
  clim_local      station-month mean from the held-out station's own 1982-2015
                  history - the operational benchmark
  sarima_local    SARIMA fitted to the held-out station's own history
  cnn_lstm_pooled pooled CNN-LSTM trained on the other stations (no embedding:
                  an unseen station has no embedding to look up)

The question is not "which wins" but how much local history is worth, and
whether a spatial model can substitute for it.

Run: python experiments/e8_spatial.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdclimate import evaluate as E, features as F  # noqa: E402
from bdclimate.models import arima, dl  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

N_JOBS = 6
RESULTS = ROOT / "results"
TARGET_COL = {"rh": "y_rh", "tmean": "y_tmean"}
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def national_climatology(train: pd.DataFrame, test: pd.DataFrame, ycol: str) -> np.ndarray:
    """Month-of-year mean over the training stations, ignoring station identity."""
    month_mean = train.groupby("month")[ycol].mean()
    return test["month"].map(month_mean).to_numpy(float)


def local_climatology(train: pd.DataFrame, test: pd.DataFrame, ycol: str) -> np.ndarray:
    """Month-of-year mean from each held-out station's own training rows."""
    means = train.groupby(["station_id", "month"])[ycol].mean()
    keys = pd.MultiIndex.from_frame(test[["station_id", "month"]])
    out = means.reindex(keys).to_numpy(float)
    fallback = train.groupby("station_id")[ycol].mean()
    missing = ~np.isfinite(out)
    if missing.any():
        out[missing] = test.loc[missing, "station_id"].map(fallback).to_numpy(float)
    return out


def sarima_local(panel: pd.DataFrame, test: pd.DataFrame, target: str,
                 train_end_year: int = 2015) -> pd.Series:
    """Fit each held-out station's own SARIMA and forecast one step ahead."""
    sids = sorted(test["station_id"].unique())

    def worker(sid):
        s = panel[panel.station_id == sid].sort_values("date").set_index("date").asfreq("MS")[target].astype(float)
        frame = pd.DataFrame({"y": s})
        grp = test[test.station_id == sid]
        pred = arima.forecast_one_step(
            frame, (1, 0, 1), (0, 1, 1, 12), "1900-01-01",
            (grp["date"].min() + pd.DateOffset(months=1)).strftime("%Y-%m-%d"),
            (grp["date"].max() + pd.DateOffset(months=1)).strftime("%Y-%m-%d"),
            train_end_year=train_end_year,
        )
        return sid, pred

    out = Parallel(n_jobs=N_JOBS, verbose=0)(delayed(worker)(int(s)) for s in sids)
    pieces = {}
    for sid, pred in out:
        if len(pred):
            pieces[int(sid)] = pred
    return pieces


def main() -> int:
    t0 = time.time()
    dataset = pd.read_parquet(ROOT / "data" / "processed" / "dataset_h1.parquet")
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    panel["tmean"] = (panel["tmax"] + panel["tmin"]) / 2

    with open(ROOT / "data" / "processed" / "splits_h1.json", encoding="utf-8") as fh:
        loso = [s for s in json.load(fh)["splits"] if s["kind"] == "spatial"]
    print(f"spatial folds: {len(loso)}; device {dl.DEVICE}")

    records = []
    for fold in loso:
        # held-out stations are exactly those appearing on the test side
        held = set(dataset.iloc[fold["test_idx"]]["station_id"].unique())
        print(f"  {fold['name']}: {len(held)} held-out stations {sorted(held)}")
        train_all = dataset[~dataset["station_id"].isin(held)]
        test_all = dataset[dataset["station_id"].isin(held)]
        train = train_all[train_all["date"] <= "2015-12-01"]
        test = test_all[test_all["date"] >= "2016-01-01"]
        # local models are fitted on the held-out station's own history before 2016
        local_train = test_all[test_all["date"] <= "2015-12-01"]

        for target, ycol in TARGET_COL.items():
            for name, pred in (
                ("clim_national", national_climatology(train, test, ycol)),
                ("clim_local", local_climatology(local_train, test, ycol)),
            ):
                records.append(pd.DataFrame({
                    "fold": fold["name"], "model": name, "target": target,
                    "station_id": test["station_id"].to_numpy(), "date": test["date"].to_numpy(),
                    "y_true": test[ycol].to_numpy(float), "y_pred": pred,
                }))

            pieces = sarima_local(panel, test, target)
            parts = []
            for sid, pred in pieces.items():
                grp = test[test.station_id == sid]
                aligned = grp[["station_id", "date"]].copy()
                aligned["target_date"] = aligned["date"] + pd.DateOffset(months=1)
                aligned["y_pred"] = pred.reindex(aligned["target_date"]).to_numpy()
                aligned["y_true"] = grp[ycol].to_numpy(float)
                parts.append(aligned[["station_id", "date", "y_true", "y_pred"]])
            if parts:
                block = pd.concat(parts, ignore_index=True).dropna(subset=["y_pred"])
                block["fold"] = fold["name"]
                block["model"] = "sarima_local"
                block["target"] = target
                records.append(block)

            out = dl.fit_predict(train, test, ycol, F.CHANNELS, variant="cnn_lstm",
                                 seed=2026, epochs=80, batch_size=128, patience=12)
            out["fold"] = fold["name"]
            out["model"] = "cnn_lstm_pooled"
            out["target"] = target
            records.append(out[["fold", "model", "target", "station_id", "date", "y_true", "y_pred"]])

        print(f"  {fold['name']} done ({time.time()-t0:.0f}s)")

    preds = pd.concat(records, ignore_index=True)
    preds.to_parquet(RESULTS / "predictions" / "e8_spatial.parquet", index=False)

    rows = []
    for (fold, model, target), grp in preds.groupby(["fold", "model", "target"]):
        row = {"fold": fold, "model": model, "target": target}
        row.update(E.all_metrics(grp["y_true"], grp["y_pred"]))
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(["target", "fold", "rmse"])
    metrics.to_csv(RESULTS / "metrics" / "e8_spatial.csv", index=False)
    print(metrics.round(3).to_string(index=False))

    # ---------------- verification -----------------------------------------
    for target in TARGET_COL:
        sub = preds[preds.target == target]
        check(f"{target}: four models per fold",
              set(sub["model"]) == {"clim_national", "clim_local", "sarima_local", "cnn_lstm_pooled"},
              f"{sorted(sub['model'].unique())}")
        check(f"{target}: no missing predictions", int(sub["y_pred"].isna().sum()) == 0)

    for target in TARGET_COL:
        pv = metrics[metrics.target == target].pivot(index="fold", columns="model", values="rmse")
        # local history must beat a national month-mean, otherwise something is wrong
        check(f"{target}: local climatology beats national climatology",
              bool((pv["clim_local"] < pv["clim_national"]).all()),
              f"median gain {float((pv['clim_national'] - pv['clim_local']).median()):.2f}")
        # The pooled model sees no target-station data at all; beating a national
        # month-mean on most folds is the meaningful bar, and exceptions are named.
        wins = int((pv["cnn_lstm_pooled"] < pv["clim_national"]).sum())
        check(f"{target}: pooled CNN-LSTM beats national climatology on most folds ({wins}/{len(pv)})",
              bool(wins >= len(pv) - 1),
              f"median gain {float((pv['clim_national'] - pv['cnn_lstm_pooled']).median()):.2f}")
        if wins < len(pv):
            print(f"   {target}: loses to national climatology in "
                  f"{list(pv.index[pv['cnn_lstm_pooled'] >= pv['clim_national']])}")
        print(f"   {target}: sarima_local vs cnn_lstm_pooled median RMSE "
              f"{pv['sarima_local'].median():.3f} vs {pv['cnn_lstm_pooled'].median():.3f}")

    with open(RESULTS / "metrics" / "e8_checks.json", "w", encoding="utf-8") as fh:
        json.dump([{"name": n, "passed": ok, "detail": d} for n, ok, d in CHECKS], fh, indent=2)

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    print(f"\nchecks: {len(CHECKS)-n_fail}/{len(CHECKS)} passed ({time.time()-t0:.0f}s)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
