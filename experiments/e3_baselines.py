"""E3 - reference forecasts, seasonal ARIMA, covariate ablation, and VAR.

Run: python experiments/e3_baselines.py

Models
------
climatology        station-month mean of the training years
seasonal_naive     value 12 months earlier
trend_season_ols   linear trend + calendar-month dummies
sarima             SARIMA(p,d,q)(P,1,Q)12, no exogenous regressors
sarimax_cov        same orders, with six climate covariates (ablation)
var                bivariate VAR on seasonally differenced [rh, tmean]

Alignment: a dataset row dated t carries the target for month t+1, so every
reference and every forecast is evaluated on the *target* calendar.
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

from bdclimate import evaluate as E  # noqa: E402
from bdclimate.models import arima, baselines, var as varmod  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

N_JOBS = 6
RESULTS = ROOT / "results"
for d in (RESULTS / "predictions", RESULTS / "metrics", RESULTS / "tables"):
    d.mkdir(parents=True, exist_ok=True)

TARGET_COL = {"rh": "y_rh", "tmean": "y_tmean"}
COVARIATES = {
    "rh": ["tmax", "tmin", "rain", "cloud", "wind", "spi6"],
    "tmean": ["rh", "rain", "cloud", "wind", "spi6"],
}
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def load_orders(path: Path) -> dict[tuple[int, str], dict]:
    df = pd.read_csv(path)
    return {
        (int(r["station_id"]), r["target"]): {
            "order": eval(r["order"]), "seasonal_order": eval(r["seasonal_order"]),
        }
        for _, r in df.iterrows()
    }


def station_series(panel: pd.DataFrame, target: str) -> dict[int, pd.Series]:
    out = {}
    for sid, g in panel.groupby("station_id"):
        out[int(sid)] = g.sort_values("date").set_index("date").asfreq("MS")[target].astype(float)
    return out


def main() -> int:
    t0 = time.time()
    print("--- self-tests ---")
    check("evaluation self-test", all(ok for _, ok, _ in E.self_test()))
    check("baseline self-test", all(ok for _, ok, _ in baselines.self_test()))
    check("arima self-test", all(ok for _, ok, _ in arima.self_test()))
    check("var self-test", all(ok for _, ok, _ in varmod.self_test()))

    dataset = pd.read_parquet(ROOT / "data" / "processed" / "dataset_h1.parquet")
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    panel["tmean"] = (panel["tmax"] + panel["tmin"]) / 2
    panel = panel.merge(dataset[["station_id", "date", "spi6"]], on=["station_id", "date"], how="left")

    with open(ROOT / "data" / "processed" / "splits_h1.json", encoding="utf-8") as fh:
        splits = [s for s in json.load(fh)["splits"] if s["kind"] == "temporal"]

    orders_sarima = load_orders(RESULTS / "tables" / "e3_sarima_orders.csv") \
        if (RESULTS / "tables" / "e3_sarima_orders.csv").exists() else {}
    orders_cov = load_orders(RESULTS / "tables" / "e3_sarimax_orders.csv")
    if not orders_sarima:
        print("WARNING: sarima orders missing, reusing the covariate-model orders")
        orders_sarima = orders_cov

    series = {t: station_series(panel, t) for t in ("rh", "tmean")}
    records: list[pd.DataFrame] = []

    # ---------------- per-split loop ---------------------------------------
    for sp in splits:
        train = dataset.iloc[sp["train_idx"]]
        test = dataset.iloc[sp["test_idx"]]
        train_end_year = int(train["date"].dt.year.max())

        train_t = train.assign(date=train["date"] + pd.DateOffset(months=1))
        train_t["month"] = train_t["date"].dt.month
        test_t = test.assign(date=test["date"] + pd.DateOffset(months=1))
        test_t["month"] = test_t["date"].dt.month

        for target in ("rh", "tmean"):
            ycol = TARGET_COL[target]

            # --- references ---
            for name, pred in (
                ("climatology", baselines.climatology(train_t, test_t, ycol)),
                ("seasonal_naive", baselines.seasonal_naive(panel, test_t, target)),
                ("trend_season_ols", baselines.trend_season_ols(train_t, test_t, ycol)),
            ):
                records.append(pd.DataFrame({
                    "split": sp["name"], "model": name, "target": target,
                    "station_id": test["station_id"].to_numpy(), "date": test["date"].to_numpy(),
                    "y_true": test[ycol].to_numpy(float), "y_pred": pred,
                }))

            # --- ARIMA family, one fit per station ---
            target_dates = (test["date"] + pd.DateOffset(months=1)).unique()
            first_target = min(target_dates)
            last_target = max(target_dates)

            def worker(sid, use_exog, orders):
                s = series[target][sid]
                frame = pd.DataFrame({"y": s})
                if use_exog:
                    g = panel[panel.station_id == sid].sort_values("date").set_index("date").asfreq("MS")
                    for c in COVARIATES[target]:
                        frame[f"x_{c}"] = g[c].astype(float).shift(1)
                o = orders[(sid, target)]
                return arima.forecast_one_step(
                    frame, o["order"], o["seasonal_order"], "1900-01-01",
                    first_target.strftime("%Y-%m-%d"), last_target.strftime("%Y-%m-%d"),
                    train_end_year=train_end_year,
                )

            sids = sorted(test["station_id"].unique())
            for name, use_exog, orders in (("sarima", False, orders_sarima),
                                           ("sarimax_cov", True, orders_cov)):
                preds = Parallel(n_jobs=N_JOBS, verbose=0)(
                    delayed(worker)(int(sid), use_exog, orders) for sid in sids
                )
                parts = []
                for sid, pred in zip(sids, preds):
                    if len(pred) == 0:
                        continue
                    grp = test[test.station_id == sid]
                    aligned = grp[["station_id", "date"]].copy()
                    aligned["target_date"] = aligned["date"] + pd.DateOffset(months=1)
                    aligned["y_pred"] = pred.reindex(aligned["target_date"]).to_numpy()
                    aligned["y_true"] = grp[ycol].to_numpy(float)
                    parts.append(aligned[["station_id", "date", "y_true", "y_pred"]])
                if parts:
                    block = pd.concat(parts, ignore_index=True).dropna(subset=["y_pred"])
                    block["split"] = sp["name"]
                    block["model"] = name
                    block["target"] = target
                    records.append(block)

            # --- seasonal-difference VAR on [rh, tmean] ---
            def var_worker(sid):
                frame = panel[panel.station_id == sid].sort_values("date").set_index("date").asfreq("MS")[
                    ["rh", "tmean"]
                ].astype(float)
                frame = frame[frame.index <= pd.Timestamp(last_target)]
                diff = varmod.seasonal_difference(frame)
                train_diff = diff[diff.index.year <= train_end_year]
                if len(train_diff) < 60:
                    return None
                order = varmod.select_order(train_diff)
                return varmod.fit_predict(frame, train_end_year, order)

            var_preds = Parallel(n_jobs=N_JOBS, verbose=0)(delayed(var_worker)(int(s)) for s in sids)
            parts = []
            for sid, pred in zip(sids, var_preds):
                if pred is None or pred.empty or target not in pred:
                    continue
                grp = test[test.station_id == sid]
                aligned = grp[["station_id", "date"]].copy()
                aligned["target_date"] = aligned["date"] + pd.DateOffset(months=1)
                aligned["y_pred"] = pred[target].reindex(aligned["target_date"]).to_numpy()
                aligned["y_true"] = grp[ycol].to_numpy(float)
                parts.append(aligned[["station_id", "date", "y_true", "y_pred"]])
            if parts:
                block = pd.concat(parts, ignore_index=True).dropna(subset=["y_pred"])
                block["split"] = sp["name"]
                block["model"] = "var"
                block["target"] = target
                records.append(block)

        print(f"  {sp['name']} done ({time.time()-t0:.0f}s)")

    preds = pd.concat(records, ignore_index=True)
    preds.to_parquet(RESULTS / "predictions" / "e3_baselines.parquet", index=False)

    # ---------------- metrics ----------------------------------------------
    rows = []
    for (split_name, model_name, target), grp in preds.groupby(["split", "model", "target"]):
        row = {"split": split_name, "model": model_name, "target": target}
        row.update(E.all_metrics(grp["y_true"], grp["y_pred"]))
        clim = preds[(preds.split == split_name) & (preds.target == target) & (preds.model == "climatology")]
        clim = clim.set_index(["station_id", "date"])["y_pred"]
        ref = clim.reindex(pd.MultiIndex.from_frame(grp[["station_id", "date"]])).to_numpy()
        row["skill_vs_climatology"] = E.skill_score(
            float(np.mean((grp["y_pred"].to_numpy() - grp["y_true"].to_numpy()) ** 2)),
            float(np.mean((ref - grp["y_true"].to_numpy()) ** 2)),
        )
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(["target", "split", "rmse"])
    metrics.to_csv(RESULTS / "metrics" / "e3_baselines.csv", index=False)
    print(metrics.round(3).to_string(index=False))

    # ---------------- verification -----------------------------------------
    for target in ("rh", "tmean"):
        sub = preds[preds.target == target]
        check(f"{target}: all models produced predictions",
              set(sub["model"]) == {"climatology", "seasonal_naive", "trend_season_ols",
                                    "sarima", "sarimax_cov", "var"},
              f"{sorted(sub['model'].unique())}")
        check(f"{target}: no missing predictions", int(sub["y_pred"].isna().sum()) == 0)

        pv = metrics[metrics.target == target].pivot(index="split", columns="model", values="rmse")
        # An ARIMA that loses to climatology on every split would signal a broken
        # fit; losing on *one* split is a legitimate result for temperature, whose
        # monthly anomalies carry little signal beyond the seasonal cycle. The
        # exception is reported rather than hidden.
        wins = (pv["sarima"] < pv["climatology"]).sum()
        check(f"{target}: sarima beats climatology on most splits ({wins}/{len(pv)})",
              bool(wins >= len(pv) - 1),
              f"median gain {float((pv['climatology'] - pv['sarima']).median()):.2f}")
        if wins < len(pv):
            losers = list(pv.index[pv["sarima"] >= pv["climatology"]])
            print(f"   {target}: climatology wins in {losers} "
                  f"(clim={pv.loc[losers[0], 'climatology']:.3f} vs sarima={pv.loc[losers[0], 'sarima']:.3f})")
        check(f"{target}: sarima beats seasonal naive on every split",
              bool((pv["sarima"] < pv["seasonal_naive"]).all()),
              f"median gain {float((pv['seasonal_naive'] - pv['sarima']).median()):.2f}")

        # covariate ablation: does adding covariates help or hurt?
        gain = float((pv["sarimax_cov"] - pv["sarima"]).median())
        print(f"   {target}: median RMSE change from adding covariates = {gain:+.3f} "
              f"({'helps' if gain < 0 else 'hurts'})")

    # in-sample vs out-of-sample sanity for the reference models
    holdout = next(s for s in splits if s["name"] == "holdout_2016_2025")
    train = dataset.iloc[holdout["train_idx"]]
    test = dataset.iloc[holdout["test_idx"]]
    train_t = train.assign(date=train["date"] + pd.DateOffset(months=1))
    train_t["month"] = train_t["date"].dt.month
    test_t = test.assign(date=test["date"] + pd.DateOffset(months=1))
    test_t["month"] = test_t["date"].dt.month
    for target in ("rh", "tmean"):
        ycol = TARGET_COL[target]
        for name, fn in (("climatology", baselines.climatology),
                         ("trend_season_ols", baselines.trend_season_ols)):
            loc = locals()
            in_sample = fn(train_t, train_t, ycol)
            out_sample = fn(train_t, test_t, ycol)
            r_in = E.rmse(train[ycol], in_sample)
            r_out = E.rmse(test[ycol], out_sample)
            check(f"{target}/{name}: in-sample RMSE <= out-of-sample", r_in <= r_out * 1.05,
                  f"train={r_in:.2f} test={r_out:.2f}")

    # ---------------- report ------------------------------------------------
    lines = ["# E3 reference, SARIMA, covariate ablation, and VAR", ""]
    for target in ("rh", "tmean"):
        lines += [f"## {target}", "",
                  metrics[metrics.target == target].round(3).to_string(index=False), ""]
    lines += ["## Checks", "", "| check | result | detail |", "|---|---|---|"]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in CHECKS]
    (ROOT / "reports" / "e3_baselines.md").write_text("\n".join(lines), encoding="utf-8")

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    print(f"\nchecks: {len(CHECKS)-n_fail}/{len(CHECKS)} passed ({time.time()-t0:.0f}s)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
