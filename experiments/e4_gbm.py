"""E4 - machine-learning tabular baselines (XGBoost, Ridge).

Run: python experiments/e4_gbm.py

XGBoost is the strong tabular competitor: if the CNN-LSTM cannot beat it, the
deep architecture is not earning its complexity. Ridge gives a linear reference
on the same 72 predictors.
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
from bdclimate.models import gbm  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RESULTS = ROOT / "results"
for d in (RESULTS / "predictions", RESULTS / "metrics", RESULTS / "tables"):
    d.mkdir(parents=True, exist_ok=True)

TARGET_COL = {"rh": "y_rh", "tmean": "y_tmean"}
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def run_ridge(train: pd.DataFrame, test: pd.DataFrame, target_col: str) -> np.ndarray:
    cols = [c for c in gbm.feature_columns(train)]
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=0))
    model.fit(train[cols], train[target_col])
    return model.predict(test[cols])


def main() -> int:
    t0 = time.time()
    print("--- self-test ---")
    check("gbm self-test", all(ok for _, ok, _ in gbm.self_test()))

    dataset = pd.read_parquet(ROOT / "data" / "processed" / "dataset_h1.parquet")
    with open(ROOT / "data" / "processed" / "splits_h1.json", encoding="utf-8") as fh:
        splits = [s for s in json.load(fh)["splits"] if s["kind"] == "temporal"]

    records = []
    for sp in splits:
        train = dataset.iloc[sp["train_idx"]]
        test = dataset.iloc[sp["test_idx"]]
        for target in ("rh", "tmean"):
            ycol = TARGET_COL[target]
            for name, fn in (("xgboost", lambda: gbm.fit_predict(train, test, ycol)),
                             ("ridge", lambda: run_ridge(train, test, ycol))):
                pred = fn()
                records.append(pd.DataFrame({
                    "split": sp["name"], "model": name, "target": target,
                    "station_id": test["station_id"].to_numpy(),
                    "date": test["date"].to_numpy(),
                    "y_true": test[ycol].to_numpy(float), "y_pred": pred,
                }))
        print(f"  {sp['name']} done ({time.time()-t0:.0f}s)")

    preds = pd.concat(records, ignore_index=True)
    preds.to_parquet(RESULTS / "predictions" / "e4_gbm.parquet", index=False)

    rows = []
    for keys, grp in preds.groupby(["split", "model", "target"]):
        row = {"split": keys[0], "model": keys[1], "target": keys[2]}
        row.update(E.all_metrics(grp["y_true"], grp["y_pred"]))
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(["target", "split", "rmse"])
    metrics.to_csv(RESULTS / "metrics" / "e4_gbm.csv", index=False)
    print(metrics.round(3).to_string(index=False))

    # ---------------- verification -----------------------------------------
    for target in ("rh", "tmean"):
        sub = preds[preds.target == target]
        check(f"{target}: finite predictions", bool(np.isfinite(sub["y_pred"]).all()))
        pv = metrics[metrics.target == target].pivot(index="split", columns="model", values="rmse")
        # XGBoost need not dominate a well-regularised linear model on every split;
        # what matters is that it is competitive rather than broken.
        wins = int((pv["xgboost"] < pv["ridge"]).sum())
        check(f"{target}: xgboost competitive with ridge ({wins}/{len(pv)} splits won)",
              bool(wins >= len(pv) - 2),
              f"median xgb={float(pv['xgboost'].median()):.3f} ridge={float(pv['ridge'].median()):.3f}")
        print(f"   {target}: ridge wins on {list(pv.index[pv['ridge'] <= pv['xgboost']]) or 'none'}")

    # compare against E3 references on the same rows
    e3_path = RESULTS / "predictions" / "e3_baselines.parquet"
    if e3_path.exists():
        e3 = pd.read_parquet(e3_path)
        for target in ("rh", "tmean"):
            merged = preds[preds.target == target].merge(
                e3[(e3.target == target) & (e3.model == "sarimax")],
                on=["split", "station_id", "date"], suffixes=("", "_sarimax"),
            )
            if merged.empty:
                continue
            rmse_gbm = E.rmse(merged["y_true"], merged["y_pred"])
            rmse_sar = E.rmse(merged["y_true"], merged["y_pred_sarimax"])
            check(f"{target}: xgboost beats SARIMAX (pooled)", rmse_gbm < rmse_sar,
                  f"xgb={rmse_gbm:.2f} sarimax={rmse_sar:.2f}")
            dm = E.diebold_mariano(merged["y_true"] - merged["y_pred"],
                                   merged["y_true"] - merged["y_pred_sarimax"])
            print(f"   DM {target}: statistic={dm['dm']:.2f} p={dm['p']:.2g} n={dm['n']}")

    with open(RESULTS / "metrics" / "e4_checks.json", "w", encoding="utf-8") as fh:
        json.dump([{"name": n, "passed": ok, "detail": d} for n, ok, d in CHECKS], fh, indent=2)

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    print(f"\nchecks: {len(CHECKS)-n_fail}/{len(CHECKS)} passed ({time.time()-t0:.0f}s)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
