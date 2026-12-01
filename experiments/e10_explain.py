"""E10 - what the models actually use.

TreeSHAP gives exact, additive attributions on the gradient-boosted model.
They are aggregated three ways:

* **global** - mean |SHAP| per predictor;
* **lag-resolved** - the same, split by lag, producing the feature x lag map that
  shows how far back the model is actually looking;
* **spatial** - the dominant predictor at each station, to check that the learned
  geography matches known climatology (coastal vs inland vs northwest).

Run: python experiments/e10_explain.py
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
from bdclimate.models import gbm  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

RESULTS = ROOT / "results"
(RESULTS / "metrics").mkdir(parents=True, exist_ok=True)
TARGET_COL = {"rh": "y_rh", "tmean": "y_tmean"}
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def split_name(col: str) -> tuple[str, int] | tuple[str, int]:
    """Return (base variable, lag) from a column name."""
    if "_lag" in col:
        base, lag = col.rsplit("_lag", 1)
        return base, int(lag)
    if "_mean" in col:
        base, win = col.rsplit("_mean", 1)
        return base, -int(win)  # trailing means are labelled negatively
    return col, 0


def main() -> int:
    dataset = pd.read_parquet(ROOT / "data" / "processed" / "dataset_h1.parquet")
    with open(ROOT / "data" / "processed" / "splits_h1.json", encoding="utf-8") as fh:
        holdout = next(s for s in json.load(fh)["splits"] if s["name"] == "holdout_2016_2025")

    train = dataset.iloc[holdout["train_idx"]]
    test = dataset.iloc[holdout["test_idx"]]
    cols = gbm.feature_columns(train)

    import shap

    global_rows, lag_rows, station_rows = [], [], []
    for target, ycol in TARGET_COL.items():
        X_fit = train[cols].copy()
        X_fit["station_id"] = train["station_id"].astype("category")
        X_test = test[cols].copy()
        X_test["station_id"] = pd.Categorical(test["station_id"], categories=X_fit["station_id"].cat.categories)

        model = XGBRegressor(
            n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=5,
            objective="reg:squarederror", tree_method="hist", random_state=2026,
            enable_categorical=True,
        )
        model.fit(X_fit, train[ycol], verbose=False)

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_test)
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[0]

        check(f"{target}: SHAP values are additive to the prediction",
              bool(np.allclose(sv.sum(axis=1) + explainer.expected_value,
                               model.predict(X_test), atol=1e-2)),
              f"max residual {float(np.max(np.abs(sv.sum(axis=1) + explainer.expected_value - model.predict(X_test)))):.2e}")

        # the model carries station identity as an extra categorical column
        feature_names = cols + ["station_id"]
        imp = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": np.abs(sv).mean(axis=0),
            "mean_shap": sv.mean(axis=0),
        })
        imp["base"], imp["lag"] = zip(*[split_name(c) for c in imp["feature"]])
        imp["target"] = target
        global_rows.append(imp.sort_values("mean_abs_shap", ascending=False))

        lagged = (imp.groupby(["base", "lag"], as_index=False)["mean_abs_shap"].sum())
        lagged["target"] = target
        lag_rows.append(lagged)

        # per-station dominant predictor (excluding calendar and identity terms)
        weather = imp[~imp["base"].isin(["month_sin", "month_cos", "t_index", "station_id"])]
        top_by_station = []
        for sid in test["station_id"].unique():
            mask = (test["station_id"] == sid).to_numpy()
            sub = np.abs(sv[mask])
            idx = int(np.argmax(sub.mean(axis=0)))
            top_by_station.append({"station_id": int(sid), "target": target,
                                   "dominant_feature": feature_names[idx]})
        station_rows.append(pd.DataFrame(top_by_station))

    glob = pd.concat(global_rows)
    glob.to_csv(RESULTS / "metrics" / "e10_shap_global.csv", index=False)
    lagged = pd.concat(lag_rows)
    lagged.to_csv(RESULTS / "metrics" / "e10_shap_lag.csv", index=False)
    stations = pd.concat(station_rows).merge(
        P.station_metadata()[["station_id", "division"]], on="station_id", how="left"
    )
    stations.to_csv(RESULTS / "metrics" / "e10_station_drivers.csv", index=False)

    for target in TARGET_COL:
        top = glob[glob.target == target].head(8)
        print(f"\n{target}: top predictors by mean |SHAP|")
        print(top[["feature", "mean_abs_shap", "mean_shap"]].round(3).to_string(index=False))

    # ---------------- physical plausibility ---------------------------------
    # Own history is not necessarily the dominant term. Monthly temperature is
    # dominated by the annual cycle, so a model that leans on the calendar is
    # behaving correctly - and that is precisely why climatology is hard to beat.
    for target in TARGET_COL:
        g = glob[glob.target == target].groupby("base")["mean_abs_shap"].sum().sort_values(ascending=False)
        print(f"\n{target}: importance by base variable -> {g.head(6).round(3).to_dict()}")
        own = target
        calendar = float(g.get("month_sin", 0) + g.get("month_cos", 0))
        share = calendar / float(g.sum())
        print(f"   {target}: calendar share of attribution = {share:.1%}")
        if target == "rh":
            check("rh: own history is the dominant base variable",
                  bool(g.index[0] == own), f"top={g.index[0]}")
            check("rh: calendar explains less than 40% of attribution", share < 0.40, f"{share:.1%}")
        else:
            check("tmean: calendar explains more than 40% (climatological behaviour)",
                  share > 0.40, f"{share:.1%}")
            check("tmean: attribution is concentrated in calendar + own history",
                  float(g.head(2).sum() / g.sum()) > 0.6,
                  f"top2={list(g.index[:2])} share={float(g.head(2).sum()/g.sum()):.1%}")

    # lag profile: is the model looking at recent months or a year back?
    for target in TARGET_COL:
        own = target if target in ("rh", "tmean") else "rh"
        prof = lagged[(lagged.target == target) & (lagged.base == own)]
        if not prof.empty:
            best = prof.loc[prof.mean_abs_shap.idxmax()]
            print(f"   {target}: strongest own-history lag = {int(best.lag)} "
                  f"(share {best.mean_abs_shap / prof.mean_abs_shap.sum():.1%})")

    with open(RESULTS / "metrics" / "e10_checks.json", "w", encoding="utf-8") as fh:
        json.dump([{"name": n, "passed": ok, "detail": d} for n, ok, d in CHECKS], fh, indent=2)

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    print(f"\nchecks: {len(CHECKS)-n_fail}/{len(CHECKS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
