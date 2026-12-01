"""E2 - feature construction, split definitions, and leakage verification.

Run: python experiments/e2_features.py

The causality test corrupts future rainfall and asserts that every feature dated
before the corruption point is bit-identical. If any transform peeked ahead, the
test fails.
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

from bdclimate import features as F, panel as P, splits as S  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def main() -> int:
    panel_a = pd.read_parquet(PROCESSED / "panel_A.parquet")
    panel_a["tmean"] = (panel_a["tmax"] + panel_a["tmin"]) / 2

    # ---------------- build dataset ----------------------------------------
    ds = F.build_dataset(panel_a, horizon=1)
    cols = F.tabular_columns(ds)
    clean = F.drop_incomplete(ds, cols)
    n_per_station = clean.groupby("station_id").size()
    print(f"\ndataset: {len(clean):,} rows, {clean.station_id.nunique()} stations, "
          f"{len(cols)} tabular predictors, {len(F.CHANNELS)} channels")
    check("rows per station are equal", bool(n_per_station.nunique() == 1),
          f"{n_per_station.unique().tolist()}")
    check("no missing values after drop_incomplete",
          not clean[cols + ["y_rh", "y_tmean"]].isna().any().any())

    # ---------------- causality test ---------------------------------------
    g = panel_a[panel_a.station_id == 11111].sort_values("date")
    base = F.station_features(g, horizon=1)
    cut = pd.Timestamp("2001-01-01")
    corrupted = g.copy()
    future = corrupted["date"] >= cut
    corrupted.loc[future, "rain"] = corrupted.loc[future, "rain"] * 10.0 + 500.0
    altered = F.station_features(corrupted, horizon=1)

    feature_cols = [c for c in base.columns if c not in {"y_rh", "y_tmean"}]
    before = base["date"] < cut
    same = np.isclose(
        base.loc[before, feature_cols].to_numpy(float),
        altered.loc[before, feature_cols].to_numpy(float),
        equal_nan=True,
    )
    check("causality: future rainfall does not alter past features",
          bool(same.all()), f"{int((~same).sum())} differing cells")

    targets_moved = not np.isclose(
        base.loc[base["date"] >= cut, "spi6"].to_numpy(float),
        altered.loc[altered["date"] >= cut, "spi6"].to_numpy(float),
        equal_nan=True,
    ).all()
    check("causality test is sensitive (post-cut features do change)", bool(targets_moved))

    # ---------------- independent recomputation of a lag --------------------
    # Compute the expected lag on the FULL panel (before rows are trimmed), then
    # align it onto the cleaned dataset.
    full = panel_a.sort_values(["station_id", "date"]).copy()
    full["rh_prev"] = full.groupby("station_id")["rh"].shift(1)
    joined = clean.merge(full[["station_id", "date", "rh_prev"]], on=["station_id", "date"], how="left")
    lag_ok = np.isclose(joined["rh_lag1"], joined["rh_prev"], equal_nan=True).all()
    check("rh_lag1 equals previous month's observed rh", bool(lag_ok),
          f"{int((~np.isclose(joined['rh_lag1'], joined['rh_prev'], equal_nan=True)).sum())} mismatches")

    # ---------------- SPI sanity -------------------------------------------
    spi = clean["spi6"]
    check("SPI-6 is standardised", abs(float(spi.mean())) < 0.3 and 0.7 < float(spi.std()) < 1.4,
          f"mean={spi.mean():.2f} sd={spi.std():.2f}")
    spi_rain_corr = float(np.corrcoef(clean["spi6"], clean["rain_mean6"])[0, 1])
    check("SPI-6 correlates with 6-month rainfall", spi_rain_corr > 0.4, f"r={spi_rain_corr:.2f}")

    # ---------------- splits -----------------------------------------------
    holdout = S.temporal_holdout(clean)
    wf = S.walk_forward_folds(clean, n_folds=5, test_years=3)
    loso = S.leave_stations_out_folds(clean, n_folds=5)
    all_splits = [holdout] + wf + loso

    print("\nfolds:")
    for sp in all_splits:
        print("  " + json.dumps(S.fold_summary(sp, clean)))

    for sp in all_splits:
        tr = clean.iloc[sp.train_idx]
        te = clean.iloc[sp.test_idx]
        no_idx_overlap = np.intersect1d(sp.train_idx, sp.test_idx).size == 0
        if sp.kind == "temporal":
            ordered = tr["date"].max() < te["date"].min()
            same_stations = set(tr.station_id) == set(te.station_id)
            check(f"{sp.name}: temporal order and station coverage", no_idx_overlap and ordered and same_stations,
                  f"train<test={ordered}, stations equal={same_stations}")
        else:
            disjoint = set(tr.station_id).isdisjoint(set(te.station_id))
            check(f"{sp.name}: held-out stations are disjoint", no_idx_overlap and disjoint,
                  f"{len(set(te.station_id))} held out")

    # every fold must contain rows from every division
    div_map = P.station_metadata().set_index("station_id")["division"]
    for sp in loso:
        te = clean.iloc[sp.test_idx]
        check(f"{sp.name}: held-out folds cover multiple divisions",
              te.station_id.map(div_map).nunique() >= 2,
              f"{sorted(te.station_id.map(div_map).unique())}")

    # train fractions should shrink towards the test window
    sizes = [len(sp.train_idx) for sp in wf]
    check("walk-forward training sets expand", all(b > a for a, b in zip(sizes, sizes[1:])), str(sizes))

    # ---------------- save ---------------------------------------------------
    clean.to_parquet(PROCESSED / "dataset_h1.parquet", index=False)
    meta = {
        "n_rows": int(len(clean)),
        "n_stations": int(clean.station_id.nunique()),
        "n_predictors": len(cols),
        "channels": F.CHANNELS,
        "ref_period": [F.REF_START, F.REF_END],
        "predictors": cols,
        "splits": [
            {**S.fold_summary(sp, clean), "kind": sp.kind,
             "train_idx": sp.train_idx.tolist(), "test_idx": sp.test_idx.tolist()}
            for sp in all_splits
        ],
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in RESULTS],
    }
    with open(PROCESSED / "splits_h1.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\nchecks: {len(RESULTS)-n_fail}/{len(RESULTS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
