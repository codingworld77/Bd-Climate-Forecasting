"""E7 - tuning, ablation, and window sensitivity for the sequence models.

Phases
------
tune    select hyperparameters on an inner validation window (2014-2015) carved
        from the training years only; the test period is never touched
final   evaluate the selected configuration on all six splits, two seeds
ablate  drop predictor blocks on the holdout to see what the network uses

Run: python experiments/e7_dl_ablation.py --phase all
"""
from __future__ import annotations

import argparse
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
from bdclimate.models import dl  # noqa: E402

RESULTS = ROOT / "results"
for d in (RESULTS / "predictions", RESULTS / "metrics", RESULTS / "tables"):
    d.mkdir(parents=True, exist_ok=True)

TARGET_COL = {"rh": "y_rh", "tmean": "y_tmean"}

CONFIGS = {
    "C1_base": dict(filters=64, units=64, dropout=0.1, window=12),
    "C2_small": dict(filters=32, units=32, dropout=0.1, window=12),
    "C3_wide_drop": dict(filters=128, units=64, dropout=0.3, window=12),
    "C4_deep": dict(filters=64, units=128, dropout=0.1, window=12),
    "C5_long_win": dict(filters=64, units=64, dropout=0.3, window=24),
    "C6_big_long": dict(filters=128, units=128, dropout=0.3, window=24),
}

ABLATIONS = {
    "full": F.CHANNELS,
    "no_spi": [c for c in F.CHANNELS if not c.startswith("spi")],
    "no_cloud_wind": [c for c in F.CHANNELS if c not in ("cloud", "wind")],
    "target_history_only": ["rh", "tmax", "tmin", "month_sin", "month_cos"],
}


def load_splits() -> list[dict]:
    with open(ROOT / "data" / "processed" / "splits_h1.json", encoding="utf-8") as fh:
        return [s for s in json.load(fh)["splits"] if s["kind"] == "temporal"]


def phase_tune(dataset: pd.DataFrame, holdout: dict) -> pd.DataFrame:
    """Inner validation: train 1982-2013, validate 2014-2015."""
    train_all = dataset.iloc[holdout["train_idx"]]
    inner_train = train_all[train_all["date"] <= "2013-12-01"]
    inner_val = train_all[train_all["date"] > "2013-12-01"]
    print(f"inner split: train {len(inner_train)} rows, val {len(inner_val)} rows")

    rows = []
    for target, ycol in TARGET_COL.items():
        for name, cfg in CONFIGS.items():
            t0 = time.time()
            out = dl.fit_predict(inner_train, inner_val, ycol, F.CHANNELS,
                                 variant="cnn_lstm", seed=2026, epochs=80,
                                 batch_size=128, patience=12, **cfg)
            rmse = E.rmse(out["y_true"], out["y_pred"])
            rows.append({"target": target, "config": name, "val_rmse": rmse,
                         "seconds": round(time.time() - t0, 1), **cfg})
            print(f"  {target:5s} {name:14s} val_rmse={rmse:.3f} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "metrics" / "e7_tuning.csv", index=False)
    return df


def phase_final(dataset: pd.DataFrame, splits: list[dict], tuning: pd.DataFrame) -> pd.DataFrame:
    best = tuning.loc[tuning.groupby("target")["val_rmse"].idxmin()]
    print("selected configurations:\n", best[["target", "config", "val_rmse"]].to_string(index=False))

    records = []
    for _, row in best.iterrows():
        target, ycol = row["target"], TARGET_COL[row["target"]]
        cfg = dict(filters=int(row["filters"]), units=int(row["units"]),
                   dropout=float(row["dropout"]), window=int(row["window"]))
        for sp in splits:
            train = dataset.iloc[sp["train_idx"]]
            test = dataset.iloc[sp["test_idx"]]
            for seed in (2026, 2027):
                out = dl.fit_predict(train, test, ycol, F.CHANNELS, variant="cnn_lstm",
                                     seed=seed, epochs=80, batch_size=128, patience=12, **cfg)
                out["split"] = sp["name"]
                out["target"] = target
                out["seed"] = seed
                records.append(out)
                print(f"  {sp['name']:18s} {target:5s} seed={seed} "
                      f"rmse={E.rmse(out['y_true'], out['y_pred']):.3f}")
    preds = pd.concat(records, ignore_index=True)
    preds.to_parquet(RESULTS / "predictions" / "e7_tuned.parquet", index=False)
    return preds


def phase_ablate(dataset: pd.DataFrame, holdout: dict, tuning: pd.DataFrame) -> pd.DataFrame:
    best = tuning.loc[tuning.groupby("target")["val_rmse"].idxmin()]
    train = dataset.iloc[holdout["train_idx"]]
    test = dataset.iloc[holdout["test_idx"]]
    rows = []
    for _, row in best.iterrows():
        target, ycol = row["target"], TARGET_COL[row["target"]]
        cfg = dict(filters=int(row["filters"]), units=int(row["units"]),
                   dropout=float(row["dropout"]), window=int(row["window"]))
        for name, channels in ABLATIONS.items():
            out = dl.fit_predict(train, test, ycol, channels, variant="cnn_lstm",
                                 seed=2026, epochs=80, batch_size=128, patience=12, **cfg)
            rmse = E.rmse(out["y_true"], out["y_pred"])
            rows.append({"target": target, "ablation": name, "n_channels": len(channels), "rmse": rmse})
            print(f"  {target:5s} {name:20s} rmse={rmse:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "metrics" / "e7_ablation.csv", index=False)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "tune", "final", "ablate"])
    args = ap.parse_args()

    dataset = pd.read_parquet(ROOT / "data" / "processed" / "dataset_h1.parquet")
    splits = load_splits()
    holdout = next(s for s in splits if s["name"] == "holdout_2016_2025")
    print(f"device: {dl.DEVICE}")

    tuning_path = RESULTS / "metrics" / "e7_tuning.csv"
    if args.phase in ("all", "tune"):
        tuning = phase_tune(dataset, holdout)
    else:
        tuning = pd.read_csv(tuning_path)

    if args.phase in ("all", "final"):
        phase_final(dataset, splits, tuning)
    if args.phase in ("all", "ablate"):
        phase_ablate(dataset, holdout, tuning)
    return 0


if __name__ == "__main__":
    sys.exit(main())
