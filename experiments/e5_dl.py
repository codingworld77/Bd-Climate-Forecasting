"""E5 - the deep-learning ladder.

Run: python experiments/e5_dl.py --variants cnn_lstm --seeds 2026 --splits holdout
     python experiments/e5_dl.py            (full run)

Models: lstm, cnn, cnn_lstm (the reference architecture), cnn_lstm_attn,
cnn_lstm_emb (pooled national model with station embeddings).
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
ALL_VARIANTS = ["lstm", "cnn", "cnn_lstm", "cnn_lstm_attn", "cnn_lstm_emb"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=ALL_VARIANTS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[2026, 2027])
    ap.add_argument("--splits", nargs="*", default=None,
                    help="split names; 'holdout' is a shortcut for the 2016-2025 split")
    ap.add_argument("--targets", nargs="*", default=["rh", "tmean"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--tag", default="e5_dl")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()
    print(f"device: {dl.DEVICE}")

    dataset = pd.read_parquet(ROOT / "data" / "processed" / "dataset_h1.parquet")
    with open(ROOT / "data" / "processed" / "splits_h1.json", encoding="utf-8") as fh:
        all_splits = [s for s in json.load(fh)["splits"] if s["kind"] == "temporal"]
    if args.splits:
        wanted = {"holdout_2016_2025" if s == "holdout" else s for s in args.splits}
        all_splits = [s for s in all_splits if s["name"] in wanted]
    print(f"splits: {[s['name'] for s in all_splits]}")

    channels = F.CHANNELS
    records = []
    checks: list[tuple[str, bool, str]] = []

    for sp in all_splits:
        train = dataset.iloc[sp["train_idx"]]
        test = dataset.iloc[sp["test_idx"]]
        for target in args.targets:
            for variant in args.variants:
                for seed in args.seeds:
                    try:
                        out = dl.fit_predict(
                            train, test, TARGET_COL[target], channels,
                            variant=variant, seed=seed, epochs=args.epochs,
                            batch_size=128, lr=1e-3, patience=12,
                        )
                    except Exception as exc:  # keep going, record the failure
                        print(f"  FAILED {sp['name']} {target} {variant} seed={seed}: {exc}")
                        continue
                    out["split"] = sp["name"]
                    out["model"] = variant
                    out["target"] = target
                    out["seed"] = seed
                    records.append(out)
                    rmse = E.rmse(out["y_true"], out["y_pred"])
                    print(f"  {sp['name']:18s} {target:5s} {variant:13s} seed={seed} "
                          f"rmse={rmse:.3f} ({time.time()-t0:.0f}s)")

    if not records:
        print("no runs completed")
        return 1

    preds = pd.concat(records, ignore_index=True)
    preds.to_parquet(RESULTS / "predictions" / f"{args.tag}.parquet", index=False)

    # metrics: mean over seeds, plus the seed spread
    rows = []
    for keys, grp in preds.groupby(["split", "model", "target"]):
        per_seed = {s: E.all_metrics(g["y_true"], g["y_pred"]) for s, g in grp.groupby("seed")}
        row = {"split": keys[0], "model": keys[1], "target": keys[2], "n_seeds": len(per_seed)}
        for metric in ("rmse", "mae", "r", "r2", "d", "kge"):
            vals = [v[metric] for v in per_seed.values()]
            row[metric] = float(np.mean(vals))
            row[f"{metric}_sd"] = float(np.std(vals))
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(["target", "split", "rmse"])
    metrics.to_csv(RESULTS / "metrics" / f"{args.tag}.csv", index=False)

    print("\n" + metrics[["split", "model", "target", "rmse", "rmse_sd", "r2", "d"]]
          .round(3).to_string(index=False))

    # ---------------- verification -----------------------------------------
    checks.append(("predictions are finite", bool(np.isfinite(preds["y_pred"]).all()),
                   f"{int((~np.isfinite(preds['y_pred'])).sum())} non-finite"))

    # every test row must be predicted exactly once per seed
    counts = preds.groupby(["split", "model", "target", "seed"]).size()
    expected = {sp["name"]: len(sp["test_idx"]) for sp in all_splits}
    ok_counts = all(
        counts.loc[(s, v, t, sd)] == expected[s]
        for (s, v, t, sd) in counts.index
    )
    checks.append(("every test row predicted once", bool(ok_counts), f"{len(counts)} run(s)"))

    # the deep model must beat a constant forecast
    for sp in all_splits:
        for target in args.targets:
            sub = preds[(preds.split == sp["name"]) & (preds.target == target)]
            for variant in sub["model"].unique():
                v = sub[sub.model == variant]
                rmse = E.rmse(v["y_true"], v["y_pred"])
                const = float(np.sqrt(np.mean((v["y_true"] - v["y_true"].mean()) ** 2)))
                checks.append((f"{sp['name']}/{target}/{variant} beats a constant",
                               rmse < const, f"{rmse:.2f} vs {const:.2f}"))

    # seed spread must be small relative to the mean error
    for (s, v, t), grp in metrics.groupby(["split", "model", "target"]):
        if grp["n_seeds"].iloc[0] > 1:
            checks.append((f"{s}/{t}/{v} seed spread < 10% of RMSE",
                           float(grp["rmse_sd"].iloc[0]) < 0.1 * float(grp["rmse"].iloc[0]),
                           f"sd={grp['rmse_sd'].iloc[0]:.3f} rmse={grp['rmse'].iloc[0]:.2f}"))

    with open(RESULTS / "metrics" / f"{args.tag}_checks.json", "w", encoding="utf-8") as fh:
        json.dump([{"name": n, "passed": ok, "detail": d} for n, ok, d in checks], fh, indent=2)

    n_fail = sum(1 for _, ok, _ in checks if not ok)
    print(f"\nchecks: {len(checks)-n_fail}/{len(checks)} passed ({time.time()-t0:.0f}s)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
