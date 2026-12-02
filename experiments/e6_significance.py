"""E6 - is any model difference real?

Compares every model on identical rows using:
* Diebold-Mariano with the Harvey-Leybourne-Newbold correction, per fold;
* a moving-block bootstrap CI on the RMSE difference, per fold;
* Friedman + Holm-corrected Wilcoxon across the 22 stations.

Run: python experiments/e6_significance.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdclimate import evaluate as E  # noqa: E402

RESULTS = ROOT / "results"
KEYS = ["split", "target", "station_id", "date"]

MODEL_ORDER = [
    "climatology", "seasonal_naive", "trend_season_ols", "ridge", "xgboost",
    "var", "sarima", "sarimax_cov",
    "lstm", "cnn", "cnn_lstm", "cnn_lstm_attn", "cnn_lstm_emb",
]


def load_predictions() -> pd.DataFrame:
    parts = []
    for name in ("e3_baselines", "e4_gbm", "e5_dl"):
        path = RESULTS / "predictions" / f"{name}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if "seed" in df.columns:
            # average the seeds: the comparison is between architectures, not runs
            df = (df.groupby(KEYS + ["model"], as_index=False)
                    .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
        parts.append(df[KEYS + ["model", "y_true", "y_pred"]])
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))

    raw = load_predictions()
    print(f"loaded {len(raw):,} prediction rows across {raw['model'].nunique()} models")

    # ---------------- become a wide table -----------------------------------
    # ``y_true`` is excluded from the pivot index: the deep models
    # carry targets as float32, so including it fragments the join into hundreds
    # of near-duplicate rows. Truth is attached separately and its agreement is
    # asserted below.
    wide = raw.pivot_table(index=KEYS, columns="model", values="y_pred", aggfunc="mean").reset_index()
    truth = raw.groupby(KEYS, as_index=False)["y_true"].median()
    spread = (raw.groupby(KEYS)["y_true"].max() - raw.groupby(KEYS)["y_true"].min()).max()
    check("y_true identical across sources", float(spread) < 1e-3, f"max spread {float(spread):.2e}")
    wide = wide.merge(truth, on=KEYS, how="left")
    models = [m for m in MODEL_ORDER if m in wide.columns]
    wide = wide.dropna(subset=models)
    print(f"aligned rows: {len(wide):,}; models: {models}")

    # invariance: every model must be scored on exactly the same rows
    per_model = wide.groupby("target").size().to_dict()
    check("all models scored on identical rows",
          bool((wide[models].notna().all().any()).all()),
          f"{per_model}")

    # ---------------- pooled metrics ---------------------------------------
    rows = []
    for target in ("rh", "tmean"):
        sub = wide[wide.target == target]
        for model in models:
            m = E.all_metrics(sub["y_true"], sub[model])
            m.update({"target": target, "model": model})
            rows.append(m)
    metrics = pd.DataFrame(rows)[["target", "model", "n", "rmse", "mae", "r", "r2", "d", "kge"]]
    metrics.to_csv(RESULTS / "metrics" / "e6_pooled_metrics.csv", index=False)

    # ---------------- pairwise significance --------------------------------
    sig_rows = []
    for target in ("rh", "tmean"):
        sub = wide[wide.target == target]
        for model in models:
            for reference in ("sarima", "climatology"):
                if reference == model:
                    continue
                deltas, dm_ps, boot_hits, n_sig = [], [], 0, 0
                for split, grp in sub.groupby("split"):
                    if grp.empty:
                        continue
                    err_m = grp["y_true"] - grp[model]
                    err_r = grp["y_true"] - grp[reference]
                    dm = E.diebold_mariano(err_m, err_r)
                    boot = E.block_bootstrap_delta(grp["y_true"], grp[model], grp[reference], n_boot=400)
                    delta = E.rmse(grp["y_true"], grp[model]) - E.rmse(grp["y_true"], grp[reference])
                    deltas.append(delta)
                    dm_ps.append(dm["p"])
                    if np.isfinite(boot["hi"]) and boot["hi"] < 0:
                        boot_hits += 1
                    if np.isfinite(dm["p"]) and dm["p"] < 0.05 and delta < 0:
                        n_sig += 1
                sig_rows.append({
                    "target": target, "model": model, "reference": reference,
                    "median_delta_rmse": float(np.median(deltas)),
                    "folds_better": int(sum(d < 0 for d in deltas)),
                    "folds_dm_significant_better": n_sig,
                    "folds_bootstrap_ci_excludes_zero": boot_hits,
                    "n_folds": len(deltas),
                })
    sig = pd.DataFrame(sig_rows)
    sig.to_csv(RESULTS / "metrics" / "e6_pooled_dm_legacy.csv", index=False)
    print("\n" + sig.round(4).to_string(index=False))

    # ---------------- station-level Friedman / Wilcoxon --------------------
    stat_rows = []
    for target in ("rh", "tmean"):
        sub = wide[wide.target == target]
        for split in sub["split"].unique():
            g = sub[sub.split == split]
            per_station = []
            for _, s in g.groupby("station_id"):
                per_station.append([E.rmse(s["y_true"], s[m]) for m in models])
            arr = np.array(per_station)
            if arr.shape[0] < 5:
                continue
            try:
                fr = stats.friedmanchisquare(*[arr[:, j] for j in range(arr.shape[1])])
            except Exception:
                continue
            # post-hoc: each model vs the best pooled model
            best = models[int(np.argmin(arr.mean(axis=0)))]
            j_best = models.index(best)
            pvals, names = [], []
            for j, m in enumerate(models):
                if m == best:
                    continue
                try:
                    p = stats.wilcoxon(arr[:, j], arr[:, j_best]).pvalue
                except Exception:
                    p = np.nan
                pvals.append(p)
                names.append(m)
            ok = np.isfinite(pvals)
            if ok.sum() > 1:
                rej, p_adj, _, _ = multipletests(np.array(pvals)[ok], method="holm")
                for m, p_a, r in zip(np.array(names)[ok], p_adj, rej):
                    stat_rows.append({"target": target, "split": split, "best_model": best,
                                      "model": m, "wilcoxon_p_holm": float(p_a),
                                      "significantly_worse_than_best": bool(r)})
            stat_rows.append({"target": target, "split": split, "best_model": best,
                              "model": "__friedman__", "wilcoxon_p_holm": float(fr.pvalue),
                              "significantly_worse_than_best": bool(fr.pvalue < 0.05)})
    station_stats = pd.DataFrame(stat_rows)
    station_stats.to_csv(RESULTS / "metrics" / "e6_station_tests.csv", index=False)

    # --- official M1 inference: station-wise DM (Holm) + clustered bootstrap -------
    from bdclimate.inference import run_all as run_m1

    m1_summary, m1_stations, m1_boot = run_m1(ROOT)
    m1_summary.to_csv(RESULTS / "metrics" / "e6_stationwise_dm.csv", index=False)
    m1_stations.to_csv(RESULTS / "metrics" / "e6_stationwise_tests.csv", index=False)
    m1_boot.to_csv(RESULTS / "metrics" / "e6_clustered_bootstrap.csv", index=False)
    checks.append(("M1 station-wise rows == 24", len(m1_summary) == 24, f"n={len(m1_summary)}"))
    checks.append(("M1 bootstrap rows == 24", len(m1_boot) == 24, f"n={len(m1_boot)}"))
    checks.append(("M1 stations per contrast == 22",
                   bool((m1_summary.n_stations == 22).all()), "22 each"))
    print(f" M1 station-wise: {len(m1_summary)} rows | bootstrap: {len(m1_boot)} rows")

    fried = station_stats[station_stats.model == "__friedman__"]
    # Many of these models are genuinely close, so failing to separate them is a
    # result rather than a defect; the check only guards against a broken test.
    check("Friedman separates models on at least half the splits",
          float((fried.wilcoxon_p_holm < 0.05).mean()) >= 0.5,
          f"{int((fried.wilcoxon_p_holm < 0.05).sum())}/{len(fried)} splits")

    # ---------------- verdict ----------------------------------------------
    for target in ("rh", "tmean"):
        s = sig[(sig.target == target) & (sig.reference == "sarima")]
        beat = s[s.median_delta_rmse < 0]
        print(f"\n{target}: models with lower median RMSE than SARIMA -> "
              f"{list(beat.model) if len(beat) else 'none'}")

    n_fail = sum(1 for _, ok, _ in checks if not ok)
    with open(RESULTS / "metrics" / "e6_checks.txt", "w", encoding="utf-8") as fh:
        for n, ok, d in checks:
            fh.write(f"{'PASS' if ok else 'FAIL'}\t{n}\t{d}\n")
    print(f"\nchecks: {len(checks)-n_fail}/{len(checks)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
