"""E14 - check every quantitative claim in the manuscript against the result files.

Run: python experiments/e14_verify_manuscript.py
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
R = ROOT / "results"

FAILS: list[str] = []


def claim(name: str, stated, actual, tol: float = 0.011) -> None:
    ok = abs(float(stated) - float(actual)) <= tol
    if not ok:
        FAILS.append(f"{name}: stated {stated}, actual {actual:.4f}")
    print(f"{'OK  ' if ok else 'MISMATCH'} {name:52s} stated={stated}  actual={actual:.3f}")


def main() -> int:
    e3 = pd.read_parquet(R / "predictions" / "e3_baselines.parquet")
    ho = e3[e3.split == "holdout_2016_2025"]

    # --- section 5.1 / abstract: holdout errors ---------------------------
    for target, m, stated in (("rh", "sarima", 2.71), ("rh", "climatology", 3.80),
                              ("tmean", "sarima", 0.74), ("tmean", "climatology", 0.98)):
        g = ho[(ho.target == target) & (ho.model == m)]
        claim(f"holdout {target}/{m} RMSE", stated,
              np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)))

    # --- seed-averaged DEEP predictions (manuscript Table 4 convention) ----
    e5 = pd.read_parquet(R / "predictions" / "e5_dl.parquet")
    e5 = (e5.groupby(["split", "target", "station_id", "date", "model"], as_index=False)
            .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
    for target, stated in (("rh", 3.30), ("tmean", 0.88)):
        g = e5[(e5.split == "holdout_2016_2025") & (e5.target == target) & (e5.model == "cnn_lstm")]
        claim(f"holdout {target}/cnn_lstm (seed-averaged)", stated,
              np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)))

    # --- RH gain range across folds (prose: 0.41-1.26) ---------------------
    piv = e3[e3.target == "rh"].pivot_table(index="split", columns="model", values="y_pred")  # placeholder
    gains = []
    for split, grp in e3[e3.target == "rh"].groupby("split"):
        r = {}
        for m in ("sarima", "climatology"):
            g = grp[grp.model == m]
            r[m] = np.sqrt(np.mean((g.y_pred - g.y_true) ** 2))
        gains.append(r["climatology"] - r["sarima"])
    claim("RH min gain SARIMA vs climatology", 0.41, min(gains))
    claim("RH max gain SARIMA vs climatology", 1.26, max(gains))

    # --- ablation percentages (prose: 12% and 5%) --------------------------
    abl = pd.read_csv(R / "metrics" / "e7_ablation.csv").pivot(index="ablation", columns="target", values="rmse")
    claim("ablation RH reduction %", 12.0,
          (abl.loc["full", "rh"] - abl.loc["target_history_only", "rh"]) / abl.loc["full", "rh"] * 100, 0.5)
    claim("ablation T reduction %", 5.0,
          (abl.loc["full", "tmean"] - abl.loc["target_history_only", "tmean"]) / abl.loc["full", "tmean"] * 100, 0.6)
    claim("no_cloud_wind RH reduction %", 8.0,
          (abl.loc["full", "rh"] - abl.loc["no_cloud_wind", "rh"]) / abl.loc["full", "rh"] * 100, 0.6)

    # --- spatial medians (prose: 0.92 RH, 0.18 C) --------------------------
    sp = pd.read_csv(R / "metrics" / "e8_spatial.csv")
    for target, stated in (("rh", 0.92), ("tmean", 0.18)):
        med = sp[sp.target == target].pivot(index="fold", columns="model", values="rmse").median()
        claim(f"spatial median gap sarima_local vs pooled ({target})", stated,
              med["cnn_lstm_pooled"] - med["sarima_local"])

    # --- seed spread (prose: max 0.143 / 0.044, median 0.042 / 0.013) ------
    e5m = pd.read_csv(R / "metrics" / "e5_dl.csv")
    claim("seed sd max RH", 0.143, e5m[e5m.target == "rh"].rmse_sd.max(), 0.002)
    claim("seed sd max T", 0.044, e5m[e5m.target == "tmean"].rmse_sd.max(), 0.002)

    # --- pooled gaps (prose: 0.48 RH, 0.13 C) ------------------------------
    pooled = pd.read_csv(R / "metrics" / "e6_pooled_metrics.csv").pivot(index="model", columns="target", values="rmse")
    claim("pooled RH gap cnn_lstm - sarima", 0.48, pooled.loc["cnn_lstm", "rh"] - pooled.loc["sarima", "rh"])
    claim("pooled T gap cnn_lstm - sarima", 0.13, pooled.loc["cnn_lstm", "tmean"] - pooled.loc["sarima", "tmean"])
    claim("pooled trend_ols within 4% of sarima", 3.7,
          (pooled.loc["trend_season_ols", "tmean"] - pooled.loc["sarima", "tmean"]) / pooled.loc["sarima", "tmean"] * 100, 0.4)

    # --- covariate cost (prose: 0.42 C) ------------------------------------
    sig = pd.read_csv(R / "metrics" / "e6_pairwise_significance.csv")
    row = sig[(sig.target == "tmean") & (sig.model == "sarimax_cov") & (sig.reference == "sarima")]
    claim("SARIMAX covariate cost (median delta, tmean)", 0.42, float(row.median_delta_rmse.iloc[0]), 0.02)

    # --- structure counts ---------------------------------------------------
    ds = pd.read_parquet(ROOT / "data" / "processed" / "dataset_h1.parquet")
    sys.path.insert(0, str(ROOT / "src"))
    from bdclimate import features as F
    from bdclimate.models import gbm
    n_pred = len(gbm.feature_columns(ds))
    print(f"{'OK  ' if n_pred == 72 else 'MISMATCH'} predictor count"
          f"{'':38s} stated=72  actual={n_pred}")
    if n_pred != 72:
        FAILS.append(f"predictor count: {n_pred}")
    print(f"{'OK  ' if len(F.CHANNELS) == 11 else 'MISMATCH'} channel count"
          f"{'':41s} stated=11  actual={len(F.CHANNELS)}")

    print(f"\n{'ALL CLAIMS VERIFIED' if not FAILS else str(len(FAILS)) + ' MISMATCHES'}")
    for f in FAILS:
        print("  -", f)
    return 0 if not FAILS else 1


def main_all() -> int:
    """Run the legacy manuscript claims, then the M1 inference checks."""
    rc = main()
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "e27_verify_m1", Path(__file__).with_name("e27_verify_m1.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print("\n--- M1 inference checks ---")
    checks = mod.run_checks()
    fails = 0
    for name, ok, detail in checks:
        fails += (not ok)
        if not ok:
            print(f"FAIL  {name}  {detail}")
    print(f"M1 checks: {len(checks) - fails}/{len(checks)} passed")
    return 0 if (rc == 0 and fails == 0) else 1


if __name__ == "__main__":
    sys.exit(main_all())
