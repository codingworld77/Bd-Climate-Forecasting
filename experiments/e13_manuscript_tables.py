"""E13 - manuscript tables and the two figures still missing.

Emits markdown tables straight from the result files (so no number is retyped)
and builds:
  fig10  per-fold RMSE by model family
  fig11  spatial distribution of SARIMA error

Run: python experiments/e13_manuscript_tables.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdclimate import panel as P  # noqa: E402

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
OUT = RESULTS / "tables" / "manuscript_tables.md"

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

FAMILY = {
    "climatology": "Reference", "seasonal_naive": "Reference", "trend_season_ols": "Reference",
    "sarima": "Statistical", "sarimax_cov": "Statistical", "var": "Statistical",
    "ridge": "ML", "xgboost": "ML",
    "lstm": "Deep", "cnn": "Deep", "cnn_lstm": "Deep",
    "cnn_lstm_attn": "Deep", "cnn_lstm_emb": "Deep",
}
FAMILY_COLOR = {"Reference": "#9e9e9e", "Statistical": "#1f4e79", "ML": "#2e7d32", "Deep": "#a04000"}
LABEL = {"cnn_lstm": "CNN-LSTM", "cnn_lstm_attn": "CNN-LSTM + attention",
         "cnn_lstm_emb": "CNN-LSTM + station embedding", "lstm": "LSTM", "cnn": "CNN",
         "sarima": "SARIMA", "sarimax_cov": "SARIMAX + covariates", "var": "VAR (seasonal difference)",
         "xgboost": "XGBoost", "ridge": "Ridge", "climatology": "Climatology",
         "seasonal_naive": "Seasonal naive", "trend_season_ols": "Trend + season OLS"}
ORDER = ["Reference", "Statistical", "ML", "Deep"]


def md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    df = df.astype(object)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    sections: list[str] = []

    # ---------------- Table: pooled metrics by family -----------------------
    pooled = pd.read_csv(RESULTS / "metrics" / "e6_pooled_metrics.csv")
    pooled["family"] = pooled["model"].map(FAMILY)
    pooled["model_label"] = pooled["model"].map(LABEL)
    t3 = (pooled.pivot(index=["family", "model_label"], columns="target", values="rmse")
          .rename(columns={"rh": "RMSE_RH", "tmean": "RMSE_T"}).reset_index())
    t3["family"] = pd.Categorical(t3["family"], ORDER, ordered=True)
    t3 = t3.sort_values(["family", "RMSE_RH"]).reset_index(drop=True)
    sections.append("### Table 3. Pooled forecast error across all temporal folds\n\n"
                    + md(t3[["family", "model_label", "RMSE_RH", "RMSE_T"]]))

    # ---------------- Table: per-fold RMSE, statistical vs DL ---------------
    parts = []
    for name in ("e3_baselines", "e4_gbm", "e5_dl"):
        df = pd.read_parquet(RESULTS / "predictions" / f"{name}.parquet")
        if "seed" in df.columns:
            df = (df.groupby(["split", "target", "station_id", "date", "model"], as_index=False)
                    .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
        parts.append(df)
    preds = pd.concat(parts, ignore_index=True)
    keep = ["climatology", "sarima", "var", "xgboost", "cnn_lstm"]
    rows = []
    for (split, target), grp in preds[preds.model.isin(keep)].groupby(["split", "target"]):
        row = {"split": split, "target": target}
        for m in keep:
            g = grp[grp.model == m]
            row[LABEL[m]] = float(np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)))
        rows.append(row)
    t4 = pd.DataFrame(rows)
    t4["split"] = pd.Categorical(t4["split"], ["holdout_2016_2025", "wf1_2011_2013", "wf2_2014_2016",
                                               "wf3_2017_2019", "wf4_2020_2022", "wf5_2023_2025"], ordered=True)
    t4 = t4.sort_values(["target", "split"])
    t4["split"] = t4["split"].astype(str).map({
        "holdout_2016_2025": "Holdout 2016-25", "wf1_2011_2013": "WF1 2011-13",
        "wf2_2014_2016": "WF2 2014-16", "wf3_2017_2019": "WF3 2017-19",
        "wf4_2020_2022": "WF4 2020-22", "wf5_2023_2025": "WF5 2023-25",
    })
    sections.append("### Table 4. Per-fold RMSE\n\n" + md(t4))

    # ---------------- Table 5: station-wise and clustered inference ----------
    dm = pd.read_csv(RESULTS / "metrics" / "e6_stationwise_dm.csv")
    bo = pd.read_csv(RESULTS / "metrics" / "e6_clustered_bootstrap.csv")
    key = ["target", "model", "reference", "split"]
    t5 = dm.merge(bo[key + ["diff", "ci_lo", "ci_hi", "ci_excludes_zero"]], on=key)
    lab = dict(LABEL) if hasattr(LABEL, "items") else LABEL
    for c in ("target", "model", "reference", "split"):
        t5[c] = t5[c].astype(str)
    order = ["holdout_2016_2025", "wf1_2011_2013", "wf2_2014_2016",
             "wf3_2017_2019", "wf4_2020_2022", "wf5_2023_2025"]
    t5["split"] = pd.Categorical(t5["split"], order, ordered=True)
    t5 = t5.sort_values(["target", "model", "split"])
    period = {"holdout_2016_2025": "Holdout 2016-25", "wf1_2011_2013": "WF1 2011-13",
              "wf2_2014_2016": "WF2 2014-16", "wf3_2017_2019": "WF3 2017-19",
              "wf4_2020_2022": "WF4 2020-22", "wf5_2023_2025": "WF5 2023-25"}
    t5["period"] = t5["split"].astype(str).map(period)
    t5["target"] = t5["target"].map({"rh": "RH", "tmean": "Temperature"})
    t5["contrast"] = t5["model"].map(lab) + " vs " + t5["reference"].map(lab)
    t5["stations"] = t5["stations_sig_holm"].astype(str) + "/" + t5["n_stations"].astype(str)
    t5["ci"] = "[" + t5["ci_lo"].map("{:.2f}".format) + ", " + t5["ci_hi"].map("{:.2f}".format) + "]"
    t5["favours"] = np.where(t5["diff"] < 0, t5["model"].map(lab), t5["reference"].map(lab))
    t5 = t5[["target", "contrast", "period", "stations", "diff", "ci",
             "ci_excludes_zero", "favours"]]
    t5.columns = ["target", "contrast", "period", "stations significant (of 22)",
                  "pooled RMSE difference", "95% CI", "CI excludes 0",
                  "pooled difference favours"]
    note = ("Two questions are answered here. **Stations significant (of 22)** counts the individual "
            "stations at which the paired Diebold-Mariano test remains significant after Holm "
            "correction across the 22 station tests. **Pooled RMSE difference** is the difference in "
            "pooled root mean square error with a 95 % confidence interval from a station-clustered "
            "moving-block bootstrap (2,000 replicates, 12-month blocks); negative means the "
            "first-named model has the lower error. An interval excluding zero describes a pooled "
            "difference and does not imply that the effect is present at every station.")
    nl = chr(10)
    sections.append("### Table 5. Station-wise and pooled inference against the comparators"
                    + nl + nl + md(t5, floatfmt="{:.2f}") + nl + nl + "*" + note + "*")

    # ---------------- Table: ablation ---------------------------------------
    abl = pd.read_csv(RESULTS / "metrics" / "e7_ablation.csv")
    t6 = abl.pivot(index="ablation", columns="target", values="rmse").reset_index()
    t6 = t6.rename(columns={"ablation": "predictor set", "rh": "RMSE_RH", "tmean": "RMSE_T"})
    sections.append("### Table 6. CNN-LSTM predictor ablation (2016-2025 holdout)\n\n" + md(t6))

    # ---------------- Table: spatial ----------------------------------------
    sp = pd.read_csv(RESULTS / "metrics" / "e8_spatial.csv")
    t7 = sp.pivot_table(index="model", columns=["target", "fold"], values="rmse")
    t7 = t7.reset_index()
    t7.columns = [" ".join([str(x) for x in c if x]).strip() for c in t7.columns]
    sections.append("### Table 7. Leave-stations-out transfer (RMSE by fold)\n\n" + md(t7))

    # ---------------- Table: seasonal ---------------------------------------
    seas = pd.read_csv(RESULTS / "metrics" / "e9_seasonal.csv")
    t8 = seas[["target", "season", "n", "rmse_climatology", "rmse_sarima", "rmse_xgboost", "rmse_cnn_lstm"]]
    t8.columns = ["target", "season", "n", "Climatology", "SARIMA", "XGBoost", "CNN-LSTM"]
    sections.append("### Table 8. Error by season\n\n" + md(t8))

    # ---------------- Table: extremes ---------------------------------------
    ext = pd.read_csv(RESULTS / "metrics" / "e9_extremes.csv")
    t9 = ext[["target", "regime", "n", "rmse_climatology", "rmse_sarima", "rmse_xgboost", "rmse_cnn_lstm"]]
    t9.columns = ["target", "regime", "n", "Climatology", "SARIMA", "XGBoost", "CNN-LSTM"]
    sections.append("### Table 9. Error in extreme months\n\n" + md(t9))

    OUT.write_text("\n\n".join(sections), encoding="utf-8")
    print(f"wrote {OUT}")

    # ---------------- Figure 10: per-fold RMSE by family --------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, target in zip(axes, ("rh", "tmean")):
        sub = preds[preds.target == target].copy()
        sub["family"] = sub["model"].map(FAMILY)
        folds = sorted(sub["split"].unique())
        x = np.arange(len(folds))
        for i, fam in enumerate(ORDER):
            vals = []
            for f in folds:
                g = sub[(sub.split == f) & (sub.family == fam)]
                best = g.groupby("model").apply(
                    lambda d: float(np.sqrt(np.mean((d.y_pred - d.y_true) ** 2))), include_groups=False)
                vals.append(float(best.min()))
            ax.plot(x, vals, marker="o", ms=4, lw=1.4, color=FAMILY_COLOR[fam],
                    label=f"{fam} (best model)")
            for xi, v in zip(x, vals):
                ax.scatter([xi], [v], color=FAMILY_COLOR[fam], s=18, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([f.replace("_", "\n") for f in folds], fontsize=6)
        ax.set_ylabel("RMSE")
        ax.set_title(f"best model per family: {target}")
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Best-in-family error by evaluation fold", fontsize=10)
    fig.savefig(FIG / "fig10_family_by_fold.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig10_family_by_fold.png")

    # ---------------- Figure 11: spatial error ------------------------------
    meta = P.station_metadata()
    ho = preds[(preds.split == "holdout_2016_2025") & (preds.model == "sarima")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, target in zip(axes, ("rh", "tmean")):
        g = ho[ho.target == target].groupby("station_id").apply(
            lambda d: float(np.sqrt(np.mean((d.y_pred - d.y_true) ** 2))), include_groups=False)
        m = meta.set_index("station_id").join(g.rename("rmse"))
        sc = ax.scatter(m["longitude"], m["latitude"], c=m["rmse"], cmap="viridis",
                        s=90, edgecolor="black", linewidth=0.4)
        for sid, row in m.iterrows():
            ax.annotate(str(sid), (row["longitude"], row["latitude"]), fontsize=4,
                        xytext=(3, 3), textcoords="offset points")
        fig.colorbar(sc, ax=ax, shrink=0.7, label="RMSE")
        ax.set_title(f"SARIMA error by station: {target}")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
    fig.savefig(FIG / "fig11_spatial_error.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig11_spatial_error.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
