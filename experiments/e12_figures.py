"""E12 - build the data figures from the result files.

Run: python experiments/e12_figures.py
"""
from __future__ import annotations

import json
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

FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "figure.autolayout": True,
})

FAMILY_COLOR = {
    "climatology": "#999999", "seasonal_naive": "#bbbbbb", "trend_season_ols": "#777777",
    "sarima": "#1f4e79", "sarimax_cov": "#5b8db8", "var": "#2e75b6",
    "ridge": "#2e7d32", "xgboost": "#66bb6a",
    "lstm": "#e07b39", "cnn": "#c55a11", "cnn_lstm": "#a04000",
    "cnn_lstm_attn": "#d68910", "cnn_lstm_emb": "#b9770e",
}
MADE: list[str] = []


def save(fig, name: str) -> None:
    path = FIG / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    MADE.append(name)
    print(f"  wrote {name}.png")


def fig_station_map() -> None:
    meta = P.station_metadata()
    panel = P.load_panel()
    counts = panel.groupby("station_id")["date"].nunique()
    meta["n_months"] = meta["station_id"].map(counts)
    divs = sorted(meta["division"].unique())
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(5.2, 6.0))
    for i, div in enumerate(divs):
        sub = meta[meta.division == div]
        ax.scatter(sub["longitude"], sub["latitude"], s=sub["n_months"] / 4,
                   color=cmap(i % 10), label=div, edgecolor="black", linewidth=0.4, alpha=0.85)
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    ax.set_title("BMD stations (marker area = months with data)")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.grid(alpha=0.2)
    save(fig, "fig01_station_map")


def fig_completeness() -> None:
    panel = P.load_panel()
    w = panel[panel.year.between(1981, 2025)]
    grid = w.groupby(["station_id", "year"])["rh"].apply(lambda s: s.notna().sum()).unstack()
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=12)
    ax.set_yticks(range(len(grid.index)))
    ax.set_yticklabels(grid.index, fontsize=5)
    ax.set_xticks(range(0, len(grid.columns), 5))
    ax.set_xticklabels(grid.columns[::5], fontsize=7)
    ax.set_xlabel("Year")
    ax.set_ylabel("Station id")
    ax.set_title("Humidity months observed per station-year (max 12)")
    fig.colorbar(im, ax=ax, shrink=0.6, label="months")
    save(fig, "fig02_completeness")


def fig_climatology() -> None:
    panel = P.load_panel()
    pa = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    pa["tmean"] = (pa.tmax + pa.tmin) / 2
    stations = sorted(pa.station_id.unique())[:12]
    fig, axes = plt.subplots(3, 4, figsize=(11, 6.2), sharex=True)
    for ax, sid in zip(axes.ravel(), stations):
        g = pa[pa.station_id == sid]
        clim_t = g.groupby("month")["tmean"].mean()
        clim_r = g.groupby("month")["rh"].mean()
        ax.plot(clim_t.index, clim_t.values, color="#a04000", marker="o", ms=2, label="T")
        ax.set_ylim(15, 32)
        ax2 = ax.twinx()
        ax2.plot(clim_r.index, clim_r.values, color="#1f4e79", marker="s", ms=2, label="RH")
        ax2.set_ylim(50, 92)
        ax2.spines["right"].set_visible(False)
        ax.set_title(str(sid), fontsize=8)
        ax.tick_params(labelsize=6)
        if ax is axes.ravel()[0]:
            ax.set_ylabel("T (C)", fontsize=7, color="#a04000")
            ax2.set_ylabel("RH (%)", fontsize=7, color="#1f4e79")
    fig.suptitle("Monthly climatology 1981-2025 (orange T, blue RH)", fontsize=10)
    save(fig, "fig03_climatology")


def fig_model_comparison() -> None:
    preds = []
    for name in ("e3_baselines", "e4_gbm", "e5_dl"):
        df = pd.read_parquet(ROOT / "results" / "predictions" / f"{name}.parquet")
        if "seed" in df.columns:
            df = (df.groupby(["split", "target", "station_id", "date", "model"], as_index=False)
                    .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
        preds.append(df)
    df = pd.concat(preds, ignore_index=True)

    order = ["climatology", "seasonal_naive", "trend_season_ols", "sarima", "var",
             "ridge", "xgboost", "lstm", "cnn", "cnn_lstm", "cnn_lstm_emb"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, target, label in zip(axes, ("rh", "tmean"), ("Relative humidity", "Air temperature")):
        sub = df[df.target == target]
        rows = []
        for model in order:
            g = sub[sub.model == model]
            if len(g):
                rows.append((model, float(np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)))))
        rows.sort(key=lambda r: r[1])
        names = [r[0] for r in rows]
        vals = [r[1] for r in rows]
        ax.barh(range(len(names)), vals, color=[FAMILY_COLOR.get(n, "#888") for n in names])
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE (all folds pooled)")
        ax.set_title(f"{label}: {target}")
        best = min(vals)
        ax.axvline(best, color="black", ls=":", lw=0.8)
    save(fig, "fig04_model_comparison")


def fig_observed_vs_predicted() -> None:
    e3 = pd.read_parquet(ROOT / "results" / "predictions" / "e3_baselines.parquet")
    e5 = pd.read_parquet(ROOT / "results" / "predictions" / "e5_dl.parquet")
    e5 = (e5.groupby(["split", "target", "station_id", "date", "model"], as_index=False)
            .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
    tid = 11111
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for ax, target in zip(axes, ("rh", "tmean")):
        obs = e3[(e3.split == "holdout_2016_2025") & (e3.target == target)
                 & (e3.station_id == tid) & (e3.model == "sarima")].sort_values("date")
        sar = obs
        cnn = e5[(e5.split == "holdout_2016_2025") & (e5.target == target)
                 & (e5.station_id == tid) & (e5.model == "cnn_lstm")].sort_values("date")
        ax.plot(obs["date"], obs["y_true"], color="black", lw=0.9, label="observed")
        ax.plot(sar["date"], sar["y_pred"], color="#1f4e79", lw=0.8, label="SARIMA")
        ax.plot(cnn["date"], cnn["y_pred"], color="#a04000", lw=0.8, label="CNN-LSTM")
        ax.set_ylabel("RH (%)" if target == "rh" else "T (C)")
        ax.set_title(f"Dhaka (11111), 2016-2025, {target}")
        ax.legend(fontsize=7, frameon=False, ncol=3)
    save(fig, "fig05_observed_vs_predicted")


def fig_shap_lag() -> None:
    lag = pd.read_csv(ROOT / "results" / "metrics" / "e10_shap_lag.csv")
    # A negative "lag" is a trailing-mean window, not a lag; label them separately
    # so the axis cannot be misread.
    def label(v: int) -> tuple[str, int]:
        if v > 0:
            return f"L{v}", v
        if v < 0:
            return f"M{-v}", 100 - v
        return "L0", 0

    lag["label"], lag["order"] = zip(*[label(int(v)) for v in lag["lag"]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, target in zip(axes, ("rh", "tmean")):
        sub = lag[lag.target == target]
        piv = sub.pivot_table(index="base", columns="order", values="mean_abs_shap", aggfunc="sum").fillna(0)
        keep = piv.sum(axis=1).sort_values(ascending=False).head(8).index
        piv = piv.loc[keep]
        ordered = sorted(piv.columns)
        piv = piv[ordered]
        names = (sub.drop_duplicates("order").set_index("order")["label"].reindex(ordered).to_numpy())
        im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="magma")
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=7)
        ax.set_xticks(range(len(ordered)))
        ax.set_xticklabels(names, fontsize=7)
        ax.set_xlabel("L = lag in months, M = trailing-mean window")
        ax.set_title(f"mean |SHAP| by predictor: {target}")
        fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "fig06_shap_lag")


def fig_shap_global() -> None:
    glob = pd.read_csv(ROOT / "results" / "metrics" / "e10_shap_global.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, target in zip(axes, ("rh", "tmean")):
        top = glob[glob.target == target].nlargest(10, "mean_abs_shap")
        ax.barh(range(len(top)), top["mean_abs_shap"].to_numpy()[::-1], color="#1f4e79")
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top["feature"].to_numpy()[::-1], fontsize=7)
        ax.set_xlabel("mean |SHAP|")
        ax.set_title(f"top predictors: {target}")
    save(fig, "fig07_shap_global")


def fig_forecast() -> None:
    fc = pd.read_csv(ROOT / "results" / "metrics" / "e11_forecasts_2026_2035.csv", parse_dates=["date"])
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    panel["tmean"] = (panel.tmax + panel.tmin) / 2
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4))
    for ax, target in zip(axes, ("rh", "tmean")):
        for sid, color in ((11111, "#1f4e79"), (10208, "#a04000"), (11921, "#2e7d32")):
            hist = panel[(panel.station_id == sid) & (panel.year >= 2010)].sort_values("date")
            f = fc[(fc.station_id == sid) & (fc.target == target)].sort_values("date")
            ax.plot(hist["date"], hist[target], color=color, lw=0.8, alpha=0.5)
            ax.plot(f["date"], f["mean"], color=color, lw=1.0, label=str(sid))
            ax.fill_between(f["date"], f["lower"], f["upper"], color=color, alpha=0.15)
        ax.set_ylabel("RH (%)" if target == "rh" else "T (C)")
        ax.set_title(f"Persistence forecast 2026-2035 with 90% intervals ({target})")
        ax.legend(fontsize=7, frameon=False)
    save(fig, "fig08_forecast")


def fig_seasonal() -> None:
    seas = pd.read_csv(ROOT / "results" / "metrics" / "e9_seasonal.csv")
    seasons = ["dry", "pre_monsoon", "monsoon", "other"]
    models = ["climatology", "sarima", "xgboost", "cnn_lstm"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, target in zip(axes, ("rh", "tmean")):
        sub = seas[seas.target == target].set_index("season").reindex(seasons)
        x = np.arange(len(seasons))
        width = 0.2
        for i, m in enumerate(models):
            ax.bar(x + (i - 1.5) * width, sub[f"rmse_{m}"], width,
                   label=m, color=FAMILY_COLOR[m])
        ax.set_xticks(x)
        ax.set_xticklabels(seasons, fontsize=8)
        ax.set_ylabel("RMSE")
        ax.set_title(f"{target} by season")
        ax.legend(fontsize=7, frameon=False)
    save(fig, "fig09_seasonal")


def main() -> int:
    print("building figures")
    for fn in (fig_station_map, fig_completeness, fig_climatology, fig_model_comparison,
               fig_observed_vs_predicted, fig_shap_lag, fig_shap_global, fig_forecast, fig_seasonal):
        try:
            fn()
        except Exception as exc:
            print(f"  FAILED {fn.__name__}: {exc}")
    print(f"\n{len(MADE)} figures in {FIG}")
    return 0 if len(MADE) >= 7 else 1


if __name__ == "__main__":
    sys.exit(main())
