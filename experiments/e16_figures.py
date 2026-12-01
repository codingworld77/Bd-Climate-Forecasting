"""E16 - build the publication figures.

Run: FIG_DIR=results/figures python experiments/e16_figures.py
     FIG_DIR=final_figures FIG_DPI=600 FIG_PDF=1 python experiments/e16_figures.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from bdclimate import figstyle as S, panel as P  # noqa: E402

R = ROOT / "results"
FIG = Path(os.environ.get("FIG_DIR", R / "figures"))
FIG.mkdir(parents=True, exist_ok=True)

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CORE = ["rh", "tmax", "tmin", "rain", "cloud", "wind"]
SHORT_LABEL = {
    "rh": "Humidity", "tmax": "Max temp.", "tmin": "Min temp.",
    "rain": "Rainfall", "cloud": "Cloud cover", "wind": "Wind speed",
}
MADE: list[str] = []


def save(fig, name: str) -> None:
    S.save(fig, FIG / f"{name}.png")
    MADE.append(name)
    print(f"  {name}.png")


def station_short(label: str) -> str:
    return label.split("(")[0].strip()


def load_predictions() -> pd.DataFrame:
    parts = []
    for f in ("e3_baselines", "e4_gbm", "e5_dl"):
        df = pd.read_parquet(R / "predictions" / f"{f}.parquet")
        if "seed" in df.columns:
            df = (df.groupby(["split", "target", "station_id", "date", "model"], as_index=False)
                    .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["family"] = df["model"].map(S.FAMILY_OF)
    return df


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


# ------------------------------------------------------------------ figure 1
def fig01() -> None:
    meta = P.station_metadata()
    divs = [d for d in sorted(meta["division"].unique()) if d != "unknown"]

    fig, ax = plt.subplots(figsize=(4.6, 5.2))
    cmap = plt.get_cmap("tab10")
    for i, div in enumerate(divs):
        sub = meta[meta.division == div]
        ax.scatter(sub["longitude"], sub["latitude"], s=46, color=cmap(i),
                   edgecolor="black", linewidth=0.5, alpha=0.95, label=div, zorder=3)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(87.7, 93.0)
    ax.set_ylim(20.4, 26.8)
    ax.set_title("Spatial distribution of the 22 stations by division")
    ax.legend(title="Division", loc="lower left", fontsize=6.5, title_fontsize=7,
              ncol=2, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.4)
    save(fig, "fig01_station_map")


# ------------------------------------------------------------------ figure 2
def fig02() -> None:
    panel = P.load_panel()
    w = panel[panel.year.between(1981, 2025)]
    years = sorted(w["year"].unique())

    # stations (not station-months) reporting each variable in a given year
    counts = {
        v: w[w[v].notna()].groupby("year")["station_id"].nunique().reindex(years).fillna(0)
        for v in CORE
    }
    # stations with all twelve months and all six variables present
    tmp = w.assign(_ok=w[CORE].notna().all(axis=1)).groupby(["station_id", "year"]).agg(
        n_months=("month", "size"), n_ok=("_ok", "sum"))
    complete = (tmp[(tmp.n_months == 12) & (tmp.n_ok == 12)]
                .groupby("year").size().reindex(years).fillna(0))

    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True)
    ax = axes[0]
    colors = ["#1B4F72", "#B03A2E", "#E67E22", "#117A65", "#7D3C98", "#5D6D7E"]
    for (var, series), c in zip(counts.items(), colors):
        ax.plot(years, series.to_numpy(), color=c, lw=1.2, label=SHORT_LABEL[var])
    ax.set_ylabel("Stations reporting\nthe variable")
    ax.set_ylim(0, 46)
    ax.legend(ncol=3, loc="lower right", fontsize=6.5)
    ax.set_title("Availability of each core variable")
    S.panel_label(ax, "a")

    ax = axes[1]
    ax.bar(years, complete.to_numpy(), color="#1B4F72", width=0.85)
    ax.axhline(22, color="#B03A25", lw=1.0, ls="--")
    ax.text(1981.5, 17.0, "22 stations with a complete 45-year record",
            color="#B03A25", fontsize=6.5, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_ylabel("Stations with all six\nvariables in all 12 months")
    ax.set_xlabel("Year")
    ax.set_ylim(0, 46)
    ax.set_title("Stations with a complete six-variable year")
    S.panel_label(ax, "b")
    save(fig, "fig02_completeness")


# ------------------------------------------------------------------ figure 3
def fig03() -> None:
    pa = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    pa["tmean"] = (pa.tmax + pa.tmin) / 2
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7),
                             gridspec_kw={"wspace": 0.34, "left": 0.03, "right": 0.99})

    spec = [("tmean", "Air temperature", "Temperature (°C)", "#B03A2E"),
            ("rh", "Relative humidity", "Relative humidity (%)", "#1B4F72"),
            ("rain", "Rainfall", "Rainfall (mm)", "#117A65")]
    for k, (ax, (var, title, ylabel, color)) in enumerate(zip(axes, spec)):
        g = pa.groupby(["station_id", "month"])[var].mean().unstack()
        med = g.median()
        lo, hi = g.quantile(0.1), g.quantile(0.9)
        ax.fill_between(med.index, lo, hi, color=color, alpha=0.18, lw=0,
                        label="10th-90th percentile")
        ax.plot(med.index, med.values, color=color, lw=1.6, marker="o", ms=2.5, label="Median")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(MONTHS, rotation=45, ha="right", fontsize=6)
        ax.set_xlabel("Month")
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.set_title(title)
        ax.margins(x=0.04)
        S.panel_label(ax, "abc"[k])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.22), frameon=False)
    fig.suptitle("Mean annual cycle of the 22 analysis stations, 1981-2025", y=1.02)
    save(fig, "fig03_climatology")


# ------------------------------------------------------------------ figure 4
def fig04() -> None:
    pooled = pd.read_csv(R / "metrics" / "e6_pooled_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.6),
                             gridspec_kw={"wspace": 0.62, "left": 0.01, "right": 0.99})

    for ax, target, ylabel, letter in (
        (axes[0], "rh", "Root mean square error (percentage points)", "a"),
        (axes[1], "tmean", "Root mean square error (°C)", "b"),
    ):
        sub = pooled[pooled.target == target].copy()
        sub["family"] = sub["model"].map(S.FAMILY_OF)
        sub["label"] = sub["model"].map(S.MODEL_LABEL)
        order, colors, bounds = [], [], []
        for fam in S.FAMILY_ORDER:
            block = sub[sub.family == fam].sort_values("rmse")
            if len(order):
                bounds.append(len(order))
            for i, (_, row) in enumerate(block.iterrows()):
                order.append(row["label"])
                colors.append(S.family_shade(row["model"], i, len(block)))
        vals = [float(sub[sub.label == lab]["rmse"].iloc[0]) for lab in order]
        y = np.arange(len(order))[::-1]
        ax.barh(y, vals, color=colors, edgecolor="white", linewidth=0.5, height=0.74)
        ax.set_yticks(y)
        ax.set_yticklabels(order, fontsize=6.5)
        ax.set_xlabel(ylabel)
        ax.set_title(S.TARGET_SHORT[target])
        S.panel_label(ax, letter)
        ax.axvline(min(vals), color="black", lw=0.8, ls=":")
        # thin separators between model groups
        for b in bounds:
            ax.axhline(len(order) - b - 0.5, color="0.75", lw=0.6)
        ax.set_xlim(0, max(vals) * 1.10)
        ax.grid(axis="y", visible=False)

    handles = [Patch(facecolor=S.FAMILY_COLOR[f], label=f) for f in S.FAMILY_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7,
               bbox_to_anchor=(0.5, -0.055), columnspacing=1.6, handlelength=1.4)
    fig.suptitle("Forecast error by model group across six evaluation periods", y=1.02)
    save(fig, "fig07_model_comparison")


# ------------------------------------------------------------------ figure 5
def fig05() -> None:
    preds = load_predictions()
    sid = 11111
    meta = P.station_metadata().set_index("station_id")
    name = station_short(meta.loc[sid, "station"])

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.8), sharex=True)
    for ax, target, ylabel, letter in (
        (axes[0], "rh", "Relative humidity (%)", "a"),
        (axes[1], "tmean", "Air temperature (°C)", "b"),
    ):
        sub = preds[(preds.split == "holdout_2016_2025") & (preds.target == target)
                    & (preds.station_id == sid)]
        obs = sub[sub.model == "sarima"].sort_values("date")
        sar = obs
        cnn = sub[sub.model == "cnn_lstm"].sort_values("date")
        ax.plot(obs["date"], obs["y_true"], color="black", lw=1.0, label="Observed", zorder=3)
        ax.plot(sar["date"], sar["y_pred"], color=S.FAMILY_COLOR["Statistical"], lw=0.9,
                label=f"SARIMA (RMSE {rmse(sar.y_true, sar.y_pred):.2f})")
        ax.plot(cnn["date"], cnn["y_pred"], color=S.FAMILY_COLOR["Deep learning"], lw=0.9,
                label=f"CNN-LSTM (RMSE {rmse(cnn.y_true, cnn.y_pred):.2f})")
        ax.set_ylabel(ylabel)
        S.panel_label(ax, letter)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.04), frameon=False)
    axes[1].set_xlabel("Year")
    fig.suptitle(f"Observed and forecast series at {name}, 2016-2025", y=1.0)
    save(fig, "fig09_observed_vs_predicted")


# ------------------------------------------------------------------ figure 6
def fig06() -> None:
    lag = pd.read_csv(R / "metrics" / "e10_shap_lag.csv")
    READ = {"rh": "RH", "tmin": "Min temp.", "tmax": "Max temp.", "cloud": "Cloud cover",
            "wind": "Wind speed", "spi6": "Drought (SPI-6)",
            "rain": "Rainfall", "rh_anom": "RH anomaly", "tmean": "Temperature"}

    # Lags only: calendar terms and station identity have no lag structure and are
    # covered in Figure 7.
    LAGGED_BASES = {"rh", "tmin", "tmax", "cloud", "wind", "rain", "spi6", "spi3",
                    "tmean", "dtr", "rh_anom", "tmean_anom", "rain_anom"}
    lagged = lag[(lag["lag"] >= 0) & (lag["base"].isin(LAGGED_BASES))]
    cols = [0, 1, 2, 3, 6, 12]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.40})

    for ax, target, letter in ((axes[0], "rh", "a"), (axes[1], "tmean", "b")):
        sub = lagged[lagged.target == target]
        piv = sub.pivot_table(index="base", columns="lag", values="mean_abs_shap", aggfunc="sum")
        piv = piv.reindex(columns=[c for c in cols if c in piv.columns]).fillna(0)
        keep = piv.sum(axis=1).sort_values(ascending=False).head(6).index
        piv = piv.loc[keep]
        rel = piv.to_numpy() / max(piv.to_numpy().max(), 1e-9)
        im = ax.imshow(rel, aspect="auto", cmap="YlOrBr", vmin=0, vmax=1)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"lag {int(c)}" for c in piv.columns], fontsize=6.5)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([READ.get(b, b.capitalize()) for b in piv.index], fontsize=6.5)
        ax.set_xlabel("Lag relative to forecast month (months)")
        ax.set_title(f"{S.TARGET_SHORT[target]}  (max |SHAP| = {piv.to_numpy().max():.2f})")
        ax.grid(False)
        S.panel_label(ax, letter)

    cb = fig.colorbar(im, ax=axes, fraction=0.022, pad=0.015)
    cb.set_label("Relative attribution\n(1 = largest in panel)", fontsize=6.2)
    cb.ax.tick_params(labelsize=6)
    fig.suptitle("Attribution of forecast skill by predictor and lag", y=1.04)
    save(fig, "fig13_shap_lag")


# ------------------------------------------------------------------ figure 7
def fig07() -> None:
    glob = pd.read_csv(R / "metrics" / "e10_shap_global.csv")

    def feature_label(f: str) -> str:
        if "_lag" in f:
            base, k = f.rsplit("_lag", 1)
            return f"{base.upper() if base == 'rh' else base.capitalize()}, lag {k}"
        if "_mean" in f:
            base, k = f.rsplit("_mean", 1)
            return f"{base.upper() if base == 'rh' else base.capitalize()}, {k}-month mean"
        return {"rh": "RH, same month", "tmean": "Temperature, same month",
                "month_cos": "Month of year (cosine)", "month_sin": "Month of year (sine)",
                "station_id": "Station identity", "t_index": "Long-term trend",
                "tmax": "Max temperature, same month", "tmin": "Min temperature, same month",
                "cloud": "Cloud cover, same month", "wind": "Wind speed, same month",
                "spi6": "Drought index, same month", "dtr": "Diurnal range, same month",
                }.get(f, f)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"wspace": 0.62})
    for ax, target, letter, color in ((axes[0], "rh", "a", "#1B4F72"),
                                      (axes[1], "tmean", "b", "#B03A2E")):
        top = glob[glob.target == target].nlargest(8, "mean_abs_shap").iloc[::-1]
        ax.barh(range(len(top)), top["mean_abs_shap"], color=color, height=0.72)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([feature_label(f) for f in top["feature"]], fontsize=6.5)
        ax.set_xlabel("Mean |SHAP| (target units)")
        ax.set_title(S.TARGET_SHORT[target])
        S.panel_label(ax, letter)
    fig.suptitle("Predictors ranked by mean absolute SHAP value", y=1.03)
    save(fig, "fig12_shap_global")


# ------------------------------------------------------------------ figure 8
def fig08() -> None:
    fc = pd.read_csv(R / "metrics" / "e11_forecasts_2026_2035.csv", parse_dates=["date"])
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    panel["tmean"] = (panel.tmax + panel.tmin) / 2
    meta = P.station_metadata().set_index("station_id")
    stations = [(11111, "#1B4F72"), (10208, "#B03A2E"), (11921, "#117A65")]

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.2), sharex=True)
    for ax, target, ylabel, letter in ((axes[0], "rh", "Relative humidity (%)", "a"),
                                       (axes[1], "tmean", "Air temperature (°C)", "b")):
        start = pd.Timestamp("2026-01-01")
        ax.axvspan(start, pd.Timestamp("2036-01-01"), color="#D6D6D6", alpha=0.35, lw=0, zorder=0)
        for sid, color in stations:
            hist = panel[(panel.station_id == sid) & (panel.year >= 2006)].sort_values("date")
            f = fc[(fc.station_id == sid) & (fc.target == target)].sort_values("date")
            name = station_short(meta.loc[sid, "station"])
            ax.plot(hist["date"], hist[target], color=color, lw=0.7, alpha=0.55)
            ax.plot(f["date"], f["mean"], color=color, lw=1.1, label=name)
            ax.fill_between(f["date"], f["lower"], f["upper"], color=color, alpha=0.16, lw=0)
        ax.axvline(start, color="black", lw=0.8, ls="--")
        ax.set_ylabel(ylabel)
        ax.set_xlim(pd.Timestamp("2006-01-01"), pd.Timestamp("2036-06-01"))
        S.panel_label(ax, letter)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.035), frameon=False)
    axes[1].set_xlabel("Year")
    fig.suptitle("Persistence forecasts for 2026-2035 with 90 % intervals", y=1.0)
    save(fig, "fig14_forecast")


# ------------------------------------------------------------------ figure 9
def fig09() -> None:
    seas = pd.read_csv(R / "metrics" / "e9_seasonal.csv")
    seasons = ["dry", "pre_monsoon", "monsoon", "other"]
    models = ["climatology", "sarima", "xgboost", "cnn_lstm"]
    colors = {"climatology": "#7F7F7F", "sarima": "#1B4F72",
              "xgboost": "#117A65", "cnn_lstm": "#B9770E"}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, target, ylabel, letter in ((axes[0], "rh", "RMSE (percentage points)", "a"),
                                       (axes[1], "tmean", "RMSE (°C)", "b")):
        sub = seas[seas.target == target].set_index("season").reindex(seasons)
        x = np.arange(len(seasons))
        w = 0.2
        for i, m in enumerate(models):
            ax.bar(x + (i - 1.5) * w, sub[f"rmse_{m}"], w,
                   color=colors[m], label=S.MODEL_LABEL[m], edgecolor="white", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([S.SEASON_LABEL[s] for s in seasons], fontsize=6.5)
        ax.set_ylabel(ylabel)
        ax.set_title(S.TARGET_SHORT[target])
        S.panel_label(ax, letter)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.20), frameon=False)
    fig.suptitle("Forecast error by season and model", y=1.04)
    save(fig, "fig11_seasonal")


# ----------------------------------------------------------------- figure 10
def fig10() -> None:
    preds = load_predictions()
    folds = ["holdout_2016_2025", "wf1_2011_2013", "wf2_2014_2016",
             "wf3_2017_2019", "wf4_2020_2022", "wf5_2023_2025"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, target, ylabel, letter in ((axes[0], "rh", "RMSE (percentage points)", "a"),
                                       (axes[1], "tmean", "RMSE (°C)", "b")):
        sub = preds[preds.target == target]
        x = np.arange(len(folds))
        for fam in S.FAMILY_ORDER:
            vals = []
            for f in folds:
                g = sub[(sub.split == f) & (sub.family == fam)]
                best = g.groupby("model").apply(
                    lambda d: rmse(d.y_true, d.y_pred), include_groups=False).min()
                vals.append(float(best))
            ax.plot(x, vals, marker="o", ms=4, lw=1.4, color=S.FAMILY_COLOR[fam], label=fam)
        ax.set_xticks(x)
        ax.set_xticklabels([S.SPLIT_LABEL[f] for f in folds], fontsize=6.2)
        ax.set_ylabel(ylabel)
        ax.set_title(S.TARGET_SHORT[target])
        S.panel_label(ax, letter)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.20), frameon=False)
    fig.suptitle("Best-performing model group by evaluation fold", y=1.04)
    save(fig, "fig08_family_by_fold")


# ----------------------------------------------------------------- figure 11
def fig11() -> None:
    preds = load_predictions()
    meta = P.station_metadata()
    ho = preds[(preds.split == "holdout_2016_2025") & (preds.model == "sarima")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), gridspec_kw={"wspace": 0.42})
    for ax, target, letter, label in ((axes[0], "rh", "a", "RH (percentage points)"),
                                      (axes[1], "tmean", "b", "Temperature (°C)")):
        g = ho[ho.target == target].groupby("station_id").apply(
            lambda d: rmse(d.y_true, d.y_pred), include_groups=False)
        m = meta.set_index("station_id").join(g.rename("rmse"))
        sc = ax.scatter(m["longitude"], m["latitude"], c=m["rmse"], cmap="viridis",
                        s=46, edgecolor="black", linewidth=0.4, zorder=3)
        # Only the two largest errors are labelled: with three, two neighbouring
        # coastal stations produced overlapping text.
        worst = m.nlargest(2, "rmse")
        offsets = [(6, 9), (6, -13)]
        for (sid, row), (dx, dy) in zip(worst.iterrows(), offsets):
            ax.annotate(station_short(row["station"]), (row["longitude"], row["latitude"]),
                        fontsize=5.4, xytext=(dx, dy), textcoords="offset points",
                        ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="0.35",
                                        shrinkA=0, shrinkB=2))
        ax.set_xlim(87.8, 92.6)
        cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label(f"RMSE, {label}", fontsize=6.5)
        cb.ax.tick_params(labelsize=6)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(S.TARGET_SHORT[target])
        S.panel_label(ax, letter)
    fig.suptitle("Station-level forecast error of the SARIMA model, 2016-2025", y=1.02)
    save(fig, "fig10_spatial_error")


def main() -> int:
    for fn in (fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11):
        try:
            fn()
        except Exception as exc:
            print(f"  FAILED {fn.__name__}: {exc}")
    print(f"\n{len(MADE)}/11 figures rebuilt")
    return 0 if len(MADE) == 11 else 1


if __name__ == "__main__":
    sys.exit(main())
