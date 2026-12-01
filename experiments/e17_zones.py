"""E17 - three-zone comparison: coastal, inland plain, and hill.

Produces Table 10 (zone characteristics), Table 11 (error by zone) and Figure 12.
Zone membership is defined in ``bdclimate.zones``; all quantities are computed
per station and then summarised by zone, so a zone with more stations cannot
dominate through sample size.

Run: python experiments/e17_zones.py
"""
from __future__ import annotations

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

from bdclimate import figstyle as S, panel as P, zones as Z  # noqa: E402

R = ROOT / "results"
FIG = Path(os.environ.get("FIG_DIR", R / "figures"))
FIG.mkdir(parents=True, exist_ok=True)
TAB = R / "tables"
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def zone_climatology(pa: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics per zone, computed per station then averaged."""
    rows = []
    for zone in Z.ZONE_ORDER:
        sub = pa[pa.zone == zone]
        ids = sub.station_id.unique()
        amp_rh, amp_t, sd_rh, sd_t = [], [], [], []
        for sid in ids:
            g = sub[sub.station_id == sid]
            clim = g.groupby("month")[["rh", "tmean"]].mean()
            amp_rh.append(clim["rh"].max() - clim["rh"].min())
            amp_t.append(clim["tmean"].max() - clim["tmean"].min())
            sd_rh.append(g.groupby("month")["rh"].std().median())
            sd_t.append(g.groupby("month")["tmean"].std().median())
        rows.append({
            "zone": zone,
            "stations": len(ids),
            "rh_mean": sub["rh"].mean(),
            "t_mean": sub["tmean"].mean(),
            "rain_mean": sub["rain"].mean(),
            "rh_amplitude": float(np.median(amp_rh)),
            "t_amplitude": float(np.median(amp_t)),
            "rh_interannual_sd": float(np.median(sd_rh)),
            "t_interannual_sd": float(np.median(sd_t)),
        })
    return pd.DataFrame(rows)


def zone_errors(preds: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Median and range of per-station RMSE within each zone."""
    rows = []
    for zone in Z.ZONE_ORDER:
        for target in ("rh", "tmean"):
            for model in models:
                g = preds[(preds.zone == zone) & (preds.target == target) & (preds.model == model)]
                if g.empty:
                    continue
                per_station = g.groupby("station_id").apply(
                    lambda d: float(np.sqrt(np.mean((d.y_pred - d.y_true) ** 2))),
                    include_groups=False)
                rows.append({
                    "zone": zone, "target": target, "model": model,
                    "median_rmse": float(per_station.median()),
                    "min_rmse": float(per_station.min()),
                    "max_rmse": float(per_station.max()),
                    "n_stations": int(len(per_station)),
                })
    return pd.DataFrame(rows)


def md(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    pa = pd.read_parquet(ROOT / "data" / "processed" / "panel_A.parquet")
    pa["tmean"] = (pa["tmax"] + pa["tmin"]) / 2
    pa["zone"] = pa["station_id"].map(Z.ZONE)
    check("every panel station has a zone", bool(pa["zone"].notna().all()))
    check("zones partition the 22 stations",
          sum(pa.groupby("zone")["station_id"].nunique()) == 22,
          str(pa.groupby("zone")["station_id"].nunique().to_dict()))

    clim = zone_climatology(pa)
    clim.to_csv(R / "metrics" / "e17_zone_climatology.csv", index=False)
    print("\n" + clim.round(2).to_string(index=False))

    preds = []
    for f in ("e3_baselines", "e4_gbm", "e5_dl"):
        d = pd.read_parquet(R / "predictions" / f"{f}.parquet")
        if "seed" in d.columns:
            d = d.groupby(["split", "target", "station_id", "date", "model"], as_index=False).agg(
                y_true=("y_true", "mean"), y_pred=("y_pred", "mean"))
        preds.append(d)
    preds = pd.concat(preds, ignore_index=True)
    preds["zone"] = preds["station_id"].map(Z.ZONE)

    models = ["climatology", "sarima", "xgboost", "cnn_lstm"]
    err = zone_errors(preds, models)
    err.to_csv(R / "metrics" / "e17_zone_errors.csv", index=False)
    wide = err.pivot_table(index=["target", "model"], columns="zone", values="median_rmse")
    print("\nmedian per-station RMSE by zone\n", wide.round(2).to_string())

    # ---------- the ranking must hold inside every zone --------------------
    for target in ("rh", "tmean"):
        sub = err[err.target == target].pivot(index="zone", columns="model", values="median_rmse")
        for zone in Z.ZONE_ORDER:
            row = sub.loc[zone]
            check(f"{target}/{zone}: SARIMA beats climatology", row["sarima"] < row["climatology"],
                  f"{row['sarima']:.2f} vs {row['climatology']:.2f}")
            check(f"{target}/{zone}: SARIMA beats CNN-LSTM", row["sarima"] < row["cnn_lstm"],
                  f"{row['sarima']:.2f} vs {row['cnn_lstm']:.2f}")

    # coastal should be easiest and hill hardest for humidity
    rh = err[(err.target == "rh") & (err.model == "sarima")].set_index("zone")["median_rmse"]
    check("RH: coastal error lowest, hill highest",
          bool(rh["Coastal"] < rh["Inland"] < rh["Hill"]),
          f"Coastal {rh['Coastal']:.2f}, Inland {rh['Inland']:.2f}, Hill {rh['Hill']:.2f}")

    # error should track seasonal amplitude
    amp = clim.set_index("zone")["rh_amplitude"]
    r = float(np.corrcoef(amp.reindex(rh.index), rh)[0, 1])
    print(f"   correlation between RH seasonal amplitude and RH error across zones: r={r:.2f}")

    # ---------- figure ------------------------------------------------------
    meta = P.station_metadata()
    meta["zone"] = meta["station_id"].map(Z.ZONE)
    fig = plt.figure(figsize=(7.6, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.0, 1.0], wspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    markers = {"Coastal": "o", "Inland": "s", "Hill": "^"}
    for zone in Z.ZONE_ORDER:
        sub = meta[meta.zone == zone]
        ax.scatter(sub["longitude"], sub["latitude"], marker=markers[zone], s=38,
                   color=Z.ZONE_COLOR[zone], edgecolor="black", linewidth=0.4, label=zone, zorder=3)
    # Zone membership is given by marker shape and is stated in the caption, so no
    # legend or floating label is needed over the map.
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Station zones")
    S.panel_label(ax, "a")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Station zones")
    S.panel_label(ax, "a")

    for k, (target, ylabel, letter) in enumerate((
            ("rh", "RMSE (percentage points)", "b"),
            ("tmean", "RMSE (°C)", "c"))):
        ax = fig.add_subplot(gs[0, k + 1])
        sub = err[err.target == target].pivot(index="zone", columns="model", values="median_rmse")
        sub = sub.reindex(Z.ZONE_ORDER)
        x = np.arange(len(Z.ZONE_ORDER))
        w = 0.2
        for i, m in enumerate(models):
            ax.bar(x + (i - 1.5) * w, sub[m], w, color=S.FAMILY_COLOR[S.FAMILY_OF[m]],
                   edgecolor="white", linewidth=0.4, label=S.MODEL_LABEL[m])
        ax.set_xticks(x)
        ax.set_xticklabels([f"{z}\n(n={int(clim.set_index('zone').loc[z, 'stations'])})"
                            for z in Z.ZONE_ORDER], fontsize=6.5)
        ax.set_ylabel(ylabel)
        ax.set_title(S.TARGET_SHORT[target])
        S.panel_label(ax, letter)
    axes = fig.axes
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.suptitle("Forecast error across coastal, inland and hill zones", y=1.02)
    S.save(fig, FIG / "fig15_zones.png")
    print("  wrote fig12_zones.png")

    # ---------- tables ------------------------------------------------------
    t10 = clim.copy()
    t10["zone"] = t10["zone"].astype(str) + " (" + t10["stations"].astype(str) + ")"
    t10 = t10.drop(columns=["stations"])
    t10.columns = ["zone (stations)", "Mean RH (%)", "Mean temperature (°C)", "Mean rainfall (mm)",
                   "RH seasonal amplitude (%)", "Temperature amplitude (°C)",
                   "RH interannual SD (%)", "Temperature interannual SD (°C)"]

    rows = []
    for target, label in (("rh", "RH"), ("tmean", "Temperature")):
        for model in models:
            block = err[(err.target == target) & (err.model == model)].set_index("zone")
            rows.append({"target": label, "model": S.MODEL_LABEL[model],
                         "Coastal": f"{block.loc['Coastal','median_rmse']:.2f} "
                                    f"({block.loc['Coastal','min_rmse']:.2f}-{block.loc['Coastal','max_rmse']:.2f})",
                         "Inland": f"{block.loc['Inland','median_rmse']:.2f} "
                                   f"({block.loc['Inland','min_rmse']:.2f}-{block.loc['Inland','max_rmse']:.2f})",
                         "Hill": f"{block.loc['Hill','median_rmse']:.2f} "
                                 f"({block.loc['Hill','min_rmse']:.2f}-{block.loc['Hill','max_rmse']:.2f})"})
    t11 = pd.DataFrame(rows)

    text = ["### Table 10. Zone characteristics", "", md(t10), "",
            "### Table 11. Forecast error by zone (median per-station RMSE, range in brackets)", "",
            md(t11), "",
            "### Checks", "", "| check | result | detail |", "|---|---|---|"]
    text += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in CHECKS]
    (TAB / "e17_zones.md").write_text("\n".join(text), encoding="utf-8")
    print(f"\nwrote {TAB / 'e17_zones.md'}")

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    print(f"checks: {len(CHECKS)-n_fail}/{len(CHECKS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
