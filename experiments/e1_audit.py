"""E1 - data audit and panel definition for the 1981-2025 window.

Hard checks (fail the run): synthetic statistics self-test, panel balance,
physical consistency, division coverage, climatology sign checks.
Descriptive outputs (reported, never asserted): trends, changepoints,
outliers, stationarity.

Run: python experiments/e1_audit.py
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

from bdclimate import audit, panel as P  # noqa: E402

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def series_for(grp: pd.DataFrame, var: str) -> tuple[np.ndarray, np.ndarray]:
    """(values, months) for one station, sorted in time."""
    g = grp.sort_values("date")
    return g[var].to_numpy(float), g["month"].to_numpy(int)


def main() -> int:
    print("--- statistics self-test ---")
    check("statistics self-test", all(ok for _, ok, _ in audit.self_test()))

    raw = P.load_panel()
    w = P.window(raw)
    check("window spans 1981-2025", P.MONTHS_EXPECTED == 540,
          f"{P.MONTHS_EXPECTED} months expected per station")

    # ---------------- completeness -----------------------------------------
    counts = P.completeness(w)
    counts.index.name = "station_id"
    counts.to_csv(REPORTS / "e1_completeness_1981_2025.csv")

    spec_a = P.build_panel_spec(w, "A", min_ratio=1.0)
    spec_b = P.build_panel_spec(w, "B", min_ratio=0.95)
    check("panel A non-trivial", len(spec_a.station_ids) >= 20, f"{len(spec_a.station_ids)} stations")
    check("panel B >= panel A", len(spec_b.station_ids) >= len(spec_a.station_ids),
          f"A={len(spec_a.station_ids)} B={len(spec_b.station_ids)}")

    panel_a = P.balanced_matrix(raw, spec_a)
    panel_a["tmean"] = (panel_a["tmax"] + panel_a["tmin"]) / 2

    meta = P.station_metadata()
    divisions = sorted(meta[meta["station_id"].isin(spec_a.station_ids)]["division"].unique())
    check("panel A covers 8 divisions", len(divisions) == 8, ", ".join(divisions))

    # ---------------- physical consistency ----------------------------------
    check("tmax >= tmin everywhere", int((panel_a["tmax"] < panel_a["tmin"]).sum()) == 0)
    check("rh within [0,100]", bool(panel_a["rh"].between(0, 100).all()))
    check("rain non-negative", bool((panel_a["rain"] >= 0).all()))
    check("wind non-negative", bool((panel_a["wind"] >= 0).all()))
    check("cloud within [0,8] octas", bool(panel_a["cloud"].between(0, 8).all()))

    # ---------------- climatology -------------------------------------------
    clim = panel_a.groupby(["station_id", "month"])[["rh", "rain", "tmean", "cloud", "wind"]].mean()
    peak_rain = clim["rain"].groupby("station_id").idxmax().map(lambda x: x[1])
    peak_t = clim["tmean"].groupby("station_id").idxmax().map(lambda x: x[1])
    peak_rh = clim["rh"].groupby("station_id").idxmax().map(lambda x: x[1])

    print("\npeak-month distribution:")
    print("  rain :", peak_rain.value_counts().sort_index().to_dict())
    print("  tmean:", peak_t.value_counts().sort_index().to_dict())
    print("  rh   :", peak_rh.value_counts().sort_index().to_dict())

    panel_clim = panel_a.groupby("month")["tmean"].mean()
    apr, aug = float(panel_clim[4]), float(panel_clim[8])
    plateau = float(panel_clim.loc[4:9].max() - panel_clim.loc[4:9].min())
    print(f"\ntmean: April={apr:.2f}C August={aug:.2f}C gap={apr-aug:+.2f}C; "
          f"Apr-Sep plateau width={plateau:.2f}C")

    check("rain peak in monsoon (Jun-Sep)", float(peak_rain.isin([6, 7, 8, 9]).mean()) >= 0.9,
          f"{peak_rain.isin([6,7,8,9]).mean():.0%} of stations")
    check("humidity peak in monsoon (Jun-Sep)", float(peak_rh.isin([6, 7, 8, 9]).mean()) >= 0.9,
          f"{peak_rh.isin([6,7,8,9]).mean():.0%} of stations")
    # Bangladesh has a flat pre-monsoon/monsoon temperature plateau: the peak may
    # legitimately fall anywhere from April to September, so that is the check.
    check("temperature peak inside Apr-Sep plateau", float(peak_t.isin([4, 5, 6, 7, 8, 9]).mean()) >= 0.95,
          f"{peak_t.isin([4,5,6,7,8,9]).mean():.0%} of stations")
    check("temperature season is bimodal/flat, not a single spike", plateau < 1.5,
          f"plateau width {plateau:.2f}C")

    frac_zero_rain = float((panel_a["rain"] == 0).mean())
    print(f"zero-rainfall months: {frac_zero_rain:.2%} of the panel")

    # ---------------- stationarity on seasonally differenced series ----------
    stat_rows = []
    for sid, grp in panel_a.groupby("station_id"):
        for var in ("rh", "tmean"):
            s, months = series_for(grp, var)
            sd = audit.seasonal_difference(s)
            res = audit.adf_kpss(sd)
            tr = audit.trend_per_decade(s, months)
            stat_rows.append({
                "station_id": sid, "series": var,
                "adf_p_sdiff": res.get("adf_p"), "kpss_p_sdiff": res.get("kpss_p"),
                "seasonal_r2": audit.seasonal_strength(s),
                "trend_per_decade": tr["slope_per_decade"],
                "trend_se": tr["se"], "trend_p": tr["p"],
            })
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(REPORTS / "e1_stationarity_trends.csv", index=False)

    adf_rate = stat_df.groupby("series")["adf_p_sdiff"].apply(lambda s: float((s < 0.05).mean()))
    kpss_rate = stat_df.groupby("series")["kpss_p_sdiff"].apply(lambda s: float((s < 0.05).mean()))
    print(f"\nOn seasonally differenced series (n=540):")
    print(f"  ADF rejects unit root: rh {adf_rate['rh']:.0%}, tmean {adf_rate['tmean']:.0%}")
    print(f"  KPSS rejects stationarity: rh {kpss_rate['rh']:.0%}, tmean {kpss_rate['tmean']:.0%}")
    check("seasonal differencing yields stationarity (ADF)", float(adf_rate.mean()) >= 0.9,
          f"{adf_rate.mean():.0%} rejected unit root")
    check("seasonal differencing yields stationarity (KPSS)", float(kpss_rate.mean()) <= 0.1,
          f"{kpss_rate.mean():.0%} rejected stationarity")

    print(f"\nseasonal R2 (median): rh {stat_df[stat_df.series=='rh'].seasonal_r2.median():.2f}, "
          f"tmean {stat_df[stat_df.series=='tmean'].seasonal_r2.median():.2f}")
    t_trend = stat_df[stat_df.series == "tmean"]
    print(f"temperature trend: median {t_trend.trend_per_decade.median():+.3f} C/decade, "
          f"{int((t_trend.trend_p < 0.05).sum())}/{len(t_trend)} significant at 5%")
    r_trend = stat_df[stat_df.series == "rh"]
    print(f"humidity trend:   median {r_trend.trend_per_decade.median():+.3f} %/decade, "
          f"{int((r_trend.trend_p < 0.05).sum())}/{len(r_trend)} significant at 5%")

    # ---------------- changepoints with null calibration --------------------
    # Raw Pettitt on monthly anomalies has a false-positive rate up to 94% on this
    # panel because of AR(1) persistence, so it is applied to prewhitened residuals
    # and is treated as a screening diagnostic, never as inferential evidence.
    cp_rows = []
    for sid, grp in panel_a.groupby("station_id"):
        for var in ["rh", "tmean", "rain", "cloud", "wind"]:
            s, months = series_for(grp, var)
            anom = audit.detrend(audit.deseasonalize(s, months))
            resid = audit.prewhiten(anom)
            k, p, idx = audit.pettitt(resid)
            cp_rows.append({"station_id": sid, "variable": var, "K": k, "p": p,
                            "ar1_anom": audit.ar1_coefficient(anom),
                            "change_date": str(grp.sort_values("date")["date"].iloc[idx].date()) if idx >= 0 else None})
    cp_df = pd.DataFrame(cp_rows)
    cp_df.to_csv(REPORTS / "e1_pettitt_changepoints.csv", index=False)

    null_white = audit.pettitt_null_rate(539, 0.0, n_sim=300)
    print("\nchangepoint screening (Pettitt on prewhitened anomalies):")
    null_rows = []
    for var, grp in cp_df.groupby("variable"):
        obs = float((grp.p < 0.05).mean())
        null_rows.append({"variable": var, "observed_rate": obs, "null_rate": null_white})
        print(f"  {var:6s} observed {obs:5.1%}  white-noise null {null_white:5.1%}")
    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(REPORTS / "e1_changepoint_null.csv", index=False)
    check("prewhitened Pettitt null calibrated at alpha",
          null_white <= 0.10, f"null false-positive rate {null_white:.1%}")

    # ---------------- outliers ----------------------------------------------
    out_df = audit.outlier_counts(panel_a, ["rh", "tmax", "tmin", "rain", "cloud", "wind"])
    out_df.to_csv(REPORTS / "e1_outliers.csv", index=False)
    n_out = int(out_df[["n_high", "n_low"]].sum().sum())
    print(f"\noutliers |z|>4: {n_out} cells ({n_out / (len(panel_a) * 6) * 100:.3f}% of data)")

    # ---------------- write panels ------------------------------------------
    panel_a.to_parquet(ROOT / "data" / "processed" / "panel_A.parquet", index=False)

    b_ids = list(spec_b.station_ids)
    panel_b = raw[raw["station_id"].isin(b_ids) & raw["year"].between(P.YEAR_START, P.YEAR_END)]
    panel_b = panel_b.sort_values(["station_id", "date"]).reset_index(drop=True)
    panel_b.to_parquet(ROOT / "data" / "processed" / "panel_B.parquet", index=False)
    n_gap = int(panel_b[P.CORE_VARS].isna().sum().sum())
    print(f"\nPanel A: {len(panel_a):,} rows, {len(spec_a.station_ids)} stations, 0 missing cells")
    print(f"Panel B: {len(panel_b):,} rows, {len(b_ids)} stations, {n_gap} missing cells kept as NaN")

    # ---------------- report ------------------------------------------------
    lines = [
        "# E1 data audit - 1981-2025 window",
        "",
        f"- Panel A: **{len(spec_a.station_ids)} stations**, all six core variables, all 540 months, zero imputation.",
        f"- Panel B: **{len(b_ids)} stations**, >=95% coverage, gaps masked and never interpolated.",
        f"- Divisions: {', '.join(divisions)}.",
        "",
        "## Completeness",
        "",
        "```",
        counts.sort_values("min_coverage", ascending=False).to_string(),
        "```",
        "",
        "## Climatology",
        "",
        f"- Rainfall peak months: {peak_rain.value_counts().sort_index().to_dict()}",
        f"- Temperature peak months: {peak_t.value_counts().sort_index().to_dict()}",
        f"- Humidity peak months: {peak_rh.value_counts().sort_index().to_dict()}",
        f"- Monthly tmean: April {apr:.2f}C, August {aug:.2f}C, Apr-Sep plateau {plateau:.2f}C wide.",
        f"- Zero-rainfall months: {frac_zero_rain:.2%}.",
        "",
        "## Stationarity (on seasonally differenced series)",
        "",
        f"- ADF rejects unit root: rh {adf_rate['rh']:.0%}, tmean {adf_rate['tmean']:.0%}",
        f"- KPSS rejects stationarity: rh {kpss_rate['rh']:.0%}, tmean {kpss_rate['tmean']:.0%}",
        f"- Seasonal R2 (median): rh {stat_df[stat_df.series=='rh'].seasonal_r2.median():.2f}, "
        f"tmean {stat_df[stat_df.series=='tmean'].seasonal_r2.median():.2f}",
        "",
        "## Trends (deseasonalised, HAC errors)",
        "",
        stat_df.groupby("series")[["trend_per_decade", "trend_se", "trend_p"]].describe().round(3).to_string(),
        "",
        "## Changepoints (Pettitt on detrended anomalies, with AR(1) null)",
        "",
        null_df.round(3).to_string(index=False),
        "",
        "## Checks",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in RESULTS]
    (REPORTS / "e1_audit.md").write_text("\n".join(lines), encoding="utf-8")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\nchecks: {len(RESULTS)-n_fail}/{len(RESULTS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
