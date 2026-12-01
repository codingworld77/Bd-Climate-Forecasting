"""E0 - parse the BMD reports, verify the data contract and write the panel.

Run: python experiments/e0_parse.py

Every check prints PASS or FAIL and the script exits non-zero on failure.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdclimate import io  # noqa: E402

INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
for d in (INTERIM, PROCESSED, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

# Data-contract row counts observed on 2026-11-30 from the raw files.
EXPECTED_RAW_ROWS = {
    "rh": 25594, "tmax": 26062, "tmin": 26063, "rain": 39216,
    "cloud": 25672, "wind": 24156, "sun": 18660, "solrad": 54311,
}

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def main() -> int:
    frames, metas = io.read_all()

    print("\n--- parsed files ---")
    for meta in metas:
        print(
            f"{meta['key']:7s} rows={meta['raw_rows']:6d} tidy={meta['tidy_rows']:6d} "
            f"stations={meta['n_stations']:3d} years={meta['year_min']}-{meta['year_max']} "
            f"unit={meta['unit']}"
        )

    # --- 1. data contract: row counts unchanged -----------------------------
    for key, expected in EXPECTED_RAW_ROWS.items():
        got = next(m["raw_rows"] for m in metas if m["key"] == key)
        check(f"row count {key}", got == expected, f"expected {expected}, got {got}")

    # --- 2. key integrity ---------------------------------------------------
    for key, frame in frames.items():
        dup = int(frame.duplicated(["station_id", "year", "month"]).sum())
        check(f"unique station-month {key}", dup == 0, f"{dup} duplicates")

    # --- 3. calendar domain -------------------------------------------------
    for key, frame in frames.items():
        in_domain = frame["month"].between(1, 12).all() and frame["year"].between(1950, 2025).all()
        check(f"calendar domain {key}", bool(in_domain))

    # --- 4. physical bounds (flag count only; never drop) -------------------
    for key, frame in frames.items():
        lo, hi = io.SPECS[key].bounds
        v = frame["value"]
        n_bad = int(((v < lo) | (v > hi)).sum())
        n_na = int(v.isna().sum())
        check(f"bounds {key}", n_bad == 0 and n_na == 0, f"{n_bad} out-of-range, {n_na} missing")

    # --- 5. station label <-> id is one-to-one ------------------------------
    for key, frame in frames.items():
        pairs = frame[["station_id", "station"]].drop_duplicates()
        fine = pairs["station_id"].is_unique and pairs["station"].is_unique
        check(f"station id mapping {key}", fine, f"{len(pairs)} pairs")

    # --- 6. solar decade aggregation ---------------------------------------
    sol = frames["solrad"]
    n_dec = sol["n_decade"].value_counts().to_dict()
    check("solar decades in {1,2,3}", set(n_dec) <= {1, 2, 3}, str(n_dec))
    check(
        "solar coverage near-complete per month",
        (sol["n_decade"] == 3).mean() > 0.99,
        f"{(sol['n_decade'] == 3).mean():.4f} of months have 3 decades",
    )

    # --- 7. independent spot-check against raw text -------------------------
    rng = random.Random(20261130)
    spot_failures = 0
    spot_checked = 0
    for key in ("rh", "tmax", "tmin", "rain", "cloud", "wind", "sun"):
        path = io.RAW_DIR / io.SPECS[key].filename
        lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        header = lines[1].split("\t")
        data = lines[2:]
        idx = {"Station": 1, "Year": 2, "Month": 3, "Value": len(header) - 1}
        frame = frames[key].set_index(["station_id", "year", "month"])
        for line in rng.sample(data, 8):
            cells = line.split("\t")
            sid = io._station_id(cells[idx["Station"]])
            y, m = int(cells[idx["Year"]]), int(cells[idx["Month"]])
            raw_val = float(cells[idx["Value"]])
            parsed = float(frame.loc[(sid, y, m), "value"])
            spot_checked += 1
            if not np.isclose(raw_val, parsed, atol=1e-9):
                spot_failures += 1
                print(f"   spot mismatch {key} {sid} {y}-{m}: raw={raw_val} parsed={parsed}")
    check("independent spot-check (numeric files)", spot_failures == 0, f"{spot_checked} cells checked")

    # solar spot-check: group *all* raw rows by station-month, then sample whole months
    path = io.RAW_DIR / io.SPECS["solrad"].filename
    lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    data = lines[2:]
    groups: dict[tuple[int, int, int], list[tuple[int, float]]] = {}
    for line in data:
        cells = line.split("\t")
        sid = io._station_id(cells[1])
        y, m = int(cells[2]), io._month_number(cells[3])
        groups.setdefault((sid, y, m), []).append((int(cells[4]), float(cells[5])))
    sol_idx = sol.set_index(["station_id", "year", "month"])
    solar_bad = 0
    sample_keys = rng.sample(sorted(groups), 40)
    for key_ in sample_keys:
        sid, y, m = key_
        decades = groups[key_]
        expect = float(np.mean([v for _, v in decades]))
        parsed = float(sol_idx.loc[(sid, y, m), "value"])
        n_parsed = int(sol_idx.loc[(sid, y, m), "n_decade"])
        if not np.isclose(expect, parsed, atol=1e-9) or n_parsed != len(decades):
            solar_bad += 1
            print(f"   solar mismatch {sid} {y}-{m}: decades={decades} parsed={parsed} n={n_parsed}")
    check("independent spot-check (solar decade mean)", solar_bad == 0, f"{len(sample_keys)} complete station-months")

    # where is the month that has only two decades?
    partial = sol[sol["n_decade"] < 3]
    print(f"   months with <3 decades: {len(partial)} -> {partial[['station_id','year','month','n_decade']].to_dict('records')}")

    # --- 8. serial number integrity ----------------------------------------
    for key in frames:
        path = io.RAW_DIR / io.SPECS[key].filename
        lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        sl = [int(ln.split("\t")[0]) for ln in lines[2:]]
        check(f"serial numbers sequential {key}", sl == list(range(1, len(sl) + 1)))

    # --- 9. write artefacts -------------------------------------------------
    for key, frame in frames.items():
        frame.to_parquet(INTERIM / f"{key}.parquet", index=False)

    panel = io.build_wide_panel(frames)
    panel.to_parquet(PROCESSED / "panel_wide.parquet", index=False)

    stations = io.station_table()
    stations.to_parquet(PROCESSED / "stations.parquet", index=False)

    # merge coordinates where available
    merged = panel.merge(stations[["station_id", "latitude", "longitude"]], on="station_id", how="left")
    check(
        "all stations have coordinates",
        bool(merged[["latitude", "longitude"]].notna().all().all()),
        f"{int(merged['latitude'].isna().sum())} station-month rows without coordinates",
    )

    with open(REPORTS / "e0_data_contract.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "metas": metas,
                "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in RESULTS],
                "panel_rows": int(len(panel)),
                "panel_stations": int(panel["station_id"].nunique()),
                "panel_date_min": str(panel["date"].min().date()),
                "panel_date_max": str(panel["date"].max().date()),
            },
            fh,
            indent=2,
        )

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\npanel: {len(panel):,} station-month rows, {panel['station_id'].nunique()} stations, "
          f"{panel['date'].min():%Y-%m} to {panel['date'].max():%Y-%m}")
    print(f"checks: {len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
