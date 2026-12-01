"""Readers for the BMD monthly climate reports.

Each source file is a single-column CSV whose values are tab-delimited text with a
title line, a header line and data rows. Two properties of the archive are handled
here: the solar-radiation file stores three decade rows per month and uses month
names, and station labels carry a numeric identifier in parentheses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "data_monlty_bd_climate_data"

MONTH_NAMES = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}

_ID_RE = re.compile(r"\((\d+)\)\s*$")


@dataclass(frozen=True)
class VariableSpec:
    """Static description of one source file."""

    key: str
    filename: str
    value_name: str
    unit: str
    has_decade: bool = False
    #: physically admissible range, used for flagging only (never for dropping)
    bounds: tuple[float, float] = (-np.inf, np.inf)


#: Registered source files. Row counts are asserted in the data contract so a
#: silently replaced or truncated file cannot slip through unnoticed.
SPECS: dict[str, VariableSpec] = {
    "rh": VariableSpec("rh", "Humidity_Report.csv", "rh", "%", bounds=(0, 100)),
    "tmax": VariableSpec("tmax", "Maximum_Temperature_Report.csv", "tmax", "degC", bounds=(-5, 60)),
    "tmin": VariableSpec("tmin", "Minimum_Temperature_Report.csv", "tmin", "degC", bounds=(-5, 60)),
    "rain": VariableSpec("rain", "Rainfall_Report.csv", "rain", "mm", bounds=(0, 5000)),
    "cloud": VariableSpec("cloud", "Cloud_Cover_Report.csv", "cloud", "octas", bounds=(0, 8)),
    "wind": VariableSpec("wind", "WindSpeed_Report.csv", "wind", "m_s", bounds=(0, 50)),
    "sun": VariableSpec("sun", "Sunshine_Report.csv", "sun", "hours", bounds=(0, 16)),
    "solrad": VariableSpec("solrad", "Solar_Radiation_Report.csv", "solrad", "W_m2", has_decade=True, bounds=(0, 400)),
}


def _read_raw(path: Path) -> tuple[str, list[str], list[list[str]]]:
    """Split a BMD report into title, header tokens, and data rows."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"{path.name}: fewer than 3 non-empty lines")
    title = lines[0].strip()
    header = [h.strip() for h in lines[1].split("\t")]
    rows = [ln.split("\t") for ln in lines[2:]]
    return title, header, rows


def _station_id(label: str) -> int:
    """Extract the numeric station id from ``"Dinajpur (10120)"`` or ``"41850"``."""
    label = label.strip()
    m = _ID_RE.search(label)
    if m:
        return int(m.group(1))
    if label.isdigit():
        return int(label)
    raise ValueError(f"cannot parse station id from {label!r}")


def _month_number(token: str) -> int:
    token = token.strip()
    if token.lower() in MONTH_NAMES:
        return MONTH_NAMES[token.lower()]
    return int(token)


def read_variable(key: str, raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict]:
    """Read one source file and return (tidy frame, metadata).

    The tidy frame is one row per ``(station_id, year, month)``; for the solar
    file the decade rows are averaged first and the number of contributing
    decades is kept as ``n_decade``.
    """
    spec = SPECS[key]
    path = raw_dir / spec.filename
    title, header, rows = _read_raw(path)

    expected = ["SL.", "Station", "Year", "Month"]
    if spec.has_decade:
        expected = ["SL.", "Station", "Year", "Month", "Decade"]
    if header[: len(expected)] != expected:
        raise ValueError(f"{path.name}: unexpected header {header}")

    ncol = len(header)
    bad = [i for i, r in enumerate(rows) if len(r) != ncol]
    if bad:
        raise ValueError(f"{path.name}: {len(bad)} rows with wrong field count, first at data row {bad[0]}")

    frame = pd.DataFrame(rows, columns=header)
    out = pd.DataFrame(
        {
            "station": frame["Station"].str.strip(),
            "year": pd.to_numeric(frame["Year"], errors="coerce"),
            "month": frame["Month"].map(_month_number),
            "value": pd.to_numeric(frame[header[-1]], errors="coerce"),
        }
    )
    out.insert(0, "station_id", out["station"].map(_station_id))

    if out["year"].isna().any() or out["month"].isna().any():
        raise ValueError(f"{path.name}: unparseable year/month in {int(out['year'].isna().sum())} rows")

    if spec.has_decade:
        out["n_decade"] = frame["Decade"].astype(int).values
        keep = ["station_id", "station", "year", "month"]
        agg = out.groupby(keep, as_index=False).agg(
            value=("value", "mean"), n_decade=("n_decade", "size")
        )
        out = agg

    meta = {
        "key": key,
        "filename": spec.filename,
        "title": title,
        "unit": spec.unit,
        "raw_rows": len(rows),
        "tidy_rows": len(out),
        "n_stations": int(out["station_id"].nunique()),
        "year_min": int(out["year"].min()),
        "year_max": int(out["year"].max()),
        "n_missing_value": int(out["value"].isna().sum()),
        "n_duplicate_keys": int(out.duplicated(["station_id", "year", "month"]).sum()),
    }
    return out, meta


def read_all(raw_dir: Path = RAW_DIR) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Read every registered variable; return tidy frames keyed by variable."""
    frames, metas = {}, []
    for key in SPECS:
        frame, meta = read_variable(key, raw_dir)
        frames[key] = frame
        metas.append(meta)
    return frames, metas


def build_wide_panel(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge tidy frames into one wide station-month panel."""
    base = None
    for key, frame in frames.items():
        tidy = frame.rename(columns={"value": key})[
            ["station_id", "station", "year", "month", key, *(["n_decade"] if "n_decade" in frame else [])]
        ]
        if "n_decade" in tidy:
            tidy = tidy.rename(columns={"n_decade": f"{key}_n_decade"})
        base = tidy if base is None else base.merge(
            tidy, on=["station_id", "station", "year", "month"], how="outer"
        )
    panel = base.copy()
    panel["date"] = pd.to_datetime(
        dict(year=panel["year"], month=panel["month"], day=1)
    )
    panel = panel.sort_values(["station_id", "date"]).reset_index(drop=True)
    return panel


def station_table(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Station metadata from ``station_coordinates.csv``."""
    path = raw_dir.parent / "station_coordinates.csv"
    df = pd.read_csv(path)
    df["station_id"] = df["station_id"].astype(int)
    df = df.rename(columns={"station": "station_label"})
    return df
