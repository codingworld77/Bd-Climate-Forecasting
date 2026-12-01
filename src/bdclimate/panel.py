"""Panel construction: station metadata, completeness and analysis windows.

Panel A holds stations with all six core variables present in every month of
1981-2025. Stations with missing blocks are excluded rather than imputed; Panel B
retains those at 95 % coverage or better with the gaps masked.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

YEAR_START = 1981
YEAR_END = 2025
MONTHS_EXPECTED = (YEAR_END - YEAR_START + 1) * 12  # 540

CORE_VARS = ["rh", "tmax", "tmin", "rain", "cloud", "wind"]
SUPPLEMENTARY_VARS = ["solrad", "sun"]

#: Administrative division per BMD station.
#: Curated by district (BMD station names are districts/towns). Emergent WMO
#: ids added in 2024 carry no district and are marked "unknown".
STATION_DIVISION: dict[int, str] = {
    10120: "Rangpur",       # Dinajpur
    10208: "Rangpur",       # Rangpur
    41858: "Rangpur",       # Syedpur (Nilphamari)
    10320: "Rajshahi",      # Rajshahi
    10408: "Rajshahi",      # Bogra
    10910: "Rajshahi",      # Ishurdi (Pabna)
    41926: "Khulna",        # Chuadanga
    10609: "Mymensingh",    # Mymensingh
    10705: "Sylhet",        # Sylhet
    10724: "Sylhet",        # Srimongal (Moulvibazar)
    11111: "Dhaka",         # Dhaka
    11505: "Dhaka",         # Faridpur
    11513: "Dhaka",         # Madaripur
    41909: "Dhaka",         # Tangail
    11407: "Khulna",        # Jessore
    11604: "Khulna",        # Khulna
    11610: "Khulna",        # Satkhira
    41958: "Khulna",        # Mongla (Bagerhat)
    11704: "Barishal",      # Barisal
    11706: "Barishal",      # Bhola
    12103: "Barishal",      # Patuakhali
    12110: "Barishal",      # Khepupara
    11313: "Chattogram",    # Comilla
    11316: "Chattogram",    # Chandpur
    11805: "Chattogram",    # Feni
    11809: "Chattogram",    # M. Court (Noakhali)
    11814: "Chattogram",    # Hatiya
    11912: "Chattogram",    # Sitakunda
    11916: "Chattogram",    # Sandwip
    11921: "Chattogram",    # Chittagong
    11925: "Chattogram",    # Kutubdia
    11927: "Chattogram",    # Cox's Bazar
    11929: "Chattogram",    # Teknaf
    12007: "Chattogram",    # Rangamati
    41977: "Chattogram",    # Ambagan (Chittagong)
    41850: "unknown", 41851: "unknown", 41856: "unknown", 41881: "unknown",
    41888: "unknown", 41897: "unknown", 41927: "unknown", 41938: "unknown",
}


@dataclass(frozen=True)
class PanelSpec:
    """A named station panel with its admissible variables."""

    name: str
    station_ids: tuple[int, ...]
    variables: tuple[str, ...]
    year_start: int = YEAR_START
    year_end: int = YEAR_END

    @property
    def n_months(self) -> int:
        return (self.year_end - self.year_start + 1) * 12


def load_panel() -> pd.DataFrame:
    """Wide station-month panel produced by E0."""
    path = PROCESSED / "panel_wide.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run experiments/e0_parse.py first")
    return pd.read_parquet(path)


def window(df: pd.DataFrame, year_start: int = YEAR_START, year_end: int = YEAR_END) -> pd.DataFrame:
    return df[df["year"].between(year_start, year_end)].copy()


def completeness(df: pd.DataFrame, variables: list[str] | None = None) -> pd.DataFrame:
    """Months observed per station per variable inside the window.

    Assumes ``df`` is already restricted to the window. Returns a frame indexed
    by station_id with one column per variable, plus ``months_present`` and
    ``min_coverage``.
    """
    variables = variables or CORE_VARS
    counts = df.groupby("station_id")[variables].apply(lambda d: d.notna().sum())
    counts["months_present"] = df.groupby("station_id").size()
    counts["min_coverage"] = counts[variables].min(axis=1)
    return counts


def select_complete_stations(df: pd.DataFrame, variables: list[str] | None = None) -> list[int]:
    """Stations with every core variable observed in every month of the window."""
    variables = variables or CORE_VARS
    counts = completeness(df, variables)
    ok = (counts["months_present"] == MONTHS_EXPECTED) & (counts[variables] == MONTHS_EXPECTED).all(axis=1)
    return sorted(int(s) for s in counts.index[ok])


def build_panel_spec(df: pd.DataFrame, name: str = "A", min_ratio: float = 1.0) -> PanelSpec:
    """Panel with stations whose worst core-variable coverage is at least ``min_ratio``."""
    counts = completeness(df)
    keep = counts["min_coverage"] >= np.floor(MONTHS_EXPECTED * min_ratio)
    return PanelSpec(name, tuple(sorted(int(s) for s in counts.index[keep])), tuple(CORE_VARS))


def station_metadata() -> pd.DataFrame:
    """Station labels, coordinates and division, one row per station."""
    panel = load_panel()
    labels = panel[["station_id", "station"]].drop_duplicates()
    coords = pd.read_parquet(PROCESSED / "stations.parquet")[
        ["station_id", "latitude", "longitude"]
    ].drop_duplicates("station_id")
    meta = labels.merge(coords, on="station_id", how="left")
    meta["division"] = meta["station_id"].map(STATION_DIVISION).fillna("unknown")
    return meta.sort_values("station_id").reset_index(drop=True)


def balanced_matrix(panel: pd.DataFrame, spec: PanelSpec) -> pd.DataFrame:
    """Return the panel restricted to ``spec`` and asserted balanced.

    The caller gets a frame sorted by (station_id, date) with no gaps, which is
    the precondition for building lag features without silent misalignment.
    """
    sub = panel[
        panel["station_id"].isin(spec.station_ids)
        & panel["year"].between(spec.year_start, spec.year_end)
    ].copy()
    if sub.duplicated(["station_id", "date"]).any():
        raise ValueError("duplicate station-date rows in panel")
    counts = sub.groupby("station_id").size()
    if not (counts == spec.n_months).all():
        off = counts[counts != spec.n_months]
        raise ValueError(f"panel {spec.name} not balanced: {off.to_dict()}")
    for var in spec.variables:
        if sub[var].isna().any():
            n = int(sub[var].isna().sum())
            raise ValueError(f"panel {spec.name}: {n} missing values in {var}")
    return sub.sort_values(["station_id", "date"]).reset_index(drop=True)
