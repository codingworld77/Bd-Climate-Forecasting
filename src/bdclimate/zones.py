"""Physiographic classification of the analysis stations (coastal, inland, hill)."""

from __future__ import annotations

ZONE: dict[int, str] = {
    # Chittagong Hill Tracts and the Sylhet hills
    12007: "Hill",      # Rangamati
    10724: "Hill",      # Srimongal (Moulvibazar)
    # Bay of Bengal shore, Meghna estuary and offshore islands
    11610: "Coastal",   # Satkhira
    11704: "Coastal",   # Barisal
    11706: "Coastal",   # Bhola
    11814: "Coastal",   # Hatiya
    11912: "Coastal",   # Sitakunda
    11921: "Coastal",   # Chittagong
    12103: "Coastal",   # Patuakhali
    12110: "Coastal",   # Khepupara
    # interior plain
    10208: "Inland", 10320: "Inland", 10408: "Inland", 10609: "Inland",
    10705: "Inland", 10910: "Inland", 11111: "Inland", 11313: "Inland",
    11316: "Inland", 11407: "Inland", 11505: "Inland", 11513: "Inland",
}

ZONE_ORDER = ["Coastal", "Inland", "Hill"]

ZONE_COLOR = {"Coastal": "#1B6CA8", "Inland": "#B9770E", "Hill": "#2E7D32"}

ZONE_DESCRIPTION = {
    "Coastal": "Bay of Bengal shore, Meghna estuary and offshore islands",
    "Inland": "Interior plain",
    "Hill": "Chittagong Hill Tracts and Sylhet hills",
}


def zone_of(station_id: int) -> str:
    return ZONE.get(int(station_id), "Unknown")
