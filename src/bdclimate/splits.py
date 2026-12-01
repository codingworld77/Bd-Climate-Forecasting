"""Split definitions: chronological holdout, walk-forward folds and
leave-stations-out folds. Each split returns positional indices into the dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .panel import STATION_DIVISION


@dataclass(frozen=True)
class Split:
    name: str
    kind: str  # "temporal" | "spatial"
    train_idx: np.ndarray
    test_idx: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.train_idx) == 0 or len(self.test_idx) == 0:
            raise ValueError(f"split {self.name}: empty side")
        overlap = np.intersect1d(self.train_idx, self.test_idx)
        if overlap.size:
            raise ValueError(f"split {self.name}: {overlap.size} rows on both sides")


def _arrays(mask: pd.Series) -> np.ndarray:
    return np.flatnonzero(mask.to_numpy())


def temporal_holdout(
    df: pd.DataFrame,
    train_end: tuple[int, int] = (2015, 12),
    test_start: tuple[int, int] = (2016, 1),
) -> Split:
    """Paper-comparable chronological split."""
    year = df["date"].dt.year
    month = df["date"].dt.month
    train_mask = (year < test_start[0]) | ((year == train_end[0]) & (month <= train_end[1]))
    test_mask = ~train_mask
    return Split(
        "holdout_2016_2025", "temporal", _arrays(train_mask), _arrays(test_mask),
        {"train_end": f"{train_end[0]}-{train_end[1]:02d}", "test_start": f"{test_start[0]}-{test_start[1]:02d}"},
    )


def walk_forward_folds(df: pd.DataFrame, n_folds: int = 5, test_years: int = 3,
                       last_year: int = 2025) -> list[Split]:
    """Expanding-origin folds with contiguous, non-overlapping test blocks."""
    blocks = []
    end = last_year
    for _ in range(n_folds):
        start = end - test_years + 1
        blocks.append((start, end))
        end = start - 1
    blocks.reverse()
    if blocks[0][0] <= 1981:
        raise ValueError("not enough history for the requested number of folds")

    splits = []
    for i, (start, end) in enumerate(blocks, start=1):
        year = df["date"].dt.year
        train_mask = year < start
        test_mask = (year >= start) & (year <= end)
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            raise ValueError(f"fold {i} has an empty side")
        splits.append(Split(
            f"wf{i}_{start}_{end}", "temporal", _arrays(train_mask), _arrays(test_mask),
            {"test_start": start, "test_end": end, "train_years": (1981, start - 1)},
        ))
    return splits


def leave_stations_out_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 20261130) -> list[Split]:
    """Assign stations to folds, stratified by administrative division."""
    rng = np.random.default_rng(seed)
    stations = df[["station_id"]].drop_duplicates()["station_id"].to_numpy()
    division = {int(s): STATION_DIVISION.get(int(s), "unknown") for s in stations}

    by_div: dict[str, list[int]] = {}
    for sid in stations:
        by_div.setdefault(division[int(sid)], []).append(int(sid))

    assignment: dict[int, int] = {}
    offset = 0
    for div in sorted(by_div):
        members = sorted(by_div[div])
        rng.shuffle(members)
        for j, sid in enumerate(members):
            assignment[sid] = (offset + j) % n_folds
        offset += len(members)

    splits = []
    sids = df["station_id"].to_numpy()
    for fold in range(n_folds):
        held = {sid for sid, f in assignment.items() if f == fold}
        test_mask = pd.Series(np.isin(sids, list(held)), index=df.index)
        splits.append(Split(
            f"loso{fold + 1}", "spatial", _arrays(~test_mask), _arrays(test_mask),
            {"held_out_stations": sorted(held),
             "held_out_divisions": sorted({division[s] for s in held})},
        ))
    return splits


def fold_summary(split: Split, df: pd.DataFrame) -> dict:
    """Human-readable description used in reports and figure captions."""
    tr, te = df.iloc[split.train_idx], df.iloc[split.test_idx]
    return {
        "name": split.name,
        "kind": split.kind,
        "n_train": len(tr),
        "n_test": len(te),
        "train_stations": int(tr["station_id"].nunique()),
        "test_stations": int(te["station_id"].nunique()),
        "train_dates": f"{tr['date'].min():%Y-%m}..{tr['date'].max():%Y-%m}",
        "test_dates": f"{te['date'].min():%Y-%m}..{te['date'].max():%Y-%m}",
    }
