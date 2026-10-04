"""Tract commute mode shares from the ACS 2015-2019 five-year summary files (no API key needed).

B08301 (means of transportation, sequence 0027, start 157), B08303 (travel time, sequence 0027, start 193) and
B08013 (aggregate travel time, sequence 0022, start 187). Line k of a table sits at zero-indexed column
start - 1 + (k - 1). The B08301 offset is checked on load: drove alone plus carpooled must equal car/truck/van.
Tracts whose mean commute is outside [3, 120] minutes take the county share.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

_B08301_LINES = {"total": 1, "car_truck_van": 2, "car": 3, "ride": 4, "pt": 10, "bike": 18, "walk": 19}
_B08301_START = 157
_B08303_TOTAL_START = 193
_B08013_AGGREGATE_START = 187
MODE_COLUMNS = ("car", "ride", "walk", "bike", "pt")


class AcsError(RuntimeError):
    pass


@dataclass(frozen=True)
class AcsCommuteTable:
    frame: pd.DataFrame
    audit: Mapping[str, object]

    @property
    def tracts(self) -> np.ndarray:
        return self.frame["tract"].to_numpy(dtype=np.int64)

    def share_lookup(self) -> dict[int, np.ndarray]:
        values = self.frame[[f"share_{m}" for m in MODE_COLUMNS]].to_numpy(dtype=float)
        return {int(t): v for t, v in zip(self.tracts, values)}

    def fallback_share(self) -> np.ndarray:
        """County share from tract sums, renormalized over the five modes."""
        county = self.audit["county_mode_share_from_tract_sums"]
        share = np.asarray([county[m] for m in MODE_COLUMNS], dtype=float)
        return share / share.sum()


def _read_sequence(directory: str | Path, pattern: str = "e*.txt") -> pd.DataFrame:
    matches = sorted(glob.glob(str(Path(directory) / pattern)))
    if not matches:
        raise AcsError(f"no estimate file matching {pattern!r} under {directory}")
    frame = pd.read_csv(matches[0], header=None, dtype=str, low_memory=False)
    if frame.shape[1] < _B08303_TOTAL_START:
        raise AcsError(f"sequence file has {frame.shape[1]} columns, too few for the table start positions")
    frame["logrecno"] = frame[5].str.lstrip("0")
    return frame


def _column(frame: pd.DataFrame, start: int, line: int) -> pd.Series:
    return pd.to_numeric(frame[start - 1 + (line - 1)], errors="coerce")


def load_acs_commute(seq27_dir: str | Path, seq22_dir: str | Path, geography_xlsx: str | Path,
                     county_prefix: str = "06037", minimum_workers: int = 1,
                     commute_minutes_range: tuple[float, float] = (3.0, 120.0)) -> AcsCommuteTable:
    geography = pd.read_excel(geography_xlsx, dtype=str)
    if geography.shape[1] < 4:
        raise AcsError("geography file does not have the expected columns")
    geography.columns = ["state", "logrecno", "geoid_raw", "name"][: geography.shape[1]]
    tracts = geography[geography["geoid_raw"].str.startswith("14000US", na=False)].copy()
    tracts["tract_geoid"] = tracts["geoid_raw"].str[7:]
    tracts = tracts[tracts["tract_geoid"].str.startswith(county_prefix)]
    if tracts.empty:
        raise AcsError(f"no tracts found for county prefix {county_prefix!r}")
    tracts["logrecno"] = tracts["logrecno"].str.lstrip("0")

    seq27 = _read_sequence(seq27_dir)
    seq22 = _read_sequence(seq22_dir)
    counts = pd.DataFrame({"logrecno": seq27["logrecno"]})
    for name, line in _B08301_LINES.items():
        counts[name] = _column(seq27, _B08301_START, line)
    counts["workers_travel_time"] = _column(seq27, _B08303_TOTAL_START, 1)
    aggregate = pd.DataFrame({"logrecno": seq22["logrecno"],
                              "aggregate_minutes": _column(seq22, _B08013_AGGREGATE_START, 1)})
    merged = (tracts[["tract_geoid", "logrecno"]].merge(counts, on="logrecno", how="inner")
              .merge(aggregate, on="logrecno", how="left"))
    merged = merged[merged["total"] >= max(minimum_workers, 1)]
    if merged.empty:
        raise AcsError("no tracts survived the worker-count filter")
    mismatch = ((merged["car"] + merged["ride"]) - merged["car_truck_van"]).abs()
    if float(mismatch.max()) > 0.0:
        raise AcsError("B08301 column offset is wrong: drove alone plus carpooled differs from car/truck/van")
    for mode in MODE_COLUMNS:
        merged[f"share_{mode}"] = merged[mode] / merged["total"]
    share_columns = [f"share_{m}" for m in MODE_COLUMNS]
    merged["covered_fraction"] = merged[share_columns].sum(axis=1)
    merged["mean_commute_min"] = merged["aggregate_minutes"] / merged["workers_travel_time"].replace(0, np.nan)
    low, high = commute_minutes_range
    usable = merged["mean_commute_min"].between(low, high)
    dropped = int((~usable).sum())
    merged = merged[usable].copy()
    merged["tract"] = merged["tract_geoid"].astype("int64")
    workers = merged["total"].to_numpy(dtype=float)
    county = {mode: float(merged[mode].to_numpy(dtype=float).sum() / workers.sum()) for mode in MODE_COLUMNS}
    audit = {"county_prefix": county_prefix, "tracts_retained": int(len(merged)),
             "tracts_dropped_for_commute_time": dropped, "county_mode_share_from_tract_sums": county,
             "mean_covered_fraction": float(merged["covered_fraction"].mean())}
    columns = ["tract", "tract_geoid", "total", "mean_commute_min", "covered_fraction", *share_columns, *MODE_COLUMNS]
    return AcsCommuteTable(frame=merged[columns].reset_index(drop=True), audit=audit)
