"""Traffic counts for the flow loss L_f: one count per detector and a link-to-detector map (one detector per link).

detector_counts.parquet  detector_id (int64), count (float64; sum over the window of station-hour flows)
detector_links.parquet   link_id (str), detector_id (int64)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COUNTS_FILE = "detector_counts.parquet"
LINKS_FILE = "detector_links.parquet"


@dataclass(frozen=True)
class DetectorCounts:
    window: pd.Series      # count by detector id
    links: pd.DataFrame    # columns link (str), vds (detector id), in file order

    @property
    def n_detectors(self) -> int:
        return int(self.window.size)


def prepare_detector_counts(station_hour_csv: str | Path, link_map_csv: str | Path, out_dir: str | Path,
                            hours: tuple[int, int] = (6, 9), lane_type: str = "ML") -> tuple[Path, Path]:
    """Sum mainline station-hour flows over hours[0]..hours[1] (6-9 is 6:00-10:00) and write the two tables.

    The station-hour CSV has columns Station, Hour, Total Flow, Lane Type; the link map has columns link and vds.
    A link matched to several detectors keeps its first one.
    """
    counts = pd.read_csv(station_hour_csv)
    counts = counts[counts["Lane Type"] == lane_type]
    lo, hi = hours
    window = counts[counts["Hour"].between(lo, hi)].groupby("Station")["Total Flow"].sum()
    assigned = pd.read_csv(link_map_csv, dtype={"link": str})
    assigned = assigned[["link", "vds"]].drop_duplicates("link")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"detector_id": window.index.astype("int64"), "count": window.to_numpy(dtype=float)}).to_parquet(
        out / COUNTS_FILE, index=False)
    pd.DataFrame({"link_id": assigned["link"].astype(str).to_numpy(),
                  "detector_id": assigned["vds"].astype("int64").to_numpy()}).to_parquet(out / LINKS_FILE, index=False)
    return out / COUNTS_FILE, out / LINKS_FILE


def load_detector_counts(directory: str | Path) -> DetectorCounts | None:
    """Read the two tables once; None when the directory does not hold them."""
    d = Path(directory)
    if not ((d / COUNTS_FILE).exists() and (d / LINKS_FILE).exists()):
        return None
    c = pd.read_parquet(d / COUNTS_FILE)
    window = pd.Series(c["count"].to_numpy(dtype=float), index=c["detector_id"].to_numpy(dtype="int64"))
    window.index.name = "Station"
    lk = pd.read_parquet(d / LINKS_FILE)
    links = pd.DataFrame({"link": lk["link_id"].astype(str).to_numpy(dtype=object),
                          "vds": lk["detector_id"].to_numpy(dtype="int64")})
    return DetectorCounts(window=window, links=links)
