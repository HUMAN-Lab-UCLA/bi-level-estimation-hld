"""LEHD LODES8 inputs: the LA County tract-to-tract commute table and the tract sector table.

Row order of the OD table is load-bearing: destination choice sets are ranked by a stable sort on job counts,
so ties follow the table order. prepare_od_table reproduces the order of the table behind the paper's runs.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

OD_FILE = "la_tract_od_2019.parquet"
SECTOR_FILE = "la_tract_sectors_2019.parquet"
SECTORS = tuple(f"CNS{k:02d}" for k in range(1, 21))


def prepare_od_table(raw_dir: str | Path, out_path: str | Path, county: str = "06037", state: str = "ca",
                     year: int = 2019, chunksize: int = 1_000_000) -> Path:
    """Aggregate <state>_od_main_JT00_<year> (all jobs, S000) to county tract pairs through the block crosswalk."""
    raw = Path(raw_dir)
    xwalk = pd.read_csv(raw / f"{state}_xwalk.csv.gz", usecols=["tabblk2020", "trct"], dtype=str)
    tract_of_block = pd.Series(xwalk["trct"].to_numpy(), index=xwalk["tabblk2020"].to_numpy())
    parts = []
    reader = pd.read_csv(raw / f"{state}_od_main_JT00_{year}.csv.gz", usecols=["w_geocode", "h_geocode", "S000"],
                         dtype={"w_geocode": str, "h_geocode": str}, chunksize=chunksize)
    for chunk in reader:
        h = chunk["h_geocode"].map(tract_of_block)
        w = chunk["w_geocode"].map(tract_of_block)
        keep = h.str.startswith(county, na=False) & w.str.startswith(county, na=False)
        frame = pd.DataFrame({"h_tract": h[keep].to_numpy(), "w_tract": w[keep].to_numpy(),
                              "S000": chunk.loc[keep, "S000"].to_numpy()})
        parts.append(frame.groupby(["h_tract", "w_tract"], as_index=False)["S000"].sum())
    od = pd.concat(parts, ignore_index=True).groupby(["h_tract", "w_tract"], as_index=False, sort=False)["S000"].sum()
    od = od.rename(columns={"S000": "jobs"})
    od["jobs"] = od["jobs"].astype("int64")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    od.to_parquet(out, index=False)
    return out


def prepare_sector_table(raw_dir: str | Path, out_path: str | Path, county: str = "06037", state: str = "ca",
                         year: int = 2019) -> Path:
    """Jobs at the workplace (WAC) and resident workers (RAC), total C000 and the 20 NAICS sectors, by tract."""
    raw = Path(raw_dir)
    cols = ["C000", *SECTORS]
    tables = []
    for kind, key in (("wac", "w_geocode"), ("rac", "h_geocode")):
        df = pd.read_csv(raw / f"{state}_{kind}_S000_JT00_{year}.csv.gz", usecols=[key, *cols], dtype={key: str})
        tract = df[key].str.zfill(15).str[:11]
        df = df[tract.str.startswith(county)].assign(tract=tract[tract.str.startswith(county)])
        tables.append(df.groupby("tract")[cols].sum().add_prefix(f"{kind}_"))
    table = tables[0].join(tables[1], how="outer").fillna(0.0).astype(float)
    table.index = table.index.astype("int64")
    table.index.name = "tract"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out)
    return out


def load_od(path: str | Path, connected: set[int] | None = None) -> pd.DataFrame:
    """The OD table with integer tract ids h, w and jobs, without within-tract pairs (and only connected tracts)."""
    od = pd.read_parquet(path)
    od["h"] = od["h_tract"].astype(str).str.zfill(11).astype("int64")
    od["w"] = od["w_tract"].astype(str).str.zfill(11).astype("int64")
    keep = od["h"] != od["w"]
    if connected is not None:
        keep &= od["h"].isin(connected) & od["w"].isin(connected)
    return od[keep]


def load_sectors(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
