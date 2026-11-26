"""Download the public inputs, about 170 MB: LEHD LODES 8 (California, 2019), the 2020 Census Gazetteer, the ACS
2015-2019 5-year summary file (sequences 0022 and 0027 and the geography file) and the TIGER/Line 2020 tracts.

Files that are already present are kept, so an interrupted download can simply be rerun.
"""
from __future__ import annotations

import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

LODES = "https://lehd.ces.census.gov/data/lodes/LODES8/ca"
ACS = "https://www2.census.gov/programs-surveys/acs/summary_file/2019"
GAZ = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer"
TIGER = "https://www2.census.gov/geo/tiger/TIGER2020/TRACT"


def default_raw_dir() -> Path:
    """``$HLDCAL_DATA/raw`` when the variable is set, else ``data/raw``, relative to the working directory."""
    return Path(os.environ.get("HLDCAL_DATA", "data")) / "raw"


def _download(url: str, dest: Path, attempts: int = 3) -> None:
    """Fetch ``url`` into ``dest`` through ``dest.part``; a non-empty ``dest`` is kept as it is."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"have {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"get  {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "hldcal"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as out:
                shutil.copyfileobj(response, out)
            part.replace(dest)
            return
        except OSError as error:
            if attempt == attempts:
                raise RuntimeError(f"could not download {url}: {error}") from error
            time.sleep(2 * attempt)


def _unzip(archive: Path, target: Path, expected: Path) -> None:
    """Extract ``archive`` into ``target`` unless ``expected`` (a file it contains) is already there."""
    if not (expected.exists() and expected.stat().st_size > 0):
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)


def fetch_public_data(raw: str | Path | None = None) -> Path:
    """Download every public input into ``raw`` (default :func:`default_raw_dir`) and return that directory."""
    raw = Path(raw) if raw is not None else default_raw_dir()
    for name in ("od/ca_od_main_JT00_2019.csv.gz", "ca_xwalk.csv.gz",
                 "wac/ca_wac_S000_JT00_2019.csv.gz", "rac/ca_rac_S000_JT00_2019.csv.gz"):
        _download(f"{LODES}/{name}", raw / "lodes" / Path(name).name)

    gazetteer = raw / "gazetteer"
    _download(f"{GAZ}/2020_Gaz_tracts_national.zip", gazetteer / "2020_Gaz_tracts_national.zip")
    _unzip(gazetteer / "2020_Gaz_tracts_national.zip", gazetteer, gazetteer / "2020_Gaz_tracts_national.txt")

    for seq in ("0022", "0027"):
        archive = raw / "acs" / f"seq{seq}.zip"
        _download(f"{ACS}/data/5_year_seq_by_state/California/Tracts_Block_Groups_Only/20195ca{seq}000.zip", archive)
        _unzip(archive, raw / "acs" / f"seq{seq}", raw / "acs" / f"seq{seq}" / f"e20195ca{seq}000.txt")
    _download(f"{ACS}/documentation/geography/5yr_year_geo/ca.xlsx", raw / "acs" / "geography.xlsx")

    _download(f"{TIGER}/tl_2020_06_tract.zip", raw / "tiger" / "tl_2020_06_tract.zip")
    return raw
