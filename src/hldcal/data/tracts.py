"""Census tract geography: Gazetteer internal points (centroids) and TIGER polygons (maps only)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyproj

GEOGRAPHIC_CRS = "EPSG:4326"


def load_tract_centroids(gazetteer_txt: str | Path, county: str = "06037",
                         crs: str = "EPSG:26945") -> dict[int, tuple[float, float]]:
    """GEOID -> internal point projected to ``crs`` (meters), from the 2020 Gazetteer tract file."""
    gaz = pd.read_csv(gazetteer_txt, sep="\t", dtype={"GEOID": str})
    gaz.columns = [c.strip() for c in gaz.columns]
    gaz["GEOID"] = gaz["GEOID"].str.zfill(11)
    gaz = gaz[gaz["GEOID"].str.startswith(county)]
    transformer = pyproj.Transformer.from_crs(GEOGRAPHIC_CRS, crs, always_xy=True)
    x, y = transformer.transform(gaz["INTPTLONG"].to_numpy(float), gaz["INTPTLAT"].to_numpy(float))
    return {int(g): (float(a), float(b)) for g, a, b in zip(gaz["GEOID"], x, y)}


def prepare_county_tracts(tiger_zip: str | Path, out_gpkg: str | Path, county: str = "06037") -> Path:
    """Write the county subset of a TIGER/Line tract shapefile (needs the figures extra)."""
    import geopandas as gpd

    tracts = gpd.read_file(f"zip://{Path(tiger_zip).resolve()}")
    tracts = tracts[tracts["GEOID"].astype(str).str.startswith(county)].reset_index(drop=True)
    out = Path(out_gpkg)
    out.parent.mkdir(parents=True, exist_ok=True)
    tracts.to_file(out, driver="GPKG")
    return out
