"""Road network in an open two-table format.

links.parquet  link_id (str), from_node (str), to_node (str), length_m, free_speed_mps, capacity_vph (float),
               modes (str, comma separated, e.g. "car,bus")
nodes.parquet  node_id (str), x, y (float, meters in a projected CRS shared with the tract centroids)
network.json   optional {"crs": ...}; building instances requires it to equal instance.crs

Only links whose modes include ``car`` are routed. A MATSim network.xml(.gz) converts with network_from_matsim.
"""
from __future__ import annotations

import gzip
import io
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

LINK_COLUMNS = ("link_id", "from_node", "to_node", "length_m", "free_speed_mps", "capacity_vph", "modes")
NODE_COLUMNS = ("node_id", "x", "y")


class NetworkError(ValueError):
    pass


@dataclass(frozen=True)
class Network:
    links: pd.DataFrame
    nodes: pd.DataFrame
    crs: str | None = None

    def car_links(self) -> pd.DataFrame:
        has_car = self.links["modes"].map(lambda m: "car" in {t.strip() for t in str(m).split(",")})
        return self.links[has_car.to_numpy(dtype=bool)]


def validate_network(net: Network) -> None:
    missing = [c for c in LINK_COLUMNS if c not in net.links.columns]
    missing += [c for c in NODE_COLUMNS if c not in net.nodes.columns]
    if missing:
        raise NetworkError(f"network tables lack columns {missing}")
    links = net.links
    if links["link_id"].duplicated().any():
        raise NetworkError("duplicate link ids")
    if (links["from_node"] == links["to_node"]).any():
        raise NetworkError("self-loop links are not supported")
    for col in ("length_m", "free_speed_mps", "capacity_vph"):
        v = links[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
            raise NetworkError(f"{col} must be finite and positive on every link")
    xy = net.nodes[["x", "y"]].to_numpy(dtype=float)
    if not np.all(np.isfinite(xy)):
        raise NetworkError("node coordinates must be finite")
    if net.nodes["node_id"].duplicated().any():
        raise NetworkError("duplicate node ids")
    known = set(net.nodes["node_id"])
    car = net.car_links()
    if not car.empty and not (set(car["from_node"]) | set(car["to_node"])) <= known:
        raise NetworkError("car links reference nodes without coordinates")


def read_network(directory: str | Path) -> Network:
    d = Path(directory)
    links = pd.read_parquet(d / "links.parquet")
    nodes = pd.read_parquet(d / "nodes.parquet")
    for col in ("link_id", "from_node", "to_node", "modes"):
        links[col] = links[col].astype(str)
    nodes["node_id"] = nodes["node_id"].astype(str)
    meta = json.loads((d / "network.json").read_text()) if (d / "network.json").exists() else {}
    net = Network(links=links, nodes=nodes, crs=meta.get("crs"))
    validate_network(net)
    return net


def write_network(net: Network, directory: str | Path) -> Path:
    validate_network(net)
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    net.links[list(LINK_COLUMNS)].to_parquet(d / "links.parquet", index=False)
    net.nodes[list(NODE_COLUMNS)].to_parquet(d / "nodes.parquet", index=False)
    (d / "network.json").write_text(json.dumps({"crs": net.crs}, indent=1))
    return d


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _period_hours(text: str | None) -> float:
    if not text:
        return 1.0
    h, m, s = (float(v) for v in text.split(":"))
    return (h * 3600.0 + m * 60.0 + s) / 3600.0


def _open_stream(raw: IO[bytes]) -> IO[bytes]:
    buffered = raw if hasattr(raw, "peek") else io.BufferedReader(raw)  # type: ignore[arg-type]
    return gzip.GzipFile(fileobj=buffered, mode="rb") if buffered.peek(2)[:2] == b"\x1f\x8b" else buffered


def network_from_matsim(source: str | Path | IO[bytes]) -> Network:
    """Convert a MATSim network.xml or network.xml.gz (path or binary file object). Invalid links are dropped."""
    raw: IO[bytes] = open(source, "rb") if isinstance(source, (str, Path)) else source
    node_rows, link_rows = [], []
    crs, period = None, 1.0
    try:
        for _, element in ET.iterparse(_open_stream(raw), events=("end",)):
            name = _local(element.tag)
            a = element.attrib
            if name == "attribute" and a.get("name") == "coordinateReferenceSystem":
                crs = (element.text or "").strip() or None
            elif name == "node":
                node_rows.append((str(a["id"]), float(a["x"]), float(a["y"])))
            elif name == "links":
                period = _period_hours(a.get("capperiod"))
            elif name == "link":
                try:
                    row = (str(a["id"]), str(a["from"]), str(a["to"]), float(a["length"]), float(a["freespeed"]),
                           float(a["capacity"]),
                           ",".join(sorted({t.strip() for t in a.get("modes", "").split(",") if t.strip()})))
                except (KeyError, TypeError, ValueError):
                    row = None
                if row and row[1] != row[2] and row[6] and all(np.isfinite(v) and v > 0.0 for v in row[3:6]):
                    link_rows.append(row)
            element.clear()
    finally:
        if isinstance(source, (str, Path)):
            raw.close()
    links = pd.DataFrame(link_rows, columns=list(LINK_COLUMNS))
    if period != 1.0:
        links["capacity_vph"] = links["capacity_vph"] / period
    nodes = pd.DataFrame(node_rows, columns=list(NODE_COLUMNS))
    return Network(links=links, nodes=nodes, crs=crs)
