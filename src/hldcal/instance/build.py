"""From prepared inputs to the estimation (train) and validation (test) instances."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyproj

from ..config import RunConfig, resolve_path
from ..data.acs import load_acs_commute
from ..data.counts import COUNTS_FILE, LINKS_FILE, DetectorCounts, load_detector_counts
from ..data.lodes import load_od, load_sectors
from ..data.network import read_network
from ..data.tracts import load_tract_centroids
from .assemble import Instance, build_instance
from .attributes import destination_attributes
from .origins import holdout_count, pinned_order, rank_origins, split_origins
from .routes import (
    COST_VARIANTS,
    DETOUR_PENALTIES,
    MAX_LENGTH_STRETCH,
    MAX_SHARED_LENGTH,
    MAX_TIME_STRETCH,
    RoutePool,
    build_route_pool,
    compile_route_graph,
    road_links,
    snap_centroids,
)

logger = logging.getLogger("hldcal")
POOL_FORMAT = 1


@dataclass(frozen=True)
class InstancePair:
    train: Instance
    test: Instance
    acs_shares: dict[int, np.ndarray]
    counts: DetectorCounts | None
    summary: dict[str, Any]


def _file_digest(paths: Sequence[str | Path]) -> str:
    h = hashlib.sha1()
    for p in paths:
        p = Path(p)
        h.update(p.name.encode())
        with open(p, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
    return h.hexdigest()


def _load_pool(path: Path) -> RoutePool | None:
    try:
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        if payload.get("format") != POOL_FORMAT:
            raise ValueError("pool format")
        return RoutePool.from_plain(payload["routes"])
    except Exception as error:  # noqa: BLE001 - an unreadable cache is rebuilt
        logger.info(f"  route pool cache unreadable ({type(error).__name__}), rebuilding")
        path.unlink(missing_ok=True)
        return None


def _save_pool(path: Path, pool: RoutePool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"format": POOL_FORMAT, "routes": pool.to_plain()}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def check_inputs(cfg: RunConfig, counts: bool = False) -> None:
    """Raise FileNotFoundError naming every missing input of build_instances (and the traffic counts if asked), and
    ValueError when network.json declares a CRS other than instance.crs."""
    ic, paths = cfg.instance, cfg.paths
    if paths is None:
        raise ValueError("the config has no [paths]")
    need = [(paths.network / "links.parquet", "network"), (paths.network / "nodes.parquet", "network"),
            (paths.od, "LODES OD table, hldcal prepare lodes"), (paths.gazetteer, "Census Gazetteer"),
            (paths.acs_geography, "ACS geography file")]
    if "match20" in ic.dest_extra:
        need.append((paths.sectors, "LODES sector table, hldcal prepare lodes"))
    if counts:
        need += [(paths.counts / name, "traffic counts for the flow loss L_f") for name in (COUNTS_FILE, LINKS_FILE)]
    missing = [f"  {path}  ({what})" for path, what in need if not path.is_file()]
    missing += [f"  {d}/e*.txt  (ACS summary file)" for d in (paths.acs_seq27, paths.acs_seq22)
                if not any(Path(d).glob("e*.txt"))]
    if missing:
        raise FileNotFoundError("missing inputs (see docs/data.md):\n" + "\n".join(missing))
    meta = paths.network / "network.json"
    crs = json.loads(meta.read_text()).get("crs") if meta.is_file() else None
    if crs and pyproj.CRS.from_user_input(crs) != pyproj.CRS.from_user_input(ic.crs):
        raise ValueError(f"the network is in {crs} (network.json) but instance.crs is {ic.crs}: set instance.crs "
                         f"to the network's CRS (in the config or with --set instance.crs={crs})")


def build_instances(cfg: RunConfig, origins: int, use_cache: bool = True) -> InstancePair:
    """Load the inputs, rank and split the origins, build or load the route pools, assemble both instances."""
    t0 = time.time()
    check_inputs(cfg)
    ic, paths = cfg.instance, cfg.paths
    assert paths is not None
    net = read_network(paths.network)
    roads = road_links(net)
    graph = compile_route_graph(roads)
    centroids = load_tract_centroids(paths.gazetteer, county=ic.county, crs=ic.crs)
    graph_nodes = set(graph.nodes)
    node_xy = {n: (float(x), float(y)) for n, x, y in
               zip(net.nodes["node_id"].tolist(), net.nodes["x"].to_numpy(float), net.nodes["y"].to_numpy(float))
               if n in graph_nodes}
    nodes_by_tract, snap = snap_centroids(centroids, node_xy)
    snap_km = float(np.median(list(snap.values()))) / 1000.0 if snap else 0.0
    if snap_km > 5.0:
        logger.warning(f"tract centroids lie {snap_km:.1f} km (median) from the nearest car-graph node: are the "
                       f"network nodes in instance.crs = {ic.crs}?")
    connected = set(nodes_by_tract)

    acs = load_acs_commute(paths.acs_seq27, paths.acs_seq22, paths.acs_geography, county_prefix=ic.county)
    shares = acs.share_lookup()
    fallback = acs.fallback_share()
    od = load_od(paths.od, connected)
    attraction = od.groupby("w")["jobs"].sum()  # A_j: commuters arriving at j from other connected county tracts
    pinned = pinned_order(od, resolve_path(ic.origin_order, paths.root)) if ic.origin_order is not None else None
    ranked = pinned if pinned is not None else rank_origins(od)
    train_origins, test_origins = split_origins(ranked, origins, ic.holdout_fraction, ic.split_seed)
    held = holdout_count(origins, ic.holdout_fraction)
    extra = destination_attributes(ic.dest_extra, load_sectors(paths.sectors) if "match20" in ic.dest_extra else None)
    od_inst = od[od["jobs"] >= ic.min_flow] if ic.min_flow > 0 else od
    fingerprint = _file_digest([paths.network / "links.parquet", paths.network / "nodes.parquet", paths.od,
                                paths.gazetteer]) if use_cache else ""
    route_params = (ic.routes_per_road_mode, ic.min_flow, ic.county, ic.crs,
                    tuple((v.name, v.time_share, v.length_share, v.perturbation, v.seed) for v in COST_VARIANTS),
                    DETOUR_PENALTIES, MAX_TIME_STRETCH, MAX_LENGTH_STRETCH, MAX_SHARED_LENGTH)

    def assemble(origin_list: Sequence[int], label: str) -> Instance:
        key = hashlib.sha1(repr((list(origin_list), route_params, fingerprint)).encode()).hexdigest()
        cache = paths.cache / "pools" / f"pool_{key}.pkl"
        pool = _load_pool(cache) if use_cache and cache.exists() else None
        if pool is None:
            t = time.time()
            universes = {o: od_inst.loc[od_inst["h"] == o, "w"].tolist() for o in origin_list}
            pool = build_route_pool(graph, {o: nodes_by_tract[o] for o in origin_list}, universes, nodes_by_tract,
                                    alternatives=ic.routes_per_road_mode)
            logger.info(f"  {label}: route pool built in {time.time() - t:.0f}s")
            if use_cache:
                _save_pool(cache, pool)
        else:
            logger.info(f"  {label}: route pool loaded from cache")
        inst = build_instance(origin_list, od_inst, pool, centroids, roads, attraction, shares, fallback, ic,
                              pair_attributes=extra)
        logger.info(f"  {label}: {inst.audit['destination_states']:,} destinations, {inst.audit['route_states']:,} "
                    f"routes, {inst.audit['link_states']:,} links")
        return inst

    train = assemble(train_origins, "train")
    test = assemble(test_origins, "validation")
    counts = load_detector_counts(paths.counts)
    cong = int(np.sum(train.data.congestible))
    summary = dict(origins=origins, held_out=held, train_origins=len(train.origins), test_origins=len(test.origins),
                   train_pairs=int(train.audit["destination_states"]), test_pairs=int(test.audit["destination_states"]),
                   train_routes=int(train.audit["route_states"]), test_routes=int(test.audit["route_states"]),
                   links=int(train.audit["link_states"]), congestible=cong,
                   test_links=int(test.audit["link_states"]),
                   train_commuters=float(train.data.total_demand), test_commuters=float(test.data.total_demand),
                   detectors=(counts.n_detectors if counts is not None else 0), origin_order_pinned=pinned is not None,
                   dest_attributes=["distance_km", "log_size", *ic.dest_extra],
                   seconds=time.time() - t0)
    logger.info(f"instances ready in {summary['seconds']:.0f}s (N={origins}, held-out {held}, split seed "
                f"{ic.split_seed})")
    return InstancePair(train=train, test=test, acs_shares=shares, counts=counts, summary=summary)
