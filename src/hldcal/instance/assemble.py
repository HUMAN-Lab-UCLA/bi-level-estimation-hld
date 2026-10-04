"""Assemble one destination -> nested mode -> route instance from LODES, ACS shares and the route pool.

Each origin offers the workplaces with at least min_flow commuters (ranked by a stable sort on jobs); each
workplace carries car, ride, walk, bike and pt in the nests auto, active and transit (tau = 1). Car and ride share
the road routes and their link rows; every non-road mode state gets one uncongested carrier link holding its
travel time. Walk and bike are unavailable beyond 5 and 15 km. The destination design is
[distance km, log jobs ln A_j, extra attributes], with A_j the commuters arriving at workplace tract j in the LODES OD
table (county residents, from other tracts) and ln A_j computed as ln max(A_j, 1); the mode design is
[ride, walk, bike, pt constants, time in hours].
"""
from __future__ import annotations

import array
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from ..config import InstanceConfig
from .data import InstanceData
from .routes import RoadLinks, RoutePool, road_links

if TYPE_CHECKING:
    from ..data.network import Network

MODES = ("car", "ride", "walk", "bike", "pt")
ROAD_MODES = ("car", "ride")
NEST_OF_MODE = {"car": 0, "ride": 0, "walk": 1, "bike": 1, "pt": 2}
NEST_NAMES = ("auto", "active", "transit")


class AssemblyError(RuntimeError):
    pass


@dataclass(frozen=True)
class Instance:
    data: InstanceData
    origins: tuple[int, ...]
    pairs: pd.DataFrame
    link_ids: tuple
    observed_destination: np.ndarray
    observed_mode: np.ndarray
    mode_names: tuple[str, ...]
    audit: Mapping[str, Any]


def _observed_mode_joint(observed_destination: np.ndarray, availability: np.ndarray,
                         origin_shares: np.ndarray) -> np.ndarray:
    """Each origin's ACS split on its destinations, zero where unavailable, renormalized within the destination."""
    weights = availability * origin_shares
    row_total = weights.sum(axis=1, keepdims=True)
    if np.any(row_total <= 0.0):
        raise AssemblyError("a destination state has no available mode")
    joint = weights / row_total * observed_destination[:, None]
    total = joint.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise AssemblyError("observed mode joint is degenerate")
    return joint / total


def build_instance(origins: Sequence[int], od: pd.DataFrame, route_pool: RoutePool | Mapping[int, Any],
                   centroids: Mapping[int, tuple[float, float]], network: Network | RoadLinks, attraction: pd.Series,
                   mode_shares: Mapping[int, np.ndarray], fallback_share: np.ndarray,
                   config: InstanceConfig | None = None,
                   pair_attributes: Callable[[int, int, float], Sequence[float]] | None = None) -> Instance:
    """``od`` has columns h, w, jobs (already restricted to the choice-set threshold); ``network`` is a Network or
    RoadLinks; ``attraction`` is A_j, the commuters arriving at each workplace tract in the OD table. ``total_demand``
    keeps the jobs of pairs without a route."""
    config = config or InstanceConfig()
    roads = road_links(network)
    link_capacity, free_flow_hours = roads.capacity, roads.free_flow_hours
    speeds = {"walk": config.speed_walk_kph, "bike": config.speed_bike_kph, "pt": config.speed_pt_kph}
    n_modes = len(MODES)
    routes = route_pool.routes if hasattr(route_pool, "routes") else route_pool

    universes: dict[int, list[int]] = {}
    demand: dict[int, dict[int, float]] = {}
    for origin in origins:
        # stable, so ties keep the table order on every pandas version (nlargest breaks them differently)
        rows = od[od["h"] == origin].sort_values("jobs", ascending=False, kind="stable")
        if len(rows):
            universes[origin] = rows["w"].tolist()
            demand[origin] = rows.set_index("w")["jobs"].to_dict()
    retained = [o for o in origins if o in universes]
    if not retained:
        raise AssemblyError("no origin retained any destination")

    dest_origin = array.array("i")
    observed = array.array("d")
    distance_km = array.array("d")
    log_size = array.array("d")
    nest_destination = array.array("i")
    nest_type = array.array("i")
    mode_nest = array.array("i")
    route_mode = array.array("i")
    path_size = array.array("d")
    availability = array.array("d")
    mode_time_hours = array.array("d")
    indices = array.array("i")
    indptr = array.array("l", [0])
    link_index: dict[Any, int] = {}
    link_order: list[Any] = []
    link_free_flow: list[float] = []
    link_cap: list[float] = []
    link_alpha: list[float] = []
    pair_rows: list[tuple[int, int]] = []
    extra_rows: list[tuple[float, ...]] = []

    total_jobs = float(sum(sum(v.values()) for v in demand.values()))
    if total_jobs <= 0.0:
        raise AssemblyError("total demand is zero")
    missing_paths = 0

    for origin_position, origin in enumerate(retained):
        ox, oy = centroids[origin]
        for workplace in universes[origin]:
            paths = routes.get(origin, {}).get(workplace, ())
            if not paths:
                missing_paths += 1
                continue
            wx, wy = centroids[workplace]
            km = float(np.hypot(wx - ox, wy - oy)) / 1000.0
            destination = len(dest_origin)
            dest_origin.append(origin_position)
            observed.append(demand[origin][workplace] / total_jobs)
            distance_km.append(km)
            log_size.append(float(np.log(max(float(attraction.get(workplace, 1.0)), 1.0))))
            pair_rows.append((int(origin), int(workplace)))
            if pair_attributes is not None:
                extra_rows.append(tuple(float(v) for v in pair_attributes(int(origin), int(workplace), km)))
            nest_ids = {}
            for nest in range(len(NEST_NAMES)):
                nest_destination.append(destination)
                nest_type.append(nest)
                nest_ids[nest] = len(nest_destination) - 1
            for mode in MODES:
                mode_nest.append(nest_ids[NEST_OF_MODE[mode]])
                mode_position = len(mode_nest) - 1
                if mode in ROAD_MODES:
                    selected = paths[: config.routes_per_road_mode]
                    hours = min(p.freeflow_time_s for p in selected) / 3600.0
                    for path in selected:
                        route_mode.append(mode_position)
                        path_size.append(float(path.path_size))
                        for raw in path.link_ids:
                            position = link_index.get(raw)
                            if position is None:
                                position = len(link_free_flow)
                                link_index[raw] = position
                                link_order.append(raw)
                                link_free_flow.append(float(free_flow_hours[raw]))
                                link_cap.append(max(float(link_capacity[raw]), 1.0) * config.capacity_hours)
                                link_alpha.append(config.bpr_alpha)
                            indices.append(position)
                        indptr.append(len(indices))
                    available = 1.0
                else:
                    hours = km / speeds[mode]
                    available = 1.0
                    if mode == "walk" and km > config.walk_max_km:
                        available = 0.0
                    if mode == "bike" and km > config.bike_max_km:
                        available = 0.0
                    position = len(link_free_flow)
                    link_order.append(None)
                    link_free_flow.append(hours)
                    link_cap.append(config.uncongested_capacity)
                    link_alpha.append(0.0)
                    route_mode.append(mode_position)
                    path_size.append(1.0)
                    indices.append(position)
                    indptr.append(len(indices))
                availability.append(available)
                mode_time_hours.append(hours)

    n_destinations = len(dest_origin)
    n_routes = len(route_mode)
    n_links = len(link_free_flow)
    if n_destinations == 0:
        raise AssemblyError("no destination state survived route building")

    observed_destination = np.frombuffer(observed, dtype=np.float64).copy()
    observed_destination /= observed_destination.sum()
    origin_of_state = np.frombuffer(dest_origin, dtype=np.int32).astype(np.int64)
    share_matrix = np.asarray([mode_shares.get(int(h), fallback_share) for h, _ in pair_rows], dtype=float)
    available_matrix = np.frombuffer(availability, dtype=np.float64).reshape(n_destinations, n_modes)
    observed_mode = _observed_mode_joint(observed_destination, available_matrix, share_matrix).ravel()
    origin_probability = np.zeros(len(retained), dtype=float)
    np.add.at(origin_probability, origin_of_state, observed_destination)
    incidence = sparse.csc_matrix((np.ones(len(indices), dtype=float), np.frombuffer(indices, dtype=np.int32),
                                   np.frombuffer(indptr, dtype=np.int64)), shape=(n_links, n_routes)).tocsr()
    mode_indicator = np.zeros((len(mode_nest), n_modes - 1), dtype=float)
    for position in range(len(mode_nest)):
        which = position % n_modes
        if which > 0:
            mode_indicator[position, which - 1] = 1.0
    mode_attributes = np.column_stack([mode_indicator, np.frombuffer(mode_time_hours, dtype=np.float64)])
    design = np.column_stack([np.frombuffer(distance_km, dtype=np.float64), np.frombuffer(log_size, dtype=np.float64)])
    if extra_rows:
        design = np.column_stack([design, np.asarray(extra_rows, dtype=float)])

    data = InstanceData(
        origin_probability=origin_probability, destination_origin=origin_of_state,
        nest_destination=np.frombuffer(nest_destination, dtype=np.int32).astype(np.int64),
        nest_type=np.frombuffer(nest_type, dtype=np.int32).astype(np.int64),
        mode_nest=np.frombuffer(mode_nest, dtype=np.int32).astype(np.int64),
        route_mode=np.frombuffer(route_mode, dtype=np.int32).astype(np.int64),
        link_route_incidence=incidence, observed_destination_probability=observed_destination,
        observed_mode_probability=observed_mode, destination_attributes=design, mode_attributes=mode_attributes,
        path_size=np.frombuffer(path_size, dtype=np.float64).copy(), nest_tau=np.ones(len(NEST_NAMES), dtype=float),
        total_demand=total_jobs, lambda_hat=config.lambda0, free_flow_time=np.asarray(link_free_flow, dtype=float),
        capacity=np.asarray(link_cap, dtype=float), bpr_alpha=np.asarray(link_alpha, dtype=float),
        bpr_beta=np.full(n_links, config.bpr_beta, dtype=float),
        mode_availability=np.frombuffer(availability, dtype=np.float64).copy())
    carriers = int(np.sum(np.asarray(link_alpha) == 0.0))
    audit = {"origins_requested": len(origins), "origins_retained": len(retained),
             "destination_states": n_destinations, "mode_states": len(mode_nest), "route_states": n_routes,
             "link_states": n_links, "road_link_states": n_links - carriers, "uncongested_carrier_states": carriers,
             "incidence_nonzeros": len(indices), "pairs_without_a_path": missing_paths, "total_jobs": total_jobs}
    return Instance(data=data, origins=tuple(int(o) for o in retained),
                    pairs=pd.DataFrame(pair_rows, columns=["h", "w"]), link_ids=tuple(link_order),
                    observed_destination=observed_destination, observed_mode=observed_mode, mode_names=MODES,
                    audit=audit)
