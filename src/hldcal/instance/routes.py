"""Ex-ante route choice sets on the car network.

Seven deterministic generalized-cost graphs (fastest, shortest, balanced and four perturbed variants) give each
origin seven Dijkstra trees; a destination keeps up to three distinct loopless paths whose time and length are
within 3x of the best and that share at most 85% of length with an earlier pick. When fewer than three survive,
a detour search penalises the first path (factors 1.25, 1.5, 2, 3) on the fastest graph. Tract centroids snap to
the nearest car-graph node. Path-size factors follow the path-size logit.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Hashable, Mapping, NamedTuple, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from ..data.network import Network

RoadLink = tuple[str, str, float, float]          # from node, to node, length (m), free-flow time (s)


@dataclass(frozen=True)
class RoadLinks:
    """The car links of a network: id -> RoadLink, capacity (veh/h) and free-flow time (h)."""

    links: dict[str, RoadLink]
    capacity: dict[str, float]
    free_flow_hours: dict[str, float]


def road_links(network: Network | RoadLinks) -> RoadLinks:
    """Car links of a Network (links whose modes include car), in file order."""
    if isinstance(network, RoadLinks):
        return network
    car = network.car_links()
    ids = car["link_id"].astype(str).tolist()
    length = car["length_m"].to_numpy(dtype=float)
    speed = car["free_speed_mps"].to_numpy(dtype=float)
    hours = {k: (float(ln) / float(v) / 3600.0) for k, ln, v in zip(ids, length, speed)}
    links = {k: (str(f), str(t), float(ln), hours[k] * 3600.0)
             for k, f, t, ln in zip(ids, car["from_node"].tolist(), car["to_node"].tolist(), length)}
    capacity = dict(zip(ids, car["capacity_vph"].to_numpy(dtype=float).tolist()))
    return RoadLinks(links=links, capacity=capacity, free_flow_hours=hours)


@dataclass(frozen=True)
class CostVariant:
    name: str
    time_share: float
    length_share: float
    perturbation: float = 0.0
    seed: int = 0


COST_VARIANTS: tuple[CostVariant, ...] = (
    CostVariant("fastest", 1.0, 0.0),
    CostVariant("shortest", 0.0, 1.0),
    CostVariant("balanced", 0.5, 0.5),
    CostVariant("fastest_perturb_a", 1.0, 0.0, 0.18, 17),
    CostVariant("fastest_perturb_b", 1.0, 0.0, 0.18, 29),
    CostVariant("balanced_perturb_a", 0.5, 0.5, 0.18, 41),
    CostVariant("balanced_perturb_b", 0.5, 0.5, 0.18, 53),
)
DETOUR_PENALTIES: tuple[float, ...] = (1.25, 1.5, 2.0, 3.0)
MAX_TIME_STRETCH = 3.0
MAX_LENGTH_STRETCH = 3.0
MAX_SHARED_LENGTH = 0.85


class CandidatePath(NamedTuple):
    link_ids: tuple[str, ...]
    length_m: float
    freeflow_time_s: float
    path_size: float = float("nan")


@dataclass(frozen=True)
class RouteGraph:
    road_links: Mapping[str, RoadLink]
    nodes: tuple[str, ...]
    node_index: Mapping[str, int]
    selected_pair_links: tuple[Mapping[tuple[int, int], str], ...]
    matrices: tuple[csr_matrix, ...]
    variants: tuple[CostVariant, ...]


@dataclass(frozen=True)
class RoutePool:
    """routes[origin][destination] -> tuple of CandidatePath; plain containers only."""

    routes: dict[int, dict[int, tuple[CandidatePath, ...]]]

    def to_plain(self) -> dict:
        return {int(o): {int(d): [(tuple(p.link_ids), float(p.length_m), float(p.freeflow_time_s), float(p.path_size))
                                  for p in paths] for d, paths in by_d.items()} for o, by_d in self.routes.items()}

    @classmethod
    def from_plain(cls, plain: dict) -> "RoutePool":
        return cls({int(o): {int(d): tuple(CandidatePath(tuple(p[0]), p[1], p[2], p[3]) for p in paths)
                             for d, paths in by_d.items()} for o, by_d in plain.items()})


def _unit_interval(link_id: str, seed: int, label: str) -> float:
    digest = hashlib.blake2b(digest_size=8)
    digest.update(str(seed).encode("ascii"))
    digest.update(b"\x1f")
    digest.update(label.encode("utf-8"))
    digest.update(b"\x1f")
    digest.update(link_id.encode("utf-8"))
    return int.from_bytes(digest.digest(), byteorder="big", signed=False) / float(2**64 - 1)


def _edge_weight(link_id: str, link: RoadLink, variant: CostVariant, median_time_s: float,
                 median_length_m: float) -> float:
    base = variant.time_share * float(link[3]) / median_time_s + variant.length_share * float(link[2]) / median_length_m
    if variant.perturbation:
        base *= 1.0 + variant.perturbation * (2.0 * _unit_interval(link_id, variant.seed, variant.name) - 1.0)
    # a deterministic 1e-12 term breaks exact parallel-edge and equal-path ties
    value = base * (1.0 + 1.0e-12 * _unit_interval(link_id, variant.seed + 104_729, f"{variant.name}:tie"))
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"invalid generalized cost for route variant {variant.name!r}")
    return float(value)


def compile_route_graph(network: Network | RoadLinks | Mapping[str, RoadLink],
                        variants: Sequence[CostVariant] = COST_VARIANTS) -> RouteGraph:
    """CSR graphs over the sorted node ids, one per cost variant; parallel links collapse to the cheapest.
    ``network`` is a Network, RoadLinks or a mapping link id -> RoadLink."""
    links: Mapping[str, RoadLink] = network if isinstance(network, Mapping) else road_links(network).links
    if not links:
        raise ValueError("the network has no car links")
    nodes = tuple(sorted({str(node) for link in links.values() for node in (link[0], link[1])}))
    node_index = {node: i for i, node in enumerate(nodes)}
    times = np.asarray([float(link[3]) for link in links.values()], dtype=float)
    lengths = np.asarray([float(link[2]) for link in links.values()], dtype=float)
    if not (np.all(np.isfinite(times)) and np.all(np.isfinite(lengths)) and np.all(times > 0) and np.all(lengths > 0)):
        raise ValueError("all road links must have finite positive time and length")
    median_time_s = float(np.median(times))
    median_length_m = float(np.median(lengths))
    grouped: dict[tuple[int, int], list[str]] = {}
    for raw_id, link in links.items():
        grouped.setdefault((node_index[str(link[0])], node_index[str(link[1])]), []).append(str(raw_id))
    pair_links = {pair: tuple(sorted(ids)) for pair, ids in sorted(grouped.items())}

    matrices, selected_pair_links = [], []
    for variant in variants:
        rows, columns, weights = [], [], []
        selected_by_pair: dict[tuple[int, int], str] = {}
        weight = lambda lid: _edge_weight(lid, links[lid], variant, median_time_s, median_length_m)
        for (row, column), ids in pair_links.items():
            selected = ids[0] if len(ids) == 1 else min(ids, key=lambda lid: (weight(lid), lid))
            selected_by_pair[(row, column)] = selected
            rows.append(row)
            columns.append(column)
            weights.append(weight(selected))
        matrices.append(csr_matrix((np.asarray(weights), (np.asarray(rows), np.asarray(columns))),
                                   shape=(len(nodes), len(nodes)), dtype=float))
        selected_pair_links.append(selected_by_pair)
    return RouteGraph(road_links=dict(links), nodes=nodes, node_index=node_index,
                      selected_pair_links=tuple(selected_pair_links), matrices=tuple(matrices),
                      variants=tuple(variants))


def snap_centroids(centroids: Mapping[int, tuple[float, float]],
                   node_coordinates: Mapping[str, tuple[float, float]]) -> tuple[dict[int, str], dict[int, float]]:
    """Nearest car-graph node of each tract centroid (cKDTree over the sorted node ids)."""
    node_ids = tuple(sorted(map(str, node_coordinates)))
    node_xy = np.asarray([node_coordinates[n] for n in node_ids], dtype=float)
    tract_ids = tuple(sorted(map(int, centroids)))
    tract_xy = np.asarray([centroids[t] for t in tract_ids], dtype=float)
    if not (np.all(np.isfinite(node_xy)) and np.all(np.isfinite(tract_xy))):
        raise ValueError("coordinates must be finite")
    distances, indices = cKDTree(node_xy).query(tract_xy, k=1)
    nodes = {t: node_ids[int(i)] for t, i in zip(tract_ids, np.asarray(indices))}
    snap = {t: float(d) for t, d in zip(tract_ids, np.asarray(distances))}
    return nodes, snap


def _reconstruct(graph: RouteGraph, predecessors: np.ndarray, source: int, target: int,
                 variant_index: int) -> tuple[str, ...] | None:
    if source == target:
        return ()
    selected = graph.selected_pair_links[variant_index]
    current, reverse, visited = int(target), [], set()
    while current != source:
        if current in visited:
            return None
        visited.add(current)
        previous = int(predecessors[current])
        if previous < 0:
            return None
        reverse.append(selected[(previous, current)])
        current = previous
    reverse.reverse()
    return tuple(reverse)


def _path_from_links(link_ids: Sequence[str], road_links: Mapping[str, RoadLink]) -> CandidatePath | None:
    """A contiguous loopless path with positive length and time, or None."""
    if not link_ids or len(set(link_ids)) != len(link_ids):
        return None
    nodes = [road_links[link_ids[0]][0]]
    length = freeflow_time = 0.0
    previous_to = None
    for link_id in link_ids:
        from_node, to_node, link_length, link_time = road_links[link_id]
        if previous_to is not None and from_node != previous_to:
            return None
        nodes.append(to_node)
        previous_to = to_node
        length += link_length
        freeflow_time += link_time
    if len(set(nodes)) != len(nodes) or not (np.isfinite(length) and np.isfinite(freeflow_time)):
        return None
    if length <= 0.0 or freeflow_time <= 0.0:
        return None
    return CandidatePath(tuple(link_ids), float(length), float(freeflow_time))


def _shared_length(first: CandidatePath, second: CandidatePath, road_links: Mapping[str, RoadLink]) -> float:
    shared = set(first.link_ids) & set(second.link_ids)
    denominator = min(first.length_m, second.length_m)
    return float(sum(float(road_links[lk][2]) for lk in shared) / denominator) if denominator > 0.0 else 1.0


def _attach_path_sizes(paths: Sequence[CandidatePath], road_links: Mapping[str, RoadLink]) -> tuple[CandidatePath, ...]:
    incidence = Counter(lk for p in paths for lk in p.link_ids)
    out = []
    for p in paths:
        ps = sum((road_links[lk][2] / p.length_m) / incidence[lk] for lk in p.link_ids)
        if not np.isfinite(ps) or not 0.0 < ps <= 1.0 + 1.0e-12:
            raise RuntimeError(f"invalid path-size factor {ps!r}")
        out.append(p._replace(path_size=float(min(ps, 1.0))))
    return tuple(out)


def _penalized_tree(graph: RouteGraph, source: int, reference: CandidatePath, factor: float) -> np.ndarray:
    matrix = graph.matrices[0].copy()
    selected = graph.selected_pair_links[0]
    for link_id in reference.link_ids:
        link = graph.road_links[link_id]
        pair = (int(graph.node_index[str(link[0])]), int(graph.node_index[str(link[1])]))
        if selected.get(pair) != link_id:
            continue
        row, column = pair
        start, stop = int(matrix.indptr[row]), int(matrix.indptr[row + 1])
        offset = int(np.searchsorted(matrix.indices[start:stop], column))
        if offset >= stop - start or int(matrix.indices[start + offset]) != column:
            raise RuntimeError("compiled route matrix is missing a selected edge")
        matrix.data[start + offset] *= factor
    return np.asarray(dijkstra(matrix, directed=True, indices=int(source), return_predecessors=True)[1],
                      dtype=np.int64)


def _admissible(candidate: CandidatePath, selected: list[CandidatePath], fastest: float, shortest: float,
                road_links: Mapping[str, RoadLink], check_stretch: bool) -> bool:
    if check_stretch and (candidate.freeflow_time_s > MAX_TIME_STRETCH * fastest + 1.0e-12
                          or candidate.length_m > MAX_LENGTH_STRETCH * shortest + 1.0e-12):
        return False
    pairwise = [_shared_length(candidate, prior, road_links) for prior in selected]
    return not (pairwise and max(pairwise) > MAX_SHARED_LENGTH + 1.0e-12)


def origin_routes(graph: RouteGraph, origin_node: str, destination_nodes: Sequence[tuple[Hashable, str]],
                  alternatives: int = 3) -> dict:
    source = graph.node_index.get(str(origin_node))
    if source is None:
        raise KeyError(origin_node)
    source = int(source)
    trees = [np.asarray(dijkstra(m, directed=True, indices=source, return_predecessors=True)[1], dtype=np.int64)
             for m in graph.matrices]
    routes = {}
    for key, node in destination_nodes:
        target = graph.node_index.get(str(node))
        if target is None or int(target) == source:
            continue
        target = int(target)
        candidates, seen = [], set()
        for v, tree in enumerate(trees):
            links = _reconstruct(graph, tree, source, target, v)
            if links is None:
                continue
            candidate = _path_from_links(links, graph.road_links)
            if candidate is None or candidate.link_ids in seen:
                continue
            seen.add(candidate.link_ids)
            candidates.append(candidate)
        if not candidates:
            continue
        fastest = min(p.freeflow_time_s for p in candidates)
        shortest = min(p.length_m for p in candidates)
        eligible = [p for p in candidates if p.freeflow_time_s <= MAX_TIME_STRETCH * fastest + 1.0e-12
                    and p.length_m <= MAX_LENGTH_STRETCH * shortest + 1.0e-12]
        selected: list[CandidatePath] = []
        for p in eligible:
            if not _admissible(p, selected, fastest, shortest, graph.road_links, check_stretch=False):
                continue
            selected.append(p)
            if len(selected) == alternatives:
                break
        if selected and len(selected) < alternatives:
            for factor in DETOUR_PENALTIES:
                links = _reconstruct(graph, _penalized_tree(graph, source, selected[0], factor), source, target, 0)
                if links is None:
                    continue
                candidate = _path_from_links(links, graph.road_links)
                if candidate is None or candidate.link_ids in seen:
                    continue
                seen.add(candidate.link_ids)
                if not _admissible(candidate, selected, fastest, shortest, graph.road_links, check_stretch=True):
                    continue
                selected.append(candidate)
                if len(selected) == alternatives:
                    break
        if selected:
            routes[key] = _attach_path_sizes(selected, graph.road_links)
    return routes


def build_route_pool(graph: RouteGraph, origin_nodes: Mapping[int, str], destinations: Mapping[int, Sequence[int]],
                     destination_nodes: Mapping[int, str], alternatives: int = 3) -> RoutePool:
    """Routes for every origin in ``destinations`` (origin -> its destination tracts)."""
    pool = {}
    for origin, dests in destinations.items():
        if origin not in origin_nodes:
            continue
        items = [(d, destination_nodes[d]) for d in dests if d in destination_nodes]
        pool[int(origin)] = origin_routes(graph, origin_nodes[origin], items, alternatives)
    return RoutePool(pool)
