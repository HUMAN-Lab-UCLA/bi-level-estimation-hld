"""Tiny synthetic instances built directly as InstanceData, plus the data/mosek skip logic."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from hldcal.config import SolverConfig
from hldcal.data.counts import DetectorCounts
from hldcal.hld import HLDSolver, InnerProblem
from hldcal.instance.assemble import Instance
from hldcal.instance.data import InstanceData
from hldcal.losses import LossEvaluator

REPO = Path(__file__).resolve().parents[1]
MODES = ("car", "ride", "walk", "pt")
NEST_OF_MODE = (0, 0, 1, 2)
ROAD_LINKS = 4
CARRIERS = 2


def make_instance(origin_ids=(101, 102, 103), n_dest: int = 3, seed: int = 0, demand: float = 1000.0) -> Instance:
    """3 origins x 3 destinations; car/ride in an auto nest, walk, pt; 2 road routes per road mode over 4
    congestible links; walk and pt on 2 shared uncongested carrier links; BPR (0.15, 4)."""
    rng = np.random.default_rng(seed)
    n_orig = len(origin_ids)
    dest_origin, dist, size, pairs = [], [], [], []
    nest_destination, nest_type, mode_nest, route_mode, path_size = [], [], [], [], []
    availability, mode_time, rows, cols = [], [], [], []
    jobs = rng.integers(20, 120, size=n_orig * n_dest).astype(float)
    for o in range(n_orig):
        for k in range(n_dest):
            j = len(dest_origin)
            dest_origin.append(o)
            km = 2.0 + 6.0 * rng.random()
            dist.append(km)
            size.append(np.log(50.0 + 400.0 * rng.random()))
            pairs.append((origin_ids[o], 900 + k))
            nests = []
            for nest in range(3):
                nests.append(len(nest_destination))
                nest_destination.append(j)
                nest_type.append(nest)
            for m, name in enumerate(MODES):
                mode_nest.append(nests[NEST_OF_MODE[m]])
                mi = len(mode_nest) - 1
                if name in ("car", "ride"):
                    links_a = [(j + m) % ROAD_LINKS, (j + m + 1) % ROAD_LINKS]
                    links_b = [(j + m + 2) % ROAD_LINKS]
                    for links, ps in ((links_a, 0.7), (links_b, 0.9)):
                        r = len(route_mode)
                        route_mode.append(mi)
                        path_size.append(ps)
                        rows.extend(links)
                        cols.extend([r] * len(links))
                    mode_time.append(km / 40.0)
                else:
                    r = len(route_mode)
                    route_mode.append(mi)
                    path_size.append(1.0)
                    rows.append(ROAD_LINKS + (0 if name == "walk" else 1))
                    cols.append(r)
                    mode_time.append(km / (4.8 if name == "walk" else 22.0))
                availability.append(0.0 if (name == "walk" and km > 6.5) else 1.0)
    n_dest_states = len(dest_origin)
    p_dest = jobs / jobs.sum()
    origin_probability = np.bincount(dest_origin, weights=p_dest, minlength=n_orig)
    avail = np.asarray(availability).reshape(n_dest_states, len(MODES))
    base_share = np.array([0.7, 0.1, 0.05, 0.15])
    w = avail * base_share
    p_mode = (w / w.sum(axis=1, keepdims=True) * p_dest[:, None]).ravel()
    incidence = sparse.csc_matrix((np.ones(len(rows)), (rows, cols)),
                                  shape=(ROAD_LINKS + CARRIERS, len(route_mode))).tocsr()
    mode_ind = np.zeros((len(mode_nest), len(MODES) - 1))
    for i in range(len(mode_nest)):
        if i % len(MODES):
            mode_ind[i, i % len(MODES) - 1] = 1.0
    t0 = np.concatenate([0.05 + 0.1 * rng.random(ROAD_LINKS), [0.8, 0.3]])
    cap = np.concatenate([np.full(ROAD_LINKS, 0.25 * demand), [1e12, 1e12]])
    alpha = np.concatenate([np.full(ROAD_LINKS, 0.15), np.zeros(CARRIERS)])
    data = InstanceData(
        origin_probability=origin_probability, destination_origin=np.asarray(dest_origin),
        nest_destination=np.asarray(nest_destination), nest_type=np.asarray(nest_type),
        mode_nest=np.asarray(mode_nest), route_mode=np.asarray(route_mode), link_route_incidence=incidence,
        observed_destination_probability=p_dest, observed_mode_probability=p_mode,
        destination_attributes=np.column_stack([dist, size]),
        mode_attributes=np.column_stack([mode_ind, np.asarray(mode_time)]),
        path_size=np.asarray(path_size), nest_tau=np.ones(3), total_demand=demand, lambda_hat=0.05,
        free_flow_time=t0, capacity=cap, bpr_alpha=alpha, bpr_beta=np.full(ROAD_LINKS + CARRIERS, 4.0),
        mode_availability=np.asarray(availability))
    link_ids = tuple(f"L{a}" for a in range(ROAD_LINKS)) + (None,) * CARRIERS
    return Instance(data=data, origins=tuple(origin_ids), pairs=pd.DataFrame(pairs, columns=["h", "w"]),
                    link_ids=link_ids, observed_destination=p_dest, observed_mode=p_mode, mode_names=MODES,
                    audit={"origins_retained": n_orig, "destination_states": n_dest_states,
                           "route_states": len(route_mode), "link_states": ROAD_LINKS + CARRIERS})


def make_counts() -> DetectorCounts:
    window = pd.Series([400.0, 900.0, 250.0], index=np.array([1, 2, 3], dtype="int64"))
    links = pd.DataFrame({"link": ["L0", "L1", "L2", "L3"], "vds": np.array([1, 1, 2, 3], dtype="int64")})
    return DetectorCounts(window=window, links=links)


def paper_post() -> dict:
    """A post.json-shaped dict holding the paper's county results (tests/reference/paper_county.json)."""
    paper = json.loads((REPO / "tests" / "reference" / "paper_county.json").read_text())
    points = {name: dict(theta=p["theta"], theta_beta_d=p["theta_beta_d"], theta_beta_m=p["theta_beta_m"],
                         losses=p["losses"]) for name, p in paper["points"].items()}
    return dict(instance=dict(dest_attributes=["distance_km", "log_size", "logdist", "match20"]),
                tolerances=paper["tolerances"], points=points)


def acs_shares(origin_ids) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(7)
    return {o: np.array([0.7, 0.1, 0.05, 0.15]) + 0.02 * rng.random(4) for o in origin_ids}


@pytest.fixture
def train():
    return make_instance((101, 102, 103), seed=0)


@pytest.fixture
def test_instance():
    return make_instance((201, 202, 203), seed=1)


@pytest.fixture
def problem(train):
    return InnerProblem(train, lambda0=0.05)


@pytest.fixture
def tight_solver(problem):
    return HLDSolver(problem, SolverConfig(stop_flow=None, max_iter=20000, gtol=1e-12, stall_restarts=0))


@pytest.fixture
def evaluator(problem, test_instance):
    return LossEvaluator(problem, test_instance, acs_shares((101, 102, 103, 201, 202, 203)), make_counts(),
                         draws=200, seed=20260917)


def _data_ready() -> bool:
    from hldcal.config import load_config
    from hldcal.instance import check_inputs

    try:
        check_inputs(load_config(REPO / "configs" / "smoke.toml"), counts=True)
    except FileNotFoundError:
        return False
    return True


def _mosek_ready() -> bool:
    try:
        import cvxpy as cp
        import mosek

        env = mosek.Env()
        env.checkoutlicense(mosek.feature.pton)
        return "MOSEK" in cp.installed_solvers()
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(config, items):
    skip_data = None if _data_ready() else pytest.mark.skip(reason="prepared data, network and counts not found")
    mosek_ok = None
    for item in items:
        if "data" in item.keywords and skip_data is not None:
            item.add_marker(skip_data)
        if "mosek" in item.keywords:
            if mosek_ok is None:
                mosek_ok = _mosek_ready()
            if not mosek_ok:
                item.add_marker(pytest.mark.skip(reason="MOSEK or its license is not available"))
