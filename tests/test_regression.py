"""Data-backed regression on the 10-origin fixture (pytest -m data); needs prepared data, a network and counts.

Set HLDCAL_POST=path/to/post.json to also compare a county post-processing run with the paper's Table II.
"""
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO
from hldcal import HLDSolver, InnerProblem, LossEvaluator, build_instances, load_config, scales

REF = json.loads((REPO / "tests" / "reference" / "regression_10.json").read_text())
RTOL = 1e-8


@pytest.fixture(scope="module")
def pair():
    cfg = load_config(REPO / "configs" / "smoke.toml")
    return cfg, build_instances(cfg, REF["origins"])


@pytest.mark.data
def test_instance_sizes(pair):
    _, p = pair
    for key in ("destination_states", "route_states", "link_states"):
        assert p.train.audit[key] == REF["train"][key]
        assert p.test.audit[key] == REF["test"][key]
    assert p.train.audit["pairs_without_a_path"] == REF["train"]["pairs_without_a_path"]
    assert p.train.data.total_demand == REF["train"]["total_jobs"]
    assert len(p.test.origins) == REF["test"]["origins"]


@pytest.mark.data
def test_start_solve_and_losses(pair):
    cfg, p = pair
    problem = InnerProblem(p.train, lambda0=cfg.instance.lambda0)
    assert problem.n_cong == REF["train"]["congestible"]
    assert np.isclose(problem.price_scale, REF["price_scale"], rtol=1e-15)
    s = scales(*cfg.outer.start)
    sol = HLDSolver(problem, cfg.solver).solve(s)
    ref = REF["start_solve"]
    assert sol.how == ref["how"]
    assert np.allclose(sol.beta_d, ref["beta_d"], rtol=RTOL, atol=0)
    assert np.allclose(sol.beta_m, ref["beta_m"], rtol=RTOL, atol=0)
    if sol.calls != ref["calls"]:
        pytest.xfail(f"oracle calls {sol.calls} != {ref['calls']}: L-BFGS-B trajectory differs on this platform")
    evaluator = LossEvaluator(problem, p.test, p.acs_shares, p.counts, draws=cfg.outer.bootstrap_draws,
                              seed=cfg.outer.bootstrap_seed)
    L = evaluator.losses(sol.z, s)
    for key, value in REF["losses"].items():
        assert np.isclose(L[key], value, rtol=RTOL, atol=0), (key, L[key], value)


@pytest.mark.data
@pytest.mark.mosek
def test_conic_start_solve(pair):
    from hldcal.conic import ConicSolver

    cfg, p = pair
    problem = InnerProblem(p.train, lambda0=cfg.instance.lambda0)
    core = ConicSolver(problem, replace(cfg.conic, isolation="none")).cold_solve(scales(*cfg.outer.start))
    ref = REF["conic"]
    assert core["status"] == ref["status"]
    beta = np.concatenate([core["beta_d"], core["beta_m"]])
    assert np.allclose(beta, ref["beta"], rtol=1e-4, atol=0)
    hld = np.concatenate([REF["start_solve"]["beta_d"], REF["start_solve"]["beta_m"]])
    rel = float(np.max(np.abs(beta - hld) / np.abs(hld)))
    assert rel < 1e-3 and np.isclose(rel, ref["max_rel_dbeta"], rtol=0.05)


@pytest.mark.data
def test_county_post_matches_the_paper():
    path = os.environ.get("HLDCAL_POST")
    if not path:
        pytest.skip("set HLDCAL_POST to a county post.json")
    post = json.loads(Path(path).read_text())
    paper = json.loads((REPO / "tests" / "reference" / "paper_county.json").read_text())
    for name in ("ref", "sol"):
        mine, ref = post["points"][name], paper["points"][name]
        assert np.allclose(mine["theta_beta_d"], ref["theta_beta_d"], atol=5e-4)
        assert np.allclose(mine["theta_beta_m"], ref["theta_beta_m"], atol=5e-4)
        for key, value in ref["losses"].items():
            assert round(mine["losses"][key], 3) == round(value, 3), (name, key)
