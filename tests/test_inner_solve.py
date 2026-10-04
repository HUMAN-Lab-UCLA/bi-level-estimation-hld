import os

import numpy as np
import pytest

from hldcal.config import ConicConfig, SolverConfig, scales
from hldcal.conic.formulation import build_conic_problem
from hldcal.conic.scaling import moment_column_scaling, rescale_moment_columns
from hldcal.hld import HLDSolver, InnerProblem

S = scales(0.7, 0.9, 0.8)


def test_hld_solve_matches_moments_and_flows(tight_solver):
    sol = tight_solver.solve(S)
    assert sol.residual_moment < 1e-6
    assert sol.residual_flow < 1e-6
    observed = tight_solver.problem.data.observed_mode_moments
    assert np.allclose(sol.loading.mode_moments, observed, atol=1e-6)


def test_paper_stop_rule(problem):
    sol = HLDSolver(problem, SolverConfig()).solve(scales(1, 1, 1))
    assert sol.how.startswith("flow(") and sol.converged
    assert sol.residual_moment < 1e-4 and sol.residual_flow_q < 4e-3
    assert isinstance(sol.iterations, int) and sol.iterations > 0
    assert sol.to_json()["iterations"] == sol.iterations


def test_reseed_path(problem, tight_solver):
    cfg = SolverConfig(stop_flow=1e-14, stall_patience=10**6, stall_restarts=0, reseed_patience=1, reseed_max=3)
    solver = HLDSolver(problem, cfg)
    once = solver.solve_once(S)
    assert once.how.startswith("reseed") and not once.converged
    sol = solver.solve(S)
    assert not sol.how.startswith("reseed")
    assert sol.iterations > once.iterations and sol.calls > once.calls
    assert np.allclose(sol.z[:problem.split], tight_solver.solve(S).z[:problem.split], atol=1e-5)


def test_stall_path_keeps_the_better_point(problem):
    cfg = SolverConfig(stop_flow=1e-14, stop_moment=1e3, stall_patience=2, stall_restarts=2, reseed_patience=None)
    solver = HLDSolver(problem, cfg)
    once = solver.solve_once(S)
    assert once.how.startswith("stalled") and not once.converged
    sol = solver.solve(S)
    assert sol.how.startswith("stalled") and sol.calls == 2 * once.calls and not sol.converged
    assert sol.iterations == 2 * once.iterations
    assert sol.residual_flow_q == once.residual_flow_q


def test_warm_start_converges_fast(problem, tight_solver):
    cold = tight_solver.solve(S)
    solver = HLDSolver(problem, SolverConfig())
    warm = solver.solve(S, start=problem.parts(cold.z))
    assert warm.how.startswith("flow(") and warm.calls < cold.calls


def _conic_solve(problem, s):
    import cvxpy as cp

    aD, aM = problem.alphas(s)
    scaling = moment_column_scaling(problem.data)
    data = rescale_moment_columns(problem.data_at(s), scaling)
    prob, refs = build_conic_problem(data, entropy_weights=(1.0 + aD, 1.0 + aM))
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    beta = np.concatenate([np.asarray(refs["moment"]["destination"].dual_value).ravel() / scaling.destination,
                           np.asarray(refs["moment"]["mode"].dual_value).ravel() / scaling.mode])
    return prob, beta, np.asarray(refs["flow_share"].value).ravel()


def test_conic_formulation_agrees_with_hld(problem, tight_solver):
    sol = tight_solver.solve(S)
    prob, beta_c, flow_c = _conic_solve(problem, S)
    assert prob.status == "optimal"
    beta_h = np.concatenate([sol.beta_d, sol.beta_m])
    assert np.allclose(beta_c, beta_h, rtol=1e-4, atol=1e-5)
    assert np.allclose(flow_c, sol.loading.link_flow_share, rtol=1e-4, atol=1e-6)
    aD, aM = problem.alphas(S)
    d = problem.data
    primal = prob.value - aD * d.destination_entropy_target - aM * d.mode_entropy_target
    price = problem.price_from_xi(sol.xi, S)
    dual, *_ = problem.gradient(sol.beta_d, sol.beta_m, price, S)
    assert np.isclose(primal, dual, rtol=1e-6, atol=1e-7)


@pytest.mark.mosek
def test_conic_solver_with_mosek(problem, tight_solver):
    from hldcal.conic import ConicSolver

    sol = tight_solver.solve(S)
    conic = ConicSolver(problem, ConicConfig(isolation="none")).solve(S)
    assert conic.converged
    rel = np.abs(np.concatenate([conic.beta_d, conic.beta_m]) - np.concatenate([sol.beta_d, sol.beta_m]))
    assert np.max(rel / np.maximum(1.0, np.abs(np.concatenate([sol.beta_d, sol.beta_m])))) < 1e-3


@pytest.mark.mosek
def test_conic_sensitivity_matches_the_implicit_one(problem, tight_solver):
    from hldcal.conic import ConicSolver

    conic = ConicSolver(problem, ConicConfig(isolation="none", fd_parallel=True, fd_step=0.01))
    U_fd, info = conic.sensitivity(conic.solve(S).z, S)
    assert [row["direction"] for row in info] == [0, 1, 2]
    sol = tight_solver.solve(S)
    U, _ = tight_solver.sensitivity(sol.z, S, rtol=1e-10, maxiter=50)
    split = problem.split
    scale = np.abs(U[:split]).max(axis=0)
    assert np.all(np.abs(U_fd[:split] - U[:split]) <= 0.02 * scale)


@pytest.mark.mosek
def test_calibrate_with_the_conic_inner_solver(problem, evaluator):
    from hldcal.config import OuterConfig
    from hldcal.conic import ConicSolver
    from hldcal.outer import calibrate

    conic = ConicSolver(problem, ConicConfig(isolation="none", fd_parallel=True))
    res = calibrate(conic, evaluator, OuterConfig(max_outer=1, bootstrap_draws=200, resolution_factor=0.0))
    assert res.final["stop"] and len(res.history) >= 1
    assert res.history[0]["solve"]["how"] == "MOSEK optimal"
    assert len(conic.conic_log) >= 4


def test_parallel_fd_threads():
    assert ConicConfig(threads=184).parallel_fd_threads() == 61
    assert ConicConfig(threads=184, fd_threads=7).parallel_fd_threads() == 7
    assert ConicConfig().parallel_fd_threads() == max(1, (os.cpu_count() or 3) // 3)


def test_inner_problem_bookkeeping(train):
    p = InnerProblem(train, lambda0=0.05)
    assert p.n_cong == 4 and p.split == 6
    assert np.isclose(p.price_scale, 10 * np.median(0.05 * train.data.free_flow_time[:4]))
    price = p.price_from_xi(np.ones(4), scales(1, 1, 2.0))
    assert np.allclose(price[4:], 2.0 * train.data.free_flow_time[4:])
