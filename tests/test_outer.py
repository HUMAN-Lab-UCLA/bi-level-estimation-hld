import cvxpy as cp
import numpy as np
import pytest

from conftest import make_counts
from hldcal.config import OuterConfig, scales
from hldcal.hld import InnerProblem
from hldcal.losses import LossEvaluator
from hldcal.outer import Filter, calibrate, local_model, local_step, violation
from hldcal.runlog import RunRecorder


def test_violation():
    assert violation({"L_M": 4.0, "L_f": 1.0}, 4.0, 1.0) == 0.0
    assert np.isclose(violation({"L_M": 4.4, "L_f": 1.1}, 4.0, 1.0), 0.2)


def test_filter_acceptance_and_dominance():
    f = Filter(gamma=1e-4)
    assert f.acceptable(1.0, 5.0)
    f.add(0.5, 4.0)
    assert not f.acceptable(0.5, 4.0)
    assert f.acceptable(0.4, 4.5)
    assert f.acceptable(0.6, 3.9)
    assert not f.acceptable(0.2, 4.1, current=(0.1, 4.0))
    f.add(0.1, 3.0)
    assert f.entries == [(0.1, 3.0)]


def _point(tight_solver, evaluator, s):
    sol = tight_solver.solve(s)
    U, _ = tight_solver.sensitivity(sol.z, s)
    return sol, U, evaluator.losses(sol.z, s, detail=True)


def test_local_step_respects_trust_region_and_box(tight_solver, evaluator):
    s = scales(0.5, 0.8, 0.6)
    sol, U, det = _point(tight_solver, evaluator, s)
    delta = 0.25
    d, pred, ell, info = local_step(evaluator, sol.z, s, U, det["L_M"] + 1.0, det["L_f"] + 1.0, delta, det,
                                    (0.02, 0.001, 10.0))
    assert info["status"] == "solved"
    assert np.max(np.abs(d)) <= delta + 1e-7
    t = s + d
    assert t[0] <= t[1] + 1e-7 and t[1] <= 1e-7 and t[0] >= np.log(0.02) - 1e-7
    assert np.isclose(pred, ell.sum())
    assert pred <= det["L_D"] + 1e-9


def test_local_step_phase1_when_infeasible(tight_solver, evaluator):
    s = scales(0.5, 0.8, 0.6)
    sol, U, det = _point(tight_solver, evaluator, s)
    d, _, _, info = local_step(evaluator, sol.z, s, U, 1e-3, 1e-3, 0.1, det, (0.02, 0.001, 10.0))
    assert info["status"] == "phase1"
    assert np.max(np.abs(d)) <= 0.1 + 1e-7


def test_local_step_after_a_solver_failure(tight_solver, evaluator, monkeypatch):
    s = scales(0.5, 0.8, 0.6)
    sol, U, det = _point(tight_solver, evaluator, s)
    solve, calls, errors = local_model._solve, [], [cp.error.SolverError("clarabel broke"), KeyError("bug")]

    def first_fails(problem):
        calls.append(problem)
        if len(calls) == 1:
            raise errors[0]
        solve(problem)

    monkeypatch.setattr(local_model, "_solve", first_fails)
    _, _, _, info = local_step(evaluator, sol.z, s, U, det["L_M"] + 1.0, det["L_f"] + 1.0, 0.25, det)
    assert info["status"] == "phase1" and info["model_error"] == "clarabel broke" and len(calls) == 2
    calls.clear()
    errors.pop(0)
    with pytest.raises(KeyError):
        local_step(evaluator, sol.z, s, U, det["L_M"] + 1.0, det["L_f"] + 1.0, 0.25, det)


def test_start_outside_the_box_fails_before_any_solve(problem, evaluator):
    class NoSolve:
        def solve(self, *args, **kwargs):
            raise AssertionError("solved")

    for start in ((1.0, 0.5, 1.0), (0.01, 0.5, 1.0), (0.5, 1.0, 20.0)):
        with pytest.raises(ValueError, match="outside the box"):
            calibrate(NoSolve(), evaluator, OuterConfig(start=start))


def test_flow_loss_needs_an_instance(train, test_instance):
    with pytest.raises(TypeError, match="Instance"):
        LossEvaluator(InnerProblem(train.data), test_instance, None, make_counts())


def test_run_recorder_refuses_an_existing_run(tmp_path):
    with RunRecorder(tmp_path) as rec:
        rec.update(final={"iter": 3})
        rec.save_iterate(3, np.zeros(2), np.zeros(3))
    (tmp_path / "post").mkdir()
    with pytest.raises(FileExistsError, match="--overwrite"):
        RunRecorder(tmp_path)
    with RunRecorder(tmp_path, overwrite=True):
        pass
    assert not (tmp_path / "iterates").exists() and not (tmp_path / "run.json").exists()
    assert (tmp_path / "post").is_dir()


def test_calibrate_one_iteration(tmp_path, problem, evaluator):
    from hldcal.config import SolverConfig
    from hldcal.hld import HLDSolver

    solver = HLDSolver(problem, SolverConfig())
    cfg = OuterConfig(max_outer=1, bootstrap_draws=200, resolution_factor=0.0)
    with RunRecorder(tmp_path) as rec:
        res = calibrate(solver, evaluator, cfg, rec)
    assert res.tolerances["eps_M"] > 0 and res.tolerances["eps_f"] > 0
    assert len(res.history) >= 1 and res.history[0]["iter"] == 0
    assert (tmp_path / "run.json").exists() and (tmp_path / "iterates" / "it0.npz").exists()
    assert res.final["stop"]
    assert res.losses["L_D"] <= res.history[0]["L_D"] + 1e-12
    assert res.history[0]["solve"]["converged"] and isinstance(res.history[0]["solve"]["iterations"], int)


def test_calibrate_needs_counts(problem, evaluator):
    from hldcal.hld import HLDSolver

    evaluator.counts = None
    with pytest.raises(ValueError):
        calibrate(HLDSolver(problem), evaluator, OuterConfig(max_outer=1))
