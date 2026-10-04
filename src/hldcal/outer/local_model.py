"""The local convex model of the outer step.

Along the sensitivity columns U the held-out log-probabilities, L_M and L_f are linearized by central differences
(h = 1e-3). The step d minimizes the renormalized affine log-probability model of L_D subject to the linearized
tolerances, the trust region ||d||_inf <= Delta and the box theta_min <= theta_D <= theta_M <= 1,
lam_min <= lambda <= lam_max. If that is infeasible, or Clarabel fails on it, a phase-1 step minimizes the relative
violation. CVXPY's "Solution may be inaccurate" warning is silenced: the status goes to the step record, and every
trial step is re-solved and filtered anyway.
"""
from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from .._typing import FloatArray

if TYPE_CHECKING:
    import cvxpy

    from ..losses import LossEvaluator

logger = logging.getLogger("hldcal")


def _solve(problem: cvxpy.Problem) -> None:
    import cvxpy as cp

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate", category=UserWarning)
        problem.solve(solver=cp.CLARABEL)


def local_step(evaluator: LossEvaluator, z: FloatArray, s: FloatArray, U: FloatArray, eps_M: float, eps_f: float,
               delta: float, det0: dict[str, Any], bounds: tuple[float, float, float] = (0.02, 0.001, 10.0)
               ) -> tuple[FloatArray, float, FloatArray, dict[str, Any]]:
    """Returns (d, predicted L_D, predicted per-origin losses, info).

    info['status'] is 'solved' or 'phase1'; info['solver_status'] is the CVXPY status of that solve, so an
    'optimal_inaccurate' local model shows in run.json; info['model_error'] holds the solver error that sent the step
    to phase 1, if any.
    """
    import cvxpy as cp

    theta_min, lam_min, lam_max = bounds
    split = evaluator.problem.split
    h = 1e-3
    logq0 = det0["logq"]
    B = np.zeros((logq0.size, 3))
    gM = np.zeros(3)
    gf = np.zeros(3)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        zp = z + h * U[:, k]
        zm = z - h * U[:, k]
        zp[split:] = np.maximum(zp[split:], 0.0)
        zm[split:] = np.maximum(zm[split:], 0.0)
        Lp = evaluator.losses(zp, s + e, detail=True)
        Lm = evaluator.losses(zm, s - e, detail=True)
        B[:, k] = (Lp["logq"] - Lm["logq"]) / (2 * h)
        gM[k] = (Lp["L_M"] - Lm["L_M"]) / (2 * h)
        gf[k] = (Lp["L_f"] - Lm["L_f"]) / (2 * h)
    w, O, groups = evaluator.t_w, evaluator.t_O, evaluator.t_groups
    d = cp.Variable(3)
    a = logq0 + B @ d
    lse = cp.hstack([cp.log_sum_exp(a[g]) for g in groups if g.size])
    Og = np.array([O[i] for i, g in enumerate(groups) if g.size])
    LD_model = -w @ a + Og @ lse
    box = [cp.norm(d, "inf") <= delta, s[0] + d[0] <= s[1] + d[1], s[1] + d[1] <= 0.0,
           s[0] + d[0] >= np.log(theta_min), s[2] + d[2] >= np.log(lam_min), s[2] + d[2] <= np.log(lam_max)]
    cM = det0["L_M"] + gM @ d <= eps_M
    cf = det0["L_f"] + gf @ d <= eps_f
    status, duals, model_error = "solved", None, None
    model = cp.Problem(cp.Minimize(LD_model), [cM, cf] + box)
    try:
        _solve(model)
    except cp.error.SolverError as error:
        model_error = str(error)
        logger.warning(f"  local model failed ({model_error}); taking the phase-1 step")
    solver_status = model.status
    if d.value is not None:
        duals = dict(mult_M=float(np.asarray(cM.dual_value).ravel()[0]) if cM.dual_value is not None else None,
                     mult_f=float(np.asarray(cf.dual_value).ravel()[0]) if cf.dual_value is not None else None)
    else:
        v = cp.Variable(2, nonneg=True)
        restoration = [det0["L_M"] + gM @ d <= eps_M + v[0], det0["L_f"] + gf @ d <= eps_f + v[1]] + box
        # the tiny quadratic term only picks the shortest of equivalent restoration steps
        phase1 = cp.Problem(cp.Minimize(v[0] / eps_M + v[1] / eps_f + 1e-8 * cp.sum_squares(d)), restoration)
        _solve(phase1)
        status, solver_status = "phase1", phase1.status
        if d.value is None:
            raise RuntimeError(f"the phase-1 step failed ({phase1.status}) at theta = {np.round(np.exp(s), 6)}: no "
                               "step satisfies the trust region and the box theta_min <= theta_D <= theta_M <= 1, "
                               "lam_min <= lambda <= lam_max")
    dv = np.asarray(d.value, float).ravel()
    ell_pred = evaluator.per_origin(logq0 + B @ dv)
    pred = dict(L_M=float(det0["L_M"] + gM @ dv), L_f=float(det0["L_f"] + gf @ dv))
    return dv, float(ell_pred.sum()), ell_pred, dict(status=status, solver_status=solver_status, gM=gM.tolist(),
                                                      gf=gf.tolist(), duals=duals, pred=pred, model_error=model_error)
