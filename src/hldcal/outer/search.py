"""The epsilon-constraint outer search over s = log(theta_D, theta_M, lambda).

    min L_D(s)  subject to  L_M(s) <= eps_M,  L_f(s) <= eps_f,   (eps_M, eps_f) = losses at the start s_ref

Each iteration: sensitivities U = dz/ds at the current solution, a local convex step d (local_model), the
predictor z + U d, the corrector at s + d, then acceptance by the filter with f-type sufficient decrease
(actual >= 0.1 predicted) and the stay-feasible rule. Delta doubles after a good full step (ratio > 0.75) and
halves on rejection. Stops: predicted decrease below resolution_factor x paired-bootstrap SE (at full radius),
|d| < 1e-3, Delta < 0.03, or max_outer.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .._typing import ArrayLike, FloatArray, InnerSolver
from ..config import OuterConfig, scales
from .filter import Filter, violation
from .local_model import local_step

if TYPE_CHECKING:
    from ..hld.solver import SolveResult
    from ..losses import LossEvaluator
    from ..runlog import RunRecorder

logger = logging.getLogger("hldcal")
KEYS = ("L_D", "L_M", "L_f", "R2", "CPC")


@dataclass
class OuterResult:
    """The final iterate (log scales s, unknowns z), its losses, the tolerances and the iteration history."""

    s: FloatArray
    z: FloatArray
    losses: dict[str, float]
    tolerances: dict[str, float]
    history: list[dict[str, Any]] = field(default_factory=list)
    final: dict[str, Any] = field(default_factory=dict)


def _record(recorder: RunRecorder | None, **values: Any) -> None:
    if recorder is not None:
        recorder.update(**values)


def check_box(s: ArrayLike, cfg: OuterConfig) -> None:
    """Raise ValueError unless theta_min <= theta_D <= theta_M <= 1 and lam_min <= lambda <= lam_max at s."""
    th_D, th_M, lam = np.exp(np.asarray(s, float))
    tol = 1e-12
    if not (cfg.theta_min * (1 - tol) <= th_D <= th_M * (1 + tol) and th_M <= 1 + tol
            and cfg.lam_min * (1 - tol) <= lam <= cfg.lam_max * (1 + tol)):
        raise ValueError(f"start (theta_D, theta_M, lambda) = ({th_D:.6g}, {th_M:.6g}, {lam:.6g}) lies outside the box "
                         f"{cfg.theta_min:g} <= theta_D <= theta_M <= 1, {cfg.lam_min:g} <= lambda <= {cfg.lam_max:g} "
                         "(outer.theta_min, outer.lam_min, outer.lam_max): move outer.start inside it")


def calibrate(solver: InnerSolver, evaluator: LossEvaluator, cfg: OuterConfig | None = None,
              recorder: RunRecorder | None = None, s0: ArrayLike | None = None,
              eps: tuple[float, float] | None = None) -> OuterResult:
    """Run the outer search from s0 (log scales; default cfg.start) with tolerances eps (default from cfg).

    ``solver`` is an HLDSolver or a ConicSolver. Records in run.json store scales on the natural scale under 'theta'.
    """
    cfg = cfg or OuterConfig()
    if evaluator.counts is None:
        raise ValueError("calibration needs traffic counts for the flow loss L_f (see docs/data.md)")
    t_stage = time.time()
    s = np.asarray(scales(*cfg.start) if s0 is None else s0, float)
    check_box(s, cfg)
    sol = None
    if eps is None and cfg.eps_from_start:
        sol = solver.solve(s, label=" start")
        L0 = evaluator.losses(sol.z, s)
        eps = (float(L0["L_M"]), float(L0["L_f"]))
        logger.info(f"  tolerances from the start point: eps_M={eps[0]:.6f} eps_f={eps[1]:.6f}")
    elif eps is None:
        if cfg.eps_M is None or cfg.eps_f is None:
            raise ValueError("set eps_from_start or both eps_M and eps_f")
        eps = (float(cfg.eps_M), float(cfg.eps_f))
    eps_M, eps_f = eps
    tolerances = dict(eps_M=eps_M, eps_f=eps_f, start_solve_seconds=None if sol is None else sol.seconds)
    _record(recorder, tolerances=tolerances)
    result = _outer_loop(solver, evaluator, cfg, recorder, s, eps_M, eps_f, sol)
    result.tolerances = tolerances
    wall = time.time() - t_stage
    _record(recorder, wall_seconds=wall)
    logger.info(f"=== OUTER DONE in {wall:.0f}s ({wall / 3600:.2f} h) ===")
    return result


def _outer_loop(solver: InnerSolver, evaluator: LossEvaluator, cfg: OuterConfig, recorder: RunRecorder | None,
                s0: FloatArray, eps_M: float, eps_f: float, sol0: SolveResult | None) -> OuterResult:
    problem = evaluator.problem
    split = problem.split
    h_small = cfg.feasible_tol if cfg.stay_feasible else 1e-6
    bounds = (cfg.theta_min, cfg.lam_min, cfg.lam_max)
    gmres = dict(rtol=cfg.gmres_rtol, restart=cfg.gmres_restart, maxiter=cfg.gmres_maxiter)
    logger.info(f"OUTER start theta=({np.exp(s0[0]):.4g},{np.exp(s0[1]):.4g}) lam={np.exp(s0[2]):.4g} "
                f"eps_M={eps_M:.4f} eps_f={eps_f:.4f} Delta0={cfg.delta0} res_factor={cfg.resolution_factor}")
    s = np.asarray(s0, float)
    calls0 = problem.calls
    sol = sol0 if sol0 is not None else solver.solve(s, label=" outer0")
    z = sol.z
    det = evaluator.losses(z, s, detail=True)
    L = {k: det[k] for k in KEYS}
    h = violation(L, eps_M, eps_f)
    ell = det["ell"]
    hist = [dict(iter=0, theta=np.exp(s).tolist(), **L, h=h, accepted=True, Delta=cfg.delta0, calls=sol.calls,
                 solve=sol.to_json())]
    if recorder is not None:
        recorder.save_iterate(0, z, s)
    ells = {0: ell}
    logger.info(f"  OUTER it0: L_D={L['L_D']:.5f} L_M={L['L_M']:.4f} L_f={L['L_f']:.4f} h={h:.2e}")
    _record(recorder, outer=hist)
    filt = Filter(cfg.filter_gamma)
    delta = cfg.delta0
    stop = None
    last_local = None
    cur_it = 0
    U = None
    ginfo: list = []
    for it in range(1, cfg.max_outer + 1):
        if U is None:
            U, ginfo = solver.sensitivity(z, s, **gmres)
        else:
            logger.info(f"  OUTER it{it}: sensitivities reused (point unchanged after the rejected step)")
        d, pred_LD, ell_pred, sinfo = local_step(evaluator, z, s, U, eps_M, eps_f, delta, det, bounds)
        pred_dec = L["L_D"] - pred_LD
        se_pred = evaluator.paired_se(ell - ell_pred)
        last_local = dict(step=d.tolist(), pred_dec=pred_dec, se_pred=se_pred, **sinfo)
        logger.info(f"  OUTER it{it} model: d={np.round(d, 4)} status={sinfo['status']} ({sinfo['solver_status']}) "
                    f"pred dL_D={pred_dec:.6f} paired SE={se_pred:.6f} pred L_M={sinfo['pred']['L_M']:.4f} "
                    f"L_f={sinfo['pred']['L_f']:.4f} duals={sinfo['duals']}")
        full_radius = (not cfg.stop_at_full_radius) or delta >= cfg.delta_max * (1 - 1e-9)
        if h <= h_small and cfg.resolution_factor > 0 and pred_dec < cfg.resolution_factor * se_pred and full_radius:
            stop = f"resolution: pred_dec {pred_dec:.2e} < {cfg.resolution_factor:g} x SE {se_pred:.2e}"
            break
        if float(np.max(np.abs(d))) < 1e-3:
            stop = f"step: |d|={float(np.max(np.abs(d))):.1e}"
            break
        s1 = s + d
        zp = z + U @ d
        zp[split:] = np.maximum(zp[split:], 0.0)
        sol1 = solver.solve(s1, start=problem.parts(zp), label=f" outer{it}")
        det1 = evaluator.losses(sol1.z, s1, detail=True)
        L1 = {k: det1[k] for k in KEYS}
        h1 = violation(L1, eps_M, eps_f)
        act_dec = L["L_D"] - L1["L_D"]
        ratio = act_dec / pred_dec if abs(pred_dec) > 1e-12 else float("nan")
        se_act = evaluator.paired_se(ell - det1["ell"])
        ok = filt.acceptable(h1, L1["L_D"], current=(h, L["L_D"]))
        ftype = (h <= h_small) and pred_dec > 0.0
        if not ok:
            accept, why = False, "filter"
        elif ftype:
            accept, why = act_dec >= 0.1 * pred_dec, "f-type"
        else:
            accept, why = True, "h-type"
            filt.add(h, L["L_D"])
        if cfg.stay_feasible and h <= cfg.feasible_tol and h1 > cfg.feasible_tol:
            accept, why = False, f"left the feasible set (h={h1:.1e} > {cfg.feasible_tol:g}, stay_feasible)"
        logger.info(f"  OUTER it{it}: -> theta=({np.exp(s1[0]):.4g},{np.exp(s1[1]):.4g}) lam={np.exp(s1[2]):.4g} | "
                    f"actual dL_D={act_dec:.6f} (paired SE {se_act:.6f}) ratio={ratio:.2f} | L_D={L1['L_D']:.5f} "
                    f"L_M={L1['L_M']:.4f} L_f={L1['L_f']:.4f} h={h1:.2e} | Delta={delta:.3f} accept={accept} ({why})")
        hist.append(dict(iter=it, theta=np.exp(s1).tolist(), **L1, h=h1, accepted=bool(accept), why=why, Delta=delta,
                         pred_dec=pred_dec, se_pred=se_pred, act_dec=act_dec, se_act=se_act, ratio=ratio,
                         step=d.tolist(), local=sinfo, gmres=ginfo, calls=sol1.calls,
                         calls_total=problem.calls - calls0, solve=sol1.to_json()))
        _record(recorder, outer=hist)
        if accept:
            s, sol, L, z, det, h, ell = s1, sol1, L1, sol1.z, det1, h1, det1["ell"]
            cur_it = it
            ells[it] = ell
            U = None
            if recorder is not None:
                recorder.save_iterate(it, z, s)
            if not np.isnan(ratio) and ratio > 0.75 and np.max(np.abs(d)) >= 0.9 * delta:
                delta = min(2 * delta, cfg.delta_max)
        else:
            delta *= 0.5
        if delta < 0.03:
            stop = f"trust region: Delta={delta:.3f}"
            break
    if stop is None:
        stop = f"iteration cap {cfg.max_outer}"
    segment = []
    for k, e in ells.items():
        diff = float((e - ell).sum())
        se = evaluator.paired_se(e - ell)
        segment.append(dict(iter=k, theta=hist[k]["theta"], L_D=hist[k]["L_D"], diff_to_final=diff, se=se,
                            within=bool(abs(diff) <= 1.96 * se)))
    final = dict(theta=np.exp(s).tolist(), **L, h=h, iter=cur_it, stop=stop, calls_total=problem.calls - calls0,
                 last_local=last_local, segment=segment, feasible=bool(h <= h_small))
    _record(recorder, final=final)
    logger.info(f"OUTER end theta=({np.exp(s[0]):.4g},{np.exp(s[1]):.4g}) lam={np.exp(s[2]):.4g} "
                f"L_D={L['L_D']:.5f} L_M={L['L_M']:.4f} L_f={L['L_f']:.4f} h={h:.1e} | {stop} | oracle calls "
                f"{problem.calls - calls0} | segment within 1.96 SE: {[x['iter'] for x in segment if x['within']]}")
    return OuterResult(s=s, z=z, losses=dict(L), tolerances={}, history=hist, final=final)
