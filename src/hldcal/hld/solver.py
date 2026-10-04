"""The HLD corrector: L-BFGS-B on the reduced dual over (beta, xi >= 0) with diagonal curvature seeding.

Stopping and restart rules (SolverConfig):
  stop      moment residual < stop_moment and the stop_quantile of the flow residual < stop_flow;
  stall     moment block converged and the flow residual has not improved by 2% for stall_patience oracle calls:
            return the best point; a stalled solve is restarted from that point up to stall_restarts times;
  re-seed   after the seeding calls, the flow residual has not improved by 2% for reseed_patience calls: restart
            L-BFGS-B at once from the current point with the diagonal seed recomputed there (at most reseed_max).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from .._typing import ArrayLike, FloatArray
from ..config import SolverConfig
from .oracle import Loading
from .problem import InnerProblem
from .sensitivity import diagonal_scaling, implicit_sensitivity, taste_curvature_scaling

logger = logging.getLogger("hldcal")


class _Stop(Exception):
    pass


Start = tuple[ArrayLike, ArrayLike, ArrayLike]


@dataclass
class SolveResult:
    """One inner solve: z = (beta_D, beta_M, xi), its loading, cost and residuals, and how it stopped.

    calls, seconds and iterations (L-BFGS-B iterations; None for the conic solver) add up over re-seeds and stall
    restarts. converged is True when the flow stop rule was met or L-BFGS-B reported success, and False after a
    stall, a re-seed or an iterate stop.
    """

    z: FloatArray
    beta_d: FloatArray
    beta_m: FloatArray
    xi: FloatArray
    loading: Loading | None
    calls: int
    seconds: float
    iterations: int | None
    residual: float
    residual_moment: float
    residual_flow: float
    residual_flow_q: float
    converged: bool
    how: str
    s: FloatArray
    xi_positive: int = 0

    def to_json(self) -> dict[str, Any]:
        """Scalars and coefficients for run.json; theta is the natural-scale triple (theta_D, theta_M, lambda)."""
        return dict(theta=np.exp(self.s).tolist(), beta_d=self.beta_d.tolist(), beta_m=self.beta_m.tolist(),
                    iterations=self.iterations, calls=self.calls,
                    seconds=self.seconds, residual=self.residual, residual_moment=self.residual_moment,
                    residual_flow=self.residual_flow, residual_flow_q=self.residual_flow_q,
                    converged=self.converged, how=self.how, xi_positive=self.xi_positive)


def _accumulate(sol: SolveResult, earlier: SolveResult) -> None:
    """Add an earlier segment's calls, seconds and iterations to sol."""
    sol.calls += earlier.calls
    sol.seconds += earlier.seconds
    sol.iterations = (sol.iterations or 0) + (earlier.iterations or 0)


def _quantile(values: FloatArray, q: float) -> float:
    return float(values.max()) if q >= 1.0 else float(np.quantile(values, q))


class HLDSolver:
    """The HLD inner solver: solve(s) for one equilibrium, sensitivity(z, s) for dz/ds at a solution."""

    def __init__(self, problem: InnerProblem, cfg: SolverConfig | None = None) -> None:
        self.problem = problem
        self.cfg = cfg or SolverConfig()

    def _solve_reseeded(self, s: FloatArray, start: Start | None = None, label: str = "", **kw: Any) -> SolveResult:
        sol = self.solve_once(s, start=start, label=label, **kw)
        n = 0
        while sol.how.startswith("reseed"):
            n += 1
            nxt = self.solve_once(s, start=self.problem.parts(sol.z), label=f"{label}+s{n}",
                                  reseed=n < self.cfg.reseed_max, **kw)
            _accumulate(nxt, sol)
            sol = nxt
        return sol

    def solve(self, s: ArrayLike, start: Start | None = None, *, max_iter: int | None = None,
              stop_flow: float | None = None, label: str = "") -> SolveResult:
        """Solve at s from start = (beta_d, beta_m, xi) or from zero, with re-seeds and stall restarts."""
        s = np.asarray(s, float)
        kw = dict(max_iter=max_iter, stop_flow=stop_flow)
        sol = self._solve_reseeded(s, start=start, label=label, **kw)
        target = (stop_flow if stop_flow is not None else self.cfg.stop_flow) is not None
        missed = lambda r: r.how.startswith("stalled") or (target and r.how == "cap/tol")
        for k in range(self.cfg.stall_restarts):
            if not missed(sol):
                break
            logger.info(f"  restart {k + 1}/{self.cfg.stall_restarts} from the last point [{sol.how}] "
                        f"(q{self.cfg.stop_quantile:g} {sol.residual_flow_q:.1e})")
            nxt = self._solve_reseeded(s, start=self.problem.parts(sol.z), label=f"{label}+r{k + 1}", **kw)
            _accumulate(nxt, sol)
            if missed(nxt) and nxt.residual_flow_q >= sol.residual_flow_q:
                sol.calls, sol.seconds, sol.iterations = nxt.calls, nxt.seconds, nxt.iterations
                break
            sol = nxt
        return sol

    def solve_once(self, s: ArrayLike, start: Start | None = None, max_iter: int | None = None,
                   gtol: float | None = None, label: str = "", stop_flow: float | None = None,
                   on_iterate: Callable[[FloatArray, dict], bool] | None = None, reseed: bool = True) -> SolveResult:
        """One L-BFGS-B run. on_iterate(z, residuals) runs at every iterate and stops the run if it returns True."""
        cfg, P = self.cfg, self.problem
        s = np.asarray(s, float)
        max_iter = max_iter or cfg.max_iter
        gtol = cfg.gtol if gtol is None else gtol
        stop_flow = cfg.stop_flow if stop_flow is None else stop_flow
        floor = P.floor(s)
        scale = P.price_scale
        split = P.split
        fi = P.free_index
        rules = stop_flow is not None
        st = {"x": None, "best": np.inf, "best_x": None, "best_at": 0, "n": 0, "how": "",
              "rs_best": np.inf, "rs_at": 0, "live": False}
        last: dict[str, float] = {}

        def objective(vec: FloatArray) -> tuple[float, FloatArray]:
            beta_d = vec[:P.nd]
            beta_m = vec[P.nd:split]
            xi_scaled = vec[split:]
            price = floor.copy()
            price[fi] = price[fi] + xi_scaled * scale
            value, g_d, g_m, g_price, loading = P.gradient(beta_d, beta_m, price, s)
            if rules or on_iterate is not None:
                r_abs = np.abs(P.congestion_residual(xi_scaled * scale, loading, s))
                r_mom = float(max(np.abs(g_d).max(), np.abs(g_m).max()))
                r_max = float(r_abs.max())
                r_flow = r_max if cfg.stop_quantile >= 1.0 else float(np.quantile(r_abs, cfg.stop_quantile))
                last.update(mom=r_mom, flow_q=r_flow, flow_max=r_max)
            if rules:
                st["n"] += 1
                if r_mom < cfg.stop_moment:
                    if r_flow < 0.98 * st["best"]:
                        st["best"], st["best_x"], st["best_at"] = r_flow, vec.copy(), st["n"]
                    if r_flow < stop_flow:
                        st["x"] = vec.copy()
                        st["how"] = f"flow(q{cfg.stop_quantile:g})<{stop_flow:g},mom<{cfg.stop_moment:g}"
                        raise _Stop
                    if st["n"] - st["best_at"] > cfg.stall_patience:
                        st["x"] = st["best_x"]
                        st["how"] = f"stalled at {st['best']:.1e} for {cfg.stall_patience} calls"
                        raise _Stop
                if reseed and cfg.reseed_patience is not None and st["live"]:
                    if r_flow < 0.98 * st["rs_best"]:
                        st["rs_best"], st["rs_at"] = r_flow, st["n"]
                    elif st["n"] - st["rs_at"] > cfg.reseed_patience:
                        st["x"] = vec.copy()
                        st["how"] = f"reseed (flow q {st['rs_best']:.1e} flat for {cfg.reseed_patience} calls)"
                        raise _Stop
            return value, np.concatenate([g_d, g_m, g_price[fi] * scale])

        if start is None:
            x0 = np.concatenate([np.zeros(split), np.zeros(P.n_cong)])
        else:
            beta_d, beta_m, xi = start
            x0 = np.concatenate([beta_d, beta_m, np.maximum(xi, 0.0) / scale])
        bounds = [(None, None)] * split + [(0.0, None)] * P.n_cong
        calls0 = P.calls
        t = time.time()
        nit = 0
        try:
            seed = np.ones(x0.size)
            seed[:split] = taste_curvature_scaling(lambda v: objective(v)[1], x0, split)
            # per-link curvature (1/N) df/dxi of the inverse BPR latency, at max(xi, median positive xi)
            lam = float(np.exp(s[2]))
            t0, a_, b_, c_ = P.t0[fi], P.alpha[fi], P.bpr_beta[fi], P.capacity[fi]
            xi0 = x0[split:] * scale
            xref = float(np.median(xi0[xi0 > 0])) if np.any(xi0 > 0) else float(np.median(lam * t0))
            u = np.maximum(xi0, xref) / (lam * t0 * a_)
            curv = c_ / (b_ * lam * t0 * a_) * np.power(u, 1.0 / b_ - 1.0) / P.total_demand * scale * scale
            typx = float(np.median(curv))
            seed[split:] = np.sqrt(typx / np.clip(curv, 1e-3 * typx, 1e3 * typx))
            f = lambda v: (lambda r: (r[0], r[1] * seed))(objective(v * seed))
            b = [(lo if lo is None else lo / seed[j], hi) for j, (lo, hi) in enumerate(bounds)]

            def callback(xk: FloatArray) -> None:
                nonlocal nit
                nit += 1
                if on_iterate is not None and on_iterate(xk * seed, dict(last)):
                    st["x"] = xk * seed
                    st["how"] = "iterate stop"
                    raise _Stop

            st["live"] = True
            res = minimize(f, x0 / seed, jac=True, method="L-BFGS-B", bounds=b, callback=callback,
                           options={"maxiter": max_iter, "maxfun": max(2 * max_iter, 15000), "ftol": 1e-16,
                                    "gtol": gtol})
            x = res.x * seed
            converged = bool(res.success)
            how = "cap/tol"
        except _Stop:
            x = st["x"]
            how = st["how"]
            converged = how.startswith("flow(")
        beta_d = x[:P.nd]
        beta_m = x[P.nd:split]
        xi = np.maximum(x[split:], 0.0) * scale
        z = np.concatenate([beta_d, beta_m, xi])
        R, loading = P.residual(z, s)
        sol = SolveResult(z=z, beta_d=beta_d, beta_m=beta_m, xi=xi, loading=loading, calls=P.calls - calls0,
                          seconds=time.time() - t, iterations=nit, residual=float(np.abs(R).max()),
                          residual_moment=float(np.abs(R[:split]).max()),
                          residual_flow=float(np.abs(R[split:]).max()),
                          residual_flow_q=_quantile(np.abs(R[split:]), cfg.stop_quantile), converged=converged,
                          how=how, s=s, xi_positive=int((xi > 1e-12).sum()))
        logger.info(f"  solve{label}: theta=({np.exp(s[0]):.4g},{np.exp(s[1]):.4g}) lam={np.exp(s[2]):.4g} "
                    f"it={nit} calls={sol.calls} {sol.seconds:.0f}s [{how}] |R|={sol.residual:.2e} "
                    f"(mom {sol.residual_moment:.1e} flow {sol.residual_flow:.1e} q{cfg.stop_quantile:g} "
                    f"{sol.residual_flow_q:.1e}) beta_d={np.round(beta_d, 4)} b_time={beta_m[-1]:.4f} "
                    f"xi>0:{sol.xi_positive}/{P.n_cong}")
        return sol

    def sensitivity(self, z: FloatArray, s: ArrayLike, rtol: float = 1e-6, restart: int = 40, maxiter: int = 20,
                    **_: Any) -> tuple[FloatArray, list[dict[str, Any]]]:
        """Implicit-differentiation sensitivities U = dz/ds (columns: theta_D, theta_M, lambda in log scale)."""
        s = np.asarray(s, float)
        D = diagonal_scaling(self.problem, z, s)
        return implicit_sensitivity(self.problem, z, s, D, rtol=rtol, restart=restart, maxiter=maxiter)
