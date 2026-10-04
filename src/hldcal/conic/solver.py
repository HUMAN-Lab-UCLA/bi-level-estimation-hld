"""The conic baseline as an inner solver: cold MOSEK solves, forward-difference sensitivities.

Every solve is a fresh interior-point solve of the same inner problem; betas are the moment duals (unscaled) and
xi is recovered from the conic link flows. With isolation 'fork' each solve runs in its own child process, so a
crash or a memory blow-up costs one retry, not the run; forked MOSEK crashes on macOS, so 'auto' forks on Linux
only. With fd_parallel the three finite-difference solves of a step run at once, each on fd_threads threads
(0: max(1, (threads or CPU count) // 3)).
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import sys
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from .._typing import ArrayLike, FloatArray
from ..config import ConicConfig
from ..hld.problem import InnerProblem
from ..hld.solver import SolveResult
from .formulation import build_conic_problem
from .scaling import moment_column_scaling, rescale_moment_columns

if TYPE_CHECKING:
    from ..runlog import RunRecorder

logger = logging.getLogger("hldcal")


def _child(solver: ConicSolver, s: FloatArray, threads: int, tx: Any) -> None:
    try:
        tx.send(solver.cold_solve(s, threads))
    except BaseException as error:  # noqa: BLE001 - reported to the parent
        tx.send(dict(failed=repr(error)))
    finally:
        tx.close()


class ConicSolver:
    """The conic baseline with the HLDSolver interface: solve(s) and sensitivity(z, s)."""

    def __init__(self, problem: InnerProblem, cfg: ConicConfig | None = None,
                 recorder: RunRecorder | None = None) -> None:
        self.problem = problem
        self.cfg = cfg or ConicConfig()
        self.recorder = recorder
        self.mscale = moment_column_scaling(problem.data)
        self.conic_log: list[dict] = []
        iso = self.cfg.isolation
        if iso == "auto":
            iso = "fork" if sys.platform.startswith("linux") else "none"
        if iso not in ("fork", "none"):
            raise ValueError(f"isolation must be 'auto', 'fork' or 'none', not {self.cfg.isolation!r}")
        self.isolation = iso

    def cold_solve(self, s: ArrayLike, threads: int | None = None) -> dict[str, Any]:
        """One cold MOSEK solve at s: status, unscaled betas, link flow shares and seconds (plain arrays only, since
        it may run in a child process). threads=None uses the configured thread count."""
        threads = self.cfg.threads if threads is None else threads
        t = time.time()
        aD, aM = self.problem.alphas(s)
        data = rescale_moment_columns(self.problem.data_at(s), self.mscale)
        prob, refs = build_conic_problem(data, entropy_weights=(1.0 + aD, 1.0 + aM))
        prob.solve(solver="MOSEK", verbose=self.cfg.verbose, accept_unknown=True,
                   mosek_params=self.cfg.mosek_params(threads))
        beta_d = np.asarray(refs["moment"]["destination"].dual_value, float).ravel() / self.mscale.destination
        beta_m = np.asarray(refs["moment"]["mode"].dual_value, float).ravel() / self.mscale.mode
        flow_share = np.asarray(refs["flow_share"].value, float).ravel()
        return dict(status=str(prob.status), beta_d=beta_d, beta_m=beta_m, flow_share=flow_share,
                    seconds=time.time() - t)

    def _solve_batch(self, jobs: list[tuple[FloatArray, int]], label: str = "") -> list[dict[str, Any]]:
        """Each (s, threads) solved once, retried once on failure; forked jobs run at once."""
        outs: list[dict | None] = [None] * len(jobs)
        todo = list(range(len(jobs)))
        for attempt in range(2):
            if self.isolation == "fork":
                ctx = mp.get_context("fork")
                procs = []
                for i in todo:
                    rx, tx = ctx.Pipe(duplex=False)
                    proc = ctx.Process(target=_child, args=(self, jobs[i][0], jobs[i][1], tx), daemon=False)
                    proc.start()
                    tx.close()
                    procs.append((i, proc, rx))
                results = []
                for i, proc, rx in procs:
                    try:
                        out = rx.recv()
                    except EOFError:
                        out = None
                    proc.join()
                    results.append((i, out, f"process exit {proc.exitcode}"))
            else:
                results = []
                for i in todo:
                    try:
                        results.append((i, self.cold_solve(jobs[i][0], jobs[i][1]), ""))
                    except Exception as error:  # noqa: BLE001 - one retry
                        results.append((i, dict(failed=repr(error)), ""))
            for i, out, exit_info in results:
                if out is None or "failed" in out:
                    why = exit_info if out is None else out["failed"]
                    s = jobs[i][0]
                    logger.info(f"  conic{label}: solve {i} at theta=({np.exp(s[0]):.4g},{np.exp(s[1]):.4g}) "
                                f"lam={np.exp(s[2]):.4g} FAILED ({why}), attempt {attempt + 1}")
                    self.conic_log.append(dict(label=label, theta=np.exp(s).tolist(), status=f"failed: {why}"))
                    out = None
                outs[i] = out
            todo = [i for i in todo if outs[i] is None]
            if not todo:
                return outs  # type: ignore[return-value]
        raise RuntimeError(f"conic{label}: {len(todo)} solve(s) failed twice")

    def _finish(self, s: FloatArray, core: dict[str, Any], label: str = "") -> SolveResult:
        P = self.problem
        xi = float(np.exp(s[2])) * P.bpr_excess(core["flow_share"])
        beta_d, beta_m, status, secs = core["beta_d"], core["beta_m"], core["status"], core["seconds"]
        z = np.concatenate([beta_d, beta_m, xi])
        R, loading = P.residual(z, s)
        split = P.split
        out = SolveResult(z=z, beta_d=beta_d, beta_m=beta_m, xi=xi, loading=loading, calls=0, seconds=secs,
                          iterations=None, residual=float(np.abs(R).max()),
                          residual_moment=float(np.abs(R[:split]).max()), residual_flow=float(np.abs(R[split:]).max()),
                          residual_flow_q=0.0, converged=(status == "optimal"), how=f"MOSEK {status}",
                          s=np.asarray(s, float), xi_positive=int((xi > 1e-12).sum()))
        self.conic_log.append(dict(label=label, theta=np.exp(s).tolist(), status=status, seconds=secs))
        if self.recorder is not None:
            self.recorder.update(conic_solves=self.conic_log)
        logger.info(f"  conic{label}: theta=({np.exp(s[0]):.4g},{np.exp(s[1]):.4g}) lam={np.exp(s[2]):.4g} "
                    f"MOSEK {status} {secs:.0f}s | HLD residual at the conic point {out.residual:.2e} "
                    f"(mom {out.residual_moment:.1e} flow {out.residual_flow:.1e}) beta_d={np.round(beta_d, 4)} "
                    f"b_time={beta_m[-1]:.4f}")
        return out

    def solve(self, s: ArrayLike, start: Any = None, label: str = "", **_: Any) -> SolveResult:
        """Cold solve at s (a start point is ignored: the interior-point method cannot use one)."""
        s = np.asarray(s, float)
        return self._finish(s, self._solve_batch([(s, self.cfg.threads)], label)[0], label)

    def sensitivity(self, z: FloatArray, s: ArrayLike, **_: Any) -> tuple[FloatArray, list[dict[str, Any]]]:
        """Forward differences with step fd_step in log s: three extra cold solves."""
        h = self.cfg.fd_step
        U = np.zeros((z.size, 3))
        pts = [np.asarray(s, float) + h * np.eye(3)[k] for k in range(3)]
        if self.cfg.fd_parallel:
            threads = self.cfg.parallel_fd_threads()
            t = time.time()
            cores = self._solve_batch([(p, threads) for p in pts], " fd")
            logger.info(f"  conic fd: 3 solves at once ({threads} threads each), {time.time() - t:.0f}s wall")
        else:
            cores = [self._solve_batch([(p, self.cfg.threads)], f" fd{k}")[0] for k, p in enumerate(pts)]
        info = []
        for k in range(3):
            U[:, k] = (self._finish(pts[k], cores[k], f" fd{k}").z - z) / h
            info.append(dict(direction=k, step=h))
        return U, info
