"""Single timed inner solves for the cost table (hldcal solve)."""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ._typing import ArrayLike
from .config import RunConfig
from .hld import HLDSolver, InnerProblem
from .runlog import peak_rss_gib

if TYPE_CHECKING:
    from .instance import InstancePair

logger = logging.getLogger("hldcal")


def single_solve(pair: InstancePair, method: str, s: ArrayLike, cfg: RunConfig, threads: int | None = None
                 ) -> dict[str, Any]:
    """One cold inner solve at s, timed (CVXPY canonicalization included for the conic solve).

    peak_rss_gib (the Table I memory) is the peak RSS in GiB of the whole process, instance build included;
    peak_rss_gib_before_solve is the same peak just before the solve starts.
    """
    s = np.asarray(s, float)
    problem = InnerProblem(pair.train, lambda0=cfg.instance.lambda0)
    rss_before = peak_rss_gib()
    t = time.time()
    if method == "hld":
        sol = HLDSolver(problem, cfg.solver).solve(s, label=" single")
        status = sol.how
        beta = np.concatenate([sol.beta_d, sol.beta_m])
        extra = dict(calls=sol.calls, residual_moment=sol.residual_moment, residual_flow_q=sol.residual_flow_q)
    elif method == "conic":
        from .conic import ConicSolver, require_mosek

        require_mosek()
        solver = ConicSolver(problem, cfg.conic)
        core = solver.cold_solve(s, threads)
        status = core["status"]
        beta = np.concatenate([core["beta_d"], core["beta_m"]])
        extra = {}
    else:
        raise ValueError(f"method must be 'hld' or 'conic', not {method!r}")
    seconds = time.time() - t
    audit = pair.train.audit
    record = dict(method=method, theta=np.exp(s).tolist(), status=status, solve_seconds=seconds,
                  peak_rss_gib=peak_rss_gib(), peak_rss_gib_before_solve=rss_before, beta=beta.tolist(),
                  threads=threads, destination_states=int(audit["destination_states"]),
                  route_states=int(audit["route_states"]), link_states=int(audit["link_states"]),
                  congestible=int(problem.n_cong), origins=int(pair.summary["origins"]), **extra)
    logger.info(f"single {method} solve: {status} in {seconds:.0f}s, process peak RSS "
                f"{record['peak_rss_gib']:.2f} GiB ({rss_before:.2f} GiB before the solve)")
    return record
