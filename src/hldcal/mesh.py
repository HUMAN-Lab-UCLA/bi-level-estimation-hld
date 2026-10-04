"""Loss mesh behind the outer-search figure: (theta_D <= theta_M) grid pairs at fixed lambda levels.

Each lambda level is swept by neighbor continuation: a column theta_M = grid[k] is entered at
theta_D = grid[min(k, i0)] (i0 the grid point nearest 0.22) and walked out in theta_D, every point warm-started
from a solved neighbor one grid step away. A level's first point starts from the seed iterate with xi scaled by
lam / lam_seed. The flow stop is loosened with lambda: stop_flow x clip(lam / 0.05, 1, 20).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from .config import scales
from .runlog import write_json

if TYPE_CHECKING:
    from .hld import HLDSolver
    from .losses import LossEvaluator

logger = logging.getLogger("hldcal")


def sweep_order(grid: np.ndarray, pivot: float = 0.22) -> list[tuple[tuple[int, int], tuple[int, int] | None]]:
    """(pair, predecessor) in solve order; every predecessor is one grid step of one theta away and solved first."""
    i0 = int(np.argmin(np.abs(np.log(grid / pivot))))
    order: list[tuple[tuple[int, int], tuple[int, int] | None]] = []
    for k in range(i0, grid.size):
        order.append(((i0, k), (i0, k - 1) if k > i0 else None))
        order += [((j, k), (j + 1, k)) for j in range(i0 - 1, -1, -1)]
        order += [((j, k), (j - 1, k)) for j in range(i0 + 1, k + 1)]
    for k in range(i0 - 1, -1, -1):
        order.append(((k, k), (k, k + 1)))
        order += [((j, k), (j + 1, k)) for j in range(k - 1, -1, -1)]
    return order


def _key(thD: float, thM: float, lam: float) -> tuple[float, ...]:
    return tuple(round(float(v), 9) for v in (thD, thM, lam))


def run_lane(solver: HLDSolver, evaluator: LossEvaluator, lam_levels: Sequence[float], theta_grid: Sequence[float],
             seed_npz: str | Path, out_path: str | Path, resume: bool = False, start_iter: int = 6000,
             step_iter: int = 1500, stop_flow: float = 4e-3, lane: str = "") -> list[dict[str, Any]]:
    """Solve and score every grid pair at each lambda level; rows are appended to out_path as they finish."""
    problem = solver.problem
    out_path = Path(out_path)
    grid = np.array(sorted(float(v) for v in theta_grid))
    order = sweep_order(grid)
    seed = np.load(seed_npz)
    z_seed, s_seed = np.asarray(seed["z"], float), np.asarray(seed["s"], float)
    if z_seed.size != problem.size:
        raise ValueError(f"{Path(seed_npz).name} holds {z_seed.size} unknowns, this instance has {problem.size}")
    lam_seed = float(np.exp(s_seed[2]))
    rows: list[dict[str, Any]] = []
    done: set = set()
    if resume and out_path.exists():
        rows = json.loads(out_path.read_text())["rows"]
        done = {_key(r["theta_D"], r["theta_M"], r["lam"]) for r in rows}
        logger.info(f"resume: {len(done)} points already in {out_path.name}")
    meta = dict(lane=lane, theta_grid=grid.tolist(), lam_levels=[float(v) for v in lam_levels], start_iter=start_iter,
                step_iter=step_iter, stop_flow=stop_flow, seed=dict(theta=np.exp(s_seed).tolist()))
    t0 = time.time()
    for lam in (float(v) for v in lam_levels):
        t_lam, calls0, n0 = time.time(), problem.calls, len(rows)
        sr = stop_flow * float(np.clip(lam / 0.05, 1.0, 20.0))
        zs: dict[tuple[int, int], np.ndarray | None] = {}
        last = None
        for (j, k), pred in order:
            thD, thM = float(grid[j]), float(grid[k])
            s = scales(thD, thM, lam)
            if _key(thD, thM, lam) in done:
                zs[(j, k)] = None
                continue
            zp = zs.get(pred) if pred is not None else None
            if zp is not None:
                sol = solver.solve(s, start=problem.parts(zp), max_iter=step_iter, stop_flow=sr, label=" box")
                src = f"({float(grid[pred[0]]):.4g},{float(grid[pred[1]]):.4g})"
            elif last is not None:
                sol = solver.solve(s, start=problem.parts(last), max_iter=start_iter, stop_flow=sr, label=" box-far")
                src = "level's last solve"
            else:
                bd, bm, xi = problem.parts(z_seed)
                sol = solver.solve(s, start=(bd, bm, xi * (lam / lam_seed)), max_iter=start_iter, stop_flow=sr,
                                   label=" box-start")
                src = f"seed xi x {lam / lam_seed:.3g}"
            zs[(j, k)] = last = sol.z
            L = evaluator.losses(sol.z, s)
            rows.append(dict(theta_D=thD, theta_M=thM, lam=lam, **L, calls=sol.calls, residual=sol.residual,
                             residual_moment=sol.residual_moment, residual_flow_q=sol.residual_flow_q, how=sol.how,
                             seconds=sol.seconds, start_from=src))
            write_json(out_path, dict(meta=meta, rows=rows))
        logger.info(f"MESH lambda={lam:.4g} done: {len(rows) - n0} points, {problem.calls - calls0} calls, "
                    f"{time.time() - t_lam:.0f}s (total {len(rows)} points, {time.time() - t0:.0f}s)")
    write_json(out_path, dict(meta=meta, rows=rows))
    return rows
