"""Implicit-differentiation sensitivities of the inner solution: R_z U = -R_s on the active set.

Unknowns are the taste block and the excess prices of links with xi > 0; links at the price bound stay fixed.
The system is solved matrix-free by GMRES on the diagonally scaled residual, with Jacobian-vector products and
R_s from central differences.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .._typing import ArrayLike, FloatArray
from .problem import InnerProblem

logger = logging.getLogger("hldcal")


def taste_curvature_scaling(gradient: Callable[[FloatArray], FloatArray], x: FloatArray, split: int) -> FloatArray:
    """sqrt(typ / clip(diag)) on the taste block x[:split].

    diag holds central differences of gradient(x)[j] in x[j] (h = 1e-3 max(1, |x_j|)); typ is the median positive
    entry and diag is clipped to [1e-4, 1e4] typ. Both the corrector's seed and the GMRES scaling use it.
    """
    diag = np.empty(split)
    for j in range(split):
        h = 1e-3 * max(1.0, abs(float(x[j])))
        up = x.copy()
        dn = x.copy()
        up[j] += h
        dn[j] -= h
        diag[j] = (gradient(up)[j] - gradient(dn)[j]) / (2 * h)
    posd = diag[diag > 0]
    typ = float(np.median(posd)) if posd.size else 1.0
    return np.sqrt(typ / np.clip(diag, 1e-4 * typ, 1e4 * typ))


def diagonal_scaling(problem: InnerProblem, z: FloatArray, s: ArrayLike) -> FloatArray:
    """D: the taste-block curvature scaling of R_z, then price_scale on every xi."""
    D = np.ones(z.size)
    D[:problem.split] = taste_curvature_scaling(lambda v: problem.residual(v, s)[0], z, problem.split)
    D[problem.split:] = problem.price_scale
    return D


def implicit_sensitivity(problem: InnerProblem, z: FloatArray, s: ArrayLike, D: FloatArray, rtol: float = 1e-6,
                         restart: int = 40, maxiter: int = 20) -> tuple[FloatArray, list[dict[str, Any]]]:
    """U = dz/ds (columns theta_D, theta_M, lambda in log scale) and per-column GMRES diagnostics."""
    split = problem.split
    xi = z[split:]
    free_xi = xi > 1e-12
    idx = np.concatenate([np.arange(split), split + np.flatnonzero(free_xi)])
    n_red = idx.size
    zs = z / D

    def jvp(v: FloatArray) -> FloatArray:
        v = np.asarray(v, float)
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        vf = np.zeros(z.size)
        vf[idx] = v
        h = 1e-5 * (1.0 + np.linalg.norm(zs[idx])) / nv
        rp = problem.residual((zs + h * vf) * D, s)[0] * D
        rm = problem.residual((zs - h * vf) * D, s)[0] * D
        return ((rp - rm) / (2 * h))[idx]

    A = LinearOperator((n_red, n_red), matvec=jvp, dtype=float)
    U = np.zeros((z.size, 3))
    info = []
    for k in range(3):
        t = time.time()
        hs = 1e-4
        e = np.zeros(3)
        e[k] = hs
        rs = ((problem.residual(z, s + e)[0] - problem.residual(z, s - e)[0]) / (2 * hs) * D)[idx]
        iters: list[float] = []
        u, flag = gmres(A, -rs, rtol=rtol, restart=restart, maxiter=maxiter,
                        callback=lambda r: iters.append(float(r)), callback_type="pr_norm")
        rel = float(np.linalg.norm(jvp(u) + rs) / max(np.linalg.norm(rs), 1e-300))
        uf = np.zeros(z.size)
        uf[idx] = u
        U[:, k] = uf * D
        info.append(dict(gmres_flag=int(flag), gmres_iters=len(iters), rel_residual=rel, seconds=time.time() - t,
                         free=int(n_red - split), fixed=int(xi.size - free_xi.sum())))
        logger.info(f"  sens col {k}: flag={flag} outer_it={len(iters)} rel_res={rel:.1e} {time.time() - t:.0f}s "
                    f"free xi {int(free_xi.sum())}/{xi.size} dbeta/ds={np.round(U[:split, k], 4)}")
    return U, info
