"""The loss mesh (hldcal mesh) as functions on the scale box.

The mesh holds (theta_D, theta_M) pairs solved at a few lambda levels. Losses are interpolated in two stages, in
log coordinates: within a level by linear interpolation on a Delaunay triangulation of (log theta_D, log theta_M)
masked to theta_D <= theta_M (nearest mesh point outside the hull), and across levels by PCHIP in log lambda,
held constant beyond the solved levels. The vertical coordinate is lambda' = 1 / lambda throughout.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.tri as mtri
import numpy as np
from scipy.interpolate import PchipInterpolator

LOSSES = ("L_D", "L_M", "L_f")


def load(files, min_per_level: int = 6):
    """All mesh rows (files in name order) and the rows grouped by lambda' level; sparse levels are dropped."""
    rows = []
    for f in sorted(Path(p) for p in files):
        for r in json.loads(f.read_text()).get("rows", []):
            if all(k in r for k in LOSSES):
                rows.append({**r, "src": f.name})
    by: dict[float, list] = {}
    for r in rows:
        r = dict(r)
        r["lam"] = 1.0 / float(r["lam"])
        by.setdefault(round(float(r["lam"]), 9), []).append(r)
    levels = {lam: rs for lam, rs in sorted(by.items()) if len(rs) >= min_per_level}
    dropped = {lam: len(rs) for lam, rs in sorted(by.items()) if len(rs) < min_per_level}
    return rows, levels, dropped


def _pchip_columns(xk: np.ndarray, cols: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Column i of cols interpolated by PCHIP at z[i] (z inside [xk[0], xk[-1]]); same arithmetic as scipy's PPoly."""
    c = PchipInterpolator(xk, cols, axis=0).c
    i = np.clip(np.searchsorted(xk, z, side="right") - 1, 0, xk.size - 2)
    s = z - xk[i]
    j = np.arange(z.size)
    res, power = np.zeros(z.size), np.ones(z.size)
    for k in range(c.shape[0]):
        res = res + c[c.shape[0] - k - 1, i, j] * power
        power = power * s
    return res


class Mesh:
    def __init__(self, levels: dict):
        self.tri, self.val, self.degenerate = {}, {}, {}
        self._interp: dict = {}
        for lam in sorted(levels):
            rs = levels[round(float(lam), 9)]
            x = np.log([r["theta_D"] for r in rs])
            y = np.log([r["theta_M"] for r in rs])
            try:
                t = mtri.Triangulation(x, y)
            except (RuntimeError, ValueError) as e:
                self.degenerate[lam] = f"{len(rs)} points, {type(e).__name__}"
                continue
            t.set_mask(x[t.triangles].mean(1) > y[t.triangles].mean(1) + 1e-9)
            if t.get_masked_triangles().size == 0:
                self.degenerate[lam] = f"{len(rs)} points, no triangle inside theta_D <= theta_M"
                continue
            self.tri[lam] = t
            self.val[lam] = {k: np.array([r[k] for r in rs], float) for k in LOSSES}
        self.lams = np.array(sorted(self.tri))
        if self.lams.size == 0:
            raise SystemExit(f"no mesh level carries a triangulation: {self.degenerate}")
        self.loglam = np.log(self.lams)

    def _at_level(self, lam, key, x, y):
        t, v = self.tri[lam], self.val[lam][key]
        if (lam, key) not in self._interp:
            self._interp[(lam, key)] = mtri.LinearTriInterpolator(t, v)
        out = np.asarray(self._interp[(lam, key)](x, y), float)
        bad = ~np.isfinite(out)
        if bad.any():
            idx = np.argmin((t.x[None, :] - np.atleast_1d(x)[bad][:, None]) ** 2
                            + (t.y[None, :] - np.atleast_1d(y)[bad][:, None]) ** 2, axis=1)
            out[bad] = v[idx]
        return out

    def loss(self, key, thD, thM, lam):
        """One loss at scales (theta_D, theta_M, lambda'); scalars or arrays."""
        x = np.log(np.atleast_1d(np.asarray(thD, float)))
        y = np.log(np.atleast_1d(np.asarray(thM, float)))
        z = np.log(np.atleast_1d(np.asarray(lam, float)))
        # points exactly on the diagonal would fall in or out of a level's hull by rounding: move them inside
        on = x > y - 1e-7
        x, y = np.where(on, x - 1e-6, x), np.where(on, y + 1e-6, y)
        z = np.clip(z, self.loglam.min(), self.loglam.max())
        cols = np.stack([self._at_level(lv, key, x, y) for lv in self.lams])
        out = cols[0] if self.lams.size == 1 else _pchip_columns(self.loglam, cols, z)
        return float(out[0]) if np.ndim(thD) == 0 and np.ndim(lam) == 0 else out

    def ceiling(self, thD, thM, eps_f: float, n: int = 241):
        """lambda' at which L_f = eps_f (first crossing upward); the lowest level where the tolerance already holds
        there, nan where it holds nowhere in the solved range."""
        x = np.atleast_1d(np.asarray(thD, float))
        y = np.atleast_1d(np.asarray(thM, float))
        grid = np.exp(np.linspace(self.loglam.min(), self.loglam.max(), n))
        lf = np.stack([self.loss("L_f", x, y, np.full(x.size, g)) for g in grid])
        out = np.full(x.size, np.nan)
        for i in range(x.size):
            f = lf[:, i]
            if f[0] <= eps_f:
                out[i] = float(grid[0])
            elif f[-1] > eps_f:
                out[i] = np.nan
            else:
                k = int(np.argmax(f <= eps_f))
                f0, f1 = f[k - 1], f[k]
                w = (f0 - eps_f) / (f0 - f1) if f1 != f0 else 0.0
                out[i] = float(np.exp(np.log(grid[k - 1]) + w * (np.log(grid[k]) - np.log(grid[k - 1]))))
        return float(out[0]) if np.ndim(thD) == 0 else out


def box_samples(mesh: Mesh, lam_range, n_theta: int = 48, n_lam: int = 97, th_min: float = 0.02,
                th_max: float = 1.0) -> dict:
    """Every loss on a regular sample of the box (log-spaced), for the trade-off front."""
    g = np.exp(np.linspace(np.log(th_min), np.log(th_max), n_theta))
    lam = np.exp(np.linspace(np.log(max(mesh.lams.min(), lam_range[0])), np.log(min(mesh.lams.max(), lam_range[1])),
                             n_lam))
    TD, TM = np.meshgrid(g, g, indexing="ij")
    ok = TD <= TM + 1e-12
    td, tm = TD[ok], TM[ok]
    out = {k: np.stack([mesh.loss(k, td, tm, np.full(td.size, v)) for v in lam]) for k in LOSSES}
    out.update(theta_D=td, theta_M=tm, lam=lam)
    return out


def front(samples: dict, eps_f, eps_M):
    """V(eps_f, eps_M) = min L_D over the samples meeting both tolerances; nan where none does."""
    ef = np.atleast_1d(np.asarray(eps_f, float)).ravel()
    em = np.atleast_1d(np.asarray(eps_M, float)).ravel()
    LD, LM, LF = samples["L_D"].ravel(), samples["L_M"].ravel(), samples["L_f"].ravel()
    out = np.empty(ef.size)
    for i in range(ef.size):
        m = (LF <= ef[i]) & (LM <= em[i])
        out[i] = LD[m].min() if m.any() else np.nan
    return float(out[0]) if np.ndim(eps_f) == 0 and np.ndim(eps_M) == 0 else out.reshape(np.shape(eps_f))
