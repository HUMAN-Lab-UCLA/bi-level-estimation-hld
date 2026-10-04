"""The destination-loss color scale shared by both outer-search panels, and small layout helpers.

The scale is banded and dense near the minimum, where the interesting structure is: band edges and contour levels
sit at fixed fractions of the loss span, and the colors come from YlGnBu_r (darker is better).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

_BAND_FRAC = np.array([0.0, 0.0135, 0.027, 0.054, 0.135, 0.405, 1.0])
_BAND_T = np.array([0.0, 0.13, 0.26, 0.42, 0.60, 0.80, 1.0])
_LEVEL_FRAC = np.array([0.0108, 0.0189, 0.0270, 0.0351, 0.0432, 0.0541, 0.0703,
                        0.0946, 0.1351, 0.2027, 0.2973, 0.4324, 0.6216, 0.8378])
_TICK_FRAC = (0.0, 0.027, 0.054, 0.135, 0.297, 0.622, 1.0)


def scale(v_min: float, v_max: float) -> dict:
    """Band map T (loss -> [0, 1]), contour levels, band edges and colors for a loss span [v_min, v_max]."""
    rng = float(v_max) - float(v_min)
    V = float(v_min) + _BAND_FRAC * rng

    def T(v):
        return np.interp(v, V, _BAND_T)

    base = plt.get_cmap("YlGnBu_r")
    cmap = LinearSegmentedColormap.from_list("better_dark", [base(v) for v in np.linspace(0.02, 0.90, 64)])
    levels = [round(float(v_min) + f * rng, 6) for f in _LEVEL_FRAC]
    edges = np.array([float(v_min)] + levels + [float(v_max)])
    band_rgb = [np.array(cmap(T(0.5 * (a + b)))[:3]) for a, b in zip(edges[:-1], edges[1:])]

    def band(v):
        return band_rgb[int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(band_rgb) - 1))]

    lo, hi, step = (float(v_min) + f * rng for f in (0.00541, 0.13514, 0.0027027))
    step -= float(v_min)
    minor = [v for v in np.arange(lo, hi, step) if min(abs(v - lv) for lv in levels) > 0.4 * step]
    ticks = [float(v_min) + f * rng for f in _TICK_FRAC]
    return dict(T=T, LEVELS=levels, EDGES=edges, BAND_RGB=band_rgb, band=band, MINOR=minor, TICKS=ticks)


def tick_labels(ticks, fmt: str = "{:.3f}") -> list[str]:
    """Labels for the loss ticks. A tick whose label repeats its left neighbor's gets an empty label: the lowest two
    ticks of a narrow span can sit less than 0.001 apart."""
    out, prev = [], None
    for t in ticks:
        lab = fmt.format(t)
        out.append("" if lab == prev else lab)
        prev = lab
    return out


def span(mesh_rows, path_ld) -> tuple[float, float]:
    """From the mesh minimum to the search's start loss plus a tenth of its total decrease."""
    v = np.array([r["L_D"] for r in mesh_rows], float)
    v = v[np.isfinite(v)]
    return float(v.min()), float(path_ld[0] + 0.1 * (path_ld[0] - path_ld[-1]))


def window_from(path_lf, path_lm, eps, pad: float = 0.18):
    """An (L_f, L_M) window around the search path and both tolerances, when none is configured."""
    def rng(v, e):
        lo, hi = float(min(min(v), e)), float(max(max(v), e))
        d = (hi - lo) or abs(hi) * 1e-3 or 1e-3
        return lo - pad * d, hi + pad * d
    return rng(path_lf, eps[0]), rng(path_lm, eps[1])


def scales_label(s) -> str:
    return f"({s[0]:.2g}, {s[1]:.2g}, {s[2]:.2g})"


def zlabel_on_top(ax, text: str, xy, fontsize: float, color: str = "#111111") -> None:
    """Axis title above the top of a 3-D z axis, at a fixed position in axes fractions."""
    ax.text2D(xy[0], xy[1], text, transform=ax.transAxes, fontsize=fontsize, color=color, ha="center", va="bottom")
