"""Shared figure style: fonts, colors and small drawing helpers."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

SANS = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
INK, INK2 = "#1A242C", "#5A6B76"
MAP_INK, LAND, BOUNDARY = "#1A1A1A", "#FAFAF8", "#4D4D4D"
OK_BLUE, OK_ORANGE = "#0072B2", "#E69F00"           # Okabe-Ito
OBSERVED = "#D5DDE2"
GRID = "#DDDDDD"
COUNT_CMAP = LinearSegmentedColormap.from_list("arrivals", ["#DCE9F2", "#8CBEDC", "#3D8DC0", "#0072B2", "#003F63"])
FACE_ALPHA = 0.55
DECILES = list(range(10, 110, 10))

# TrueType everywhere (pdf.fonttype 42): some PDF checkers reject Type 3 fonts.
TRUETYPE = {"pdf.fonttype": 42, "ps.fonttype": 42}

ONE_COLUMN = {
    "font.family": "sans-serif", "font.sans-serif": SANS,
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 300,
    "savefig.facecolor": "white", "figure.facecolor": "white", **TRUETYPE,
}


def use(rc: dict, reset: bool = True) -> None:
    """Start a figure from matplotlib's defaults plus rc (reset=False layers rc on the current settings)."""
    if reset:
        plt.rcdefaults()
    plt.rcParams.update(rc)


def save(fig, out_dir: Path, name: str, dpi: int = 300, pad: float = 0.01) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    fig.savefig(paths[0], bbox_inches="tight", pad_inches=pad)
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=pad, dpi=dpi)
    plt.close(fig)
    return paths


def dress(ax) -> None:
    ax.grid(True, axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def decile_shares(sorted_shares: np.ndarray) -> np.ndarray:
    """Percent of a tract's commuters on each decile of its workplaces, ranked by share."""
    n, out, prev = sorted_shares.size, [], 0
    for edge in DECILES:
        cut = int(round(n * edge / 100.0))
        out.append(sorted_shares[prev:cut].sum())
        prev = cut
    return np.asarray(out) * 100.0


# ---- maps -----------------------------------------------------------------------------------------------
def bare(ax) -> None:
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def rings(geom) -> list[np.ndarray]:
    out = []
    for part in getattr(geom, "geoms", [geom]):
        out.append(np.asarray(part.exterior.coords))
        out.extend(np.asarray(r.coords) for r in part.interiors)
    return out


def polygon_patch(geom, **kwargs) -> PathPatch:
    from shapely.geometry.polygon import orient

    verts, codes = [], []
    for part in getattr(geom, "geoms", [geom]):
        part = orient(part, sign=1.0)
        for ring in [part.exterior, *part.interiors]:
            coords = np.asarray(ring.coords)
            verts.append(coords)
            codes.append(np.r_[MplPath.MOVETO, np.full(len(coords) - 2, MplPath.LINETO), MplPath.CLOSEPOLY])
    return PathPatch(MplPath(np.vstack(verts), np.concatenate(codes)), **kwargs)


def scale_bar(ax, x0: float, y0: float, length_m: float, height: float, label: str, fontsize: float = 8.0) -> None:
    half = length_m / 2.0
    for i, color in enumerate((MAP_INK, "white")):
        ax.add_patch(Rectangle((x0 + i * half, y0), half, height, facecolor=color, edgecolor=MAP_INK,
                               linewidth=0.5, zorder=40, clip_on=False))
    ax.text(x0, y0 + height * 1.35, "0", ha="center", va="bottom", fontsize=fontsize, color=MAP_INK, zorder=40)
    ax.text(x0 + length_m, y0 + height * 1.35, label, ha="center", va="bottom", fontsize=fontsize, color=MAP_INK,
            zorder=40)


def type3_fonts(pdf: Path) -> bool:
    """True when the PDF embeds a Type 3 font (matplotlib writes font dictionaries uncompressed)."""
    return b"/Type3" in Path(pdf).read_bytes()
