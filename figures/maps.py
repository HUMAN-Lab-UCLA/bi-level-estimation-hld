"""Observed and modeled arrivals by workplace tract from the validation origins (one-column figure)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm


def _tracts(gpkg: Path):
    import geopandas as gpd

    tracts = gpd.read_file(gpkg).to_crs(26945)
    col = next(c for c in tracts.columns if c.upper().startswith("GEOID"))
    tracts["gid"] = tracts[col].astype(str).str.zfill(11)
    rp = tracts.geometry.representative_point()
    tracts["cx"], tracts["cy"] = rp.x.to_numpy(), rp.y.to_numpy()
    county = tracts[["geometry"]].dissolve().geometry.iloc[0]
    mainland = max(county.geoms, key=lambda g: g.area)
    return tracts, mainland


def fig_maps(pairs: pd.DataFrame, commuters: float, tracts_gpkg: Path, cfg: dict):
    """pairs: the pair-level dump at the calibrated scales; commuters: validation commuters it represents."""
    style.use(style.ONE_COLUMN)
    tracts, mainland = _tracts(tracts_gpkg)

    def by_tract(series):
        return pd.Series(series.to_numpy(), index=series.index.astype(str).str.zfill(11))

    tracts["A_obs"] = tracts["gid"].map(by_tract(pairs.groupby("w")["observed_prob"].sum() * commuters)).fillna(0.0)
    tracts["A_mod"] = tracts["gid"].map(by_tract(pairs.groupby("w")["modeled_prob"].sum() * commuters)).fillna(0.0)
    homes = tracts[tracts["gid"].isin(set(pairs["h"].astype(str).str.zfill(11)))]
    outlines = []
    for geom in tracts.geometry:
        if geom is not None:
            outlines += [np.asarray(p.exterior.coords) for p in getattr(geom, "geoms", [geom])]

    bx0, by0, bx1, by1 = mainland.bounds
    pad = 2500.0
    xlim, ylim = (bx0 - pad, bx1 + pad), (by0 - pad, by1 + pad)
    aspect = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    fig_w, gut = 3.45, 0.05
    map_w = (fig_w - gut) / 2.0
    map_h = map_w / aspect
    head, foot = 0.16, 0.34
    fig_h = map_h + head + foot
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax_a = fig.add_axes([0.0, foot / fig_h, map_w / fig_w, map_h / fig_h])
    ax_b = fig.add_axes([(map_w + gut) / fig_w, foot / fig_h, map_w / fig_w, map_h / fig_h])
    scale = (map_w / 3.19) ** 2
    area = 0.9 * scale
    norm = LogNorm(*cfg["count_range"], clip=True)
    legend_counts = tuple(cfg["legend_counts"])
    x, y = tracts["cx"].to_numpy(), tracts["cy"].to_numpy()
    for ax, tag, name, vals in ((ax_a, "a", "Observed arrivals", tracts["A_obs"].to_numpy()),
                                (ax_b, "b", "Modeled arrivals", tracts["A_mod"].to_numpy())):
        style.bare(ax)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.add_patch(style.polygon_patch(mainland, facecolor=style.LAND, edgecolor="none", zorder=0))
        ax.add_collection(LineCollection(outlines, colors="#9A9A9A", linewidths=0.12, alpha=0.9, zorder=1,
                                         rasterized=True))
        ax.add_collection(LineCollection(style.rings(mainland), colors=style.BOUNDARY, linewidths=0.5, zorder=2))
        c = np.asarray(vals, float)
        order = np.argsort(-c)
        keep = order[c[order] > 0]
        ax.scatter(x[keep], y[keep], s=area * np.sqrt(c[keep]), c=c[keep], cmap=style.COUNT_CMAP, norm=norm,
                   alpha=style.FACE_ALPHA, edgecolors=(1, 1, 1, 0.75), linewidths=0.08, zorder=4)
        ax.scatter(homes["cx"], homes["cy"], marker="^", s=9 * scale, facecolors="none", edgecolors="#111111",
                   linewidths=0.35, zorder=5)
        ax.set_title(f"({tag}) {name}", fontsize=7.5, color=style.MAP_INK, pad=3)
    km = float(cfg["scale_bar_km"])
    style.scale_bar(ax_a, xlim[0] + 4000, ylim[0] + 5000, km * 1000.0, 1800, f"{km:g} km", fontsize=6.0)

    lg = fig.add_axes([0.02, 0.03 / fig_h, 1.0 - 0.04, 0.30 / fig_h])
    style.bare(lg)
    lg.set_aspect("auto")
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)
    lg.scatter([0.02], [0.70], marker="^", s=9 * scale * 1.8, facecolors="none", edgecolors="#111111",
               linewidths=0.4, clip_on=False)
    lg.text(0.045, 0.70, "validation home tract", ha="left", va="center", fontsize=5.8, color=style.MAP_INK)
    lg.text(0.40, 0.70, "arrivals per tract", ha="left", va="center", fontsize=5.8, color=style.MAP_INK)
    xs = np.linspace(0.68, 0.96, len(legend_counts))
    lg.scatter(xs, np.full(len(legend_counts), 0.72), s=[area * np.sqrt(c) * 1.8 for c in legend_counts],
               c=list(legend_counts), cmap=style.COUNT_CMAP, norm=norm, alpha=style.FACE_ALPHA,
               edgecolors=(1, 1, 1, 0.75), linewidths=0.1, clip_on=False)
    for xx, c in zip(xs, legend_counts):
        lg.text(xx, 0.18, f"{c:,}", ha="center", va="center", fontsize=5.4, color=style.MAP_INK)

    notes = {}
    for key, col in (("observed", "A_obs"), ("modeled", "A_mod")):
        v = np.sort(tracts[col].to_numpy())[::-1]
        notes[key] = dict(top10_share=float(v[:10].sum() / v.sum()), tracts_with_arrivals=int((v > 0).sum()))
    return fig, notes
