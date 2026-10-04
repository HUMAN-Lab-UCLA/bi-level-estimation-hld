"""Destination concentration and commute-distance distribution of the validation commuters (one-column figure).

(a) Cumulative share of a tract's commuters on its workplaces ranked by use: the observed mean with its
    interquartile band over tracts, against the model at s* and at s_ref. A model profile is the mean over
    multinomial draws of the tract's commuters, so it carries the same sampling noise as the observed one.
(b) Share of commuters by home-to-work distance in 2-km bands.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from matplotlib.legend_handler import HandlerTuple


def _profiles(pairs: pd.DataFrame, column: str, commuters: float, rng, draws: int) -> np.ndarray:
    out = []
    for _, r in pairs.groupby("origin_index"):
        shares = (r[column] / r[column].sum()).to_numpy()
        if draws == 0:
            out.append(style.decile_shares(np.sort(shares)[::-1]))
            continue
        w = int(round(r["observed_prob"].sum() * commuters))
        sample = rng.multinomial(w, shares, size=draws) / w
        out.append(np.mean([style.decile_shares(v) for v in np.sort(sample, axis=1)[:, ::-1]], axis=0))
    return np.vstack(out)


def _distance_shares(pairs: pd.DataFrame, column: str, edges: np.ndarray) -> np.ndarray:
    w = pairs[column].to_numpy()
    h, _ = np.histogram(pairs["distance_km"].to_numpy(), bins=edges, weights=w)
    return h / w.sum()                 # shares of all commuters; the tail beyond the last band is not drawn


def fig_profile_distance(sol: pd.DataFrame, ref: pd.DataFrame, commuters: float, sol_label: str, ref_label: str,
                         cfg: dict):
    style.use(style.ONE_COLUMN)
    rng = np.random.default_rng(int(cfg["seed"]))
    draws = int(cfg["draws"])
    O = _profiles(sol, "observed_prob", commuters, rng, 0)
    M = _profiles(sol, "modeled_prob", commuters, rng, draws)
    R = _profiles(ref, "modeled_prob", commuters, rng, draws)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.45, 2.15), gridspec_kw={"width_ratios": [1.0, 1.15]})
    style.dress(ax)
    xc = np.array([0] + style.DECILES)
    CO, CM = np.cumsum(O, axis=1), np.cumsum(M, axis=1)
    with_zero = lambda v: np.concatenate([[0], v])
    lo, hi = with_zero(np.percentile(CO, 25, axis=0)), with_zero(np.percentile(CO, 75, axis=0))
    band = ax.fill_between(xc, lo, hi, color=style.OBSERVED, alpha=0.9, linewidth=0, zorder=1)
    line = ax.plot(xc, with_zero(CO.mean(0)), color="#555555", lw=1.0, marker="o", ms=1.4, zorder=2)[0]
    ax.plot(xc, with_zero(np.cumsum(R, axis=1).mean(0)), color=style.OK_ORANGE, lw=0.9, ls="--", marker="o",
            ms=1.2, zorder=2)
    ax.plot(xc, with_zero(CM.mean(0)), color=style.OK_BLUE, lw=1.2, marker="o", ms=1.5, zorder=3,
            label=f"Calibrated {sol_label}")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Workplaces ranked (top %)")
    ax.set_ylabel("Cumulative share of commuters (%)")
    ax.set_title("(a) Destination concentration", loc="left", fontsize=7, pad=3)

    band_km, max_km = float(cfg["band_km"]), float(cfg["max_km"])
    edges = np.arange(0, max_km + 0.5 * band_km, band_km)
    centers = 0.5 * (edges[1:] + edges[:-1])
    ob = _distance_shares(sol, "observed_prob", edges)
    mc = _distance_shares(sol, "modeled_prob", edges)
    mr = _distance_shares(ref, "modeled_prob", edges)
    style.dress(bx)
    bx.bar(centers, 100 * ob, width=0.95 * band_km, color=style.OBSERVED, edgecolor="none", zorder=1)
    bx.plot(centers, 100 * mr, color=style.OK_ORANGE, lw=0.9, ls="--", marker="o", ms=1.0,
            label=f"Reference {ref_label}", zorder=2)
    bx.plot(centers, 100 * mc, color=style.OK_BLUE, lw=1.2, marker="o", ms=1.2, zorder=3)
    bx.set_xlim(0, max_km)
    bx.set_xticks(np.arange(0, max_km + 1, 10))
    bx.set_xlabel("Home-to-work distance (km)")
    bx.set_ylabel("Share of commuters (%)")
    bx.set_yticks(np.arange(0, 13, 4))
    bx.set_title("(b) Commute distance", loc="left", fontsize=7, pad=3)

    h, lab = ax.get_legend_handles_labels()
    h2, lab2 = bx.get_legend_handles_labels()
    fig.legend([(band, line)] + h + h2, ["Observed (LODES)"] + lab + lab2, frameon=False, fontsize=6.2, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.015), columnspacing=1.3, handlelength=1.6,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
    fig.tight_layout(w_pad=1.1, rect=(0, 0.065, 1, 1))
    notes = dict(top_decile_observed=float(O.mean(0)[0]), top_decile_model=float(M.mean(0)[0]),
                 max_gap_pp_calibrated=float(np.abs(CM.mean(0) - CO.mean(0)).max()),
                 tv_distance_calibrated=float(0.5 * np.abs(ob - mc).sum()),
                 tv_distance_reference=float(0.5 * np.abs(ob - mr).sum()))
    return fig, notes
