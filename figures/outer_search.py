"""The outer-search figure: two 3-D panels with one shared color bar of the destination loss L_D.

(a) The feasible set in (theta_D, theta_M, lambda'), lambda' = 1 / lambda. Its lower boundary is the flow-loss
    ceiling L_f = eps_f, colored by L_D and grayed where the mode tolerance L_M <= eps_M fails; the back wall and
    the cut faces show L_D inside the set; the search path runs from s_ref to s*.
(b) The trade-off front V(eps_f, eps_M) = min {L_D : L_f <= eps_f, L_M <= eps_M} over the box, with the paper's
    tolerances as edges and the search path in loss space.

Every surface value is interpolated from the loss mesh (real inner solves); nothing is fitted.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import mesh_interp
import numpy as np
import panel_scale
import style
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.ndimage import gaussian_filter

INK, EDGE = "#1d1d1d", "#6f7980"
STAR = "#C7A4EC"
TOLERANCE = "#b45309"
LIGHT = np.array([-0.35, -0.45, 0.82]) / np.linalg.norm([-0.35, -0.45, 0.82])
PANEL_RC = {"font.family": "sans-serif", "font.sans-serif": style.SANS, "font.size": 6.5, "xtick.labelsize": 6,
            "ytick.labelsize": 6, **style.TRUETYPE}


def _style_3d(ax, elev, azim, aspect):
    ax.view_init(elev=elev, azim=azim)
    ax.computed_zorder = False
    ax.set_box_aspect(aspect)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((1, 1, 1, 1.0))
        pane._axinfo["grid"]["linewidth"] = 0.25
        pane._axinfo["grid"]["color"] = (0.92, 0.92, 0.92, 1.0)
    ax.tick_params(axis="both", pad=-2, length=2)
    ax.tick_params(axis="z", pad=0)


def _star_handle(label):
    return Line2D([], [], color="none", marker="*", ms=6.5, mfc=STAR, mec="none", mew=0, label=f"solution {label}")


def _gray(rgb, keep):
    """The same band, drained of color: where the mode tolerance fails."""
    lum = float(np.asarray(rgb[:3]) @ np.array([0.299, 0.587, 0.114]))
    g = 0.50 + 0.45 * lum
    return keep * np.asarray(rgb[:3]) + (1 - keep) * np.array([g, g, g * 1.01])


def panel_feasible_set(fig, ax, mesh, path, labels, eps, sc, cfg, fs, legend_anchor):
    """path rows: log theta_D, log theta_M, log lambda', L_D, L_M, L_f of the accepted iterates; labels: (start, s*)."""
    eps_f, eps_M = eps
    th_min = float(cfg["theta_min"])
    lam_lo, lam_hi = (float(v) for v in cfg["lamp_range"])
    lam_min, lam_max = float(mesh.lams.min()), float(mesh.lams.max())
    band, band_rgb = sc["band"], sc["BAND_RGB"]
    keep = float(cfg["gray_keep"])

    def loss(key, x, y, z):
        """A loss at log scales (arrays); one vectorized mesh lookup."""
        return mesh.loss(key, np.exp(np.asarray(x, float)), np.exp(np.asarray(y, float)), np.exp(np.asarray(z, float)))

    # lower boundary of the feasible set: the ceiling, softly floored at the bottom of the axis and smoothed;
    # a column where eps_f is unattainable is infeasible at every lambda', so its boundary is the top of the box
    n = 84
    g = np.linspace(np.log(th_min), 0.0, n)
    X, Y = np.meshgrid(g, g)
    m = X <= Y + 1e-12
    x, y = X[m], Y[m]
    ceiling = mesh.ceiling(np.exp(x), np.exp(y), eps_f=eps_f)
    floor = np.log(lam_lo)
    zs = np.where(np.isfinite(ceiling), np.log(np.where(np.isfinite(ceiling), ceiling, 1.0)), np.log(lam_hi) + 5.0)
    z = np.minimum(floor + np.log1p(np.exp(3.0 * (zs - floor))) / 3.0, np.log(lam_hi))
    Zg = np.full_like(X, floor)
    Zg[m] = z
    Wm = m.astype(float)
    z = (gaussian_filter(Zg * Wm, 1.3, mode="nearest") / np.maximum(gaussian_filter(Wm, 1.3, mode="nearest"), 1e-9))[m]
    ld_surface = loss("L_D", x, y, z)

    tri = mtri.Triangulation(x, y)
    tri.set_mask(x[tri.triangles].mean(1) > y[tri.triangles].mean(1) + 1e-9)
    z_at = mtri.LinearTriInterpolator(tri, z)
    L10 = lambda v: np.asarray(v) / np.log(10.0)
    _style_3d(ax, 27, 125, (1, 1, 0.95))
    t0, l0, l1 = np.log10(th_min), np.log10(lam_lo), np.log10(lam_hi)

    V = np.stack([L10(x), L10(y), L10(z)], axis=1)
    tris = tri.get_masked_triangles()
    lm_center = loss("L_M", x[tris].mean(1), y[tris].mean(1), z[tris].mean(1))
    polys, cols = [], []
    for t, lm_t in zip(tris, lm_center):
        a_, b_, c_ = V[t]
        nrm = np.cross(b_ - a_, c_ - a_)
        nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
        nrm = -nrm if nrm[2] < 0 else nrm
        shade = 0.80 + 0.20 * float(np.clip(nrm @ LIGHT, 0, 1)) / LIGHT[2]
        rgb = band(ld_surface[t].mean())
        if lm_t > eps_M or z[t].mean() >= np.log(lam_hi) - 0.05:
            rgb = _gray(rgb, keep)
        rgb = rgb * min(shade, 1.0)
        polys.append([tuple(a_), tuple(b_), tuple(c_)])
        cols.append((*np.clip(rgb, 0, 1), 1.0))
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.2, zorder=3))

    def in_range(zz):
        return np.log(lam_min) - 1e-9 <= zz <= np.log(lam_max) + 1e-9

    def surf_z(a, c):
        for da, dc in ((0.0, 0.0), (-0.012, 0.012), (0.012, 0.0), (0.0, -0.012), (-0.03, 0.03)):
            v = z_at(a + da, c + dc)
            if np.isfinite(v):
                return float(v)
        return float(np.log(lam_lo))

    # the box theta_min <= theta_D <= theta_M <= 1: a prism over the triangle
    side_top = [(t0, L10(c), l1) for c in g[::-1]]
    side_bot = [(t0, L10(c), L10(surf_z(g[0], c))) for c in g]
    ax.add_collection3d(Poly3DCollection([side_bot + side_top], facecolor="#9fb4c7", edgecolor="none", alpha=0.06,
                                         zorder=0))
    ax.plot([t0, t0, 0.0, t0], [t0, 0.0, 0.0, t0], [l1] * 4, color=EDGE, lw=0.6, zorder=1)
    for xx, yy in ((t0, t0), (0.0, 0.0)):
        ax.plot([xx, xx], [yy, yy], [L10(surf_z(xx * np.log(10), yy * np.log(10))), l1], color=EDGE, lw=0.6, zorder=1)
    ax.text(t0 + 0.10, t0 + 0.02, l1 + 0.10, r"$\mathcal{S}$", fontsize=7.5 * fs, color="#4f5a63", ha="center")

    # back wall theta_D = theta_M, from the boundary up to the top, colored by L_D inside the set
    wall, centers = [], []
    n_wall, n_up, top = 168, 136, np.log(lam_hi)
    gw = np.linspace(np.log(th_min), 0.0, n_wall)
    for k in range(n_wall - 1):
        a1, a2 = gw[k], gw[k + 1]
        z1, z2 = surf_z(a1, a1), surf_z(a2, a2)
        fr = np.linspace(0.0, 1.0, n_up + 1)
        for j in range(n_up):
            b1, t1 = z1 + fr[j] * (top - z1), z1 + fr[j + 1] * (top - z1)
            b2, t2 = z2 + fr[j] * (top - z2), z2 + fr[j + 1] * (top - z2)
            wall.append([(L10(a1), L10(a1), L10(b1)), (L10(a1), L10(a1), L10(t1)), (L10(a2), L10(a2), L10(t2)),
                         (L10(a2), L10(a2), L10(b2))])
            centers.append((0.5 * (a1 + a2), 0.25 * (b1 + t1 + b2 + t2)))
    am, zm = np.array(centers).T
    inside = np.array([in_range(v) for v in zm])
    ld_wall, lm_wall = np.full(am.size, np.nan), np.full(am.size, np.nan)
    ld_wall[inside] = loss("L_D", am[inside], am[inside], zm[inside])
    lm_wall[inside] = loss("L_M", am[inside], am[inside], zm[inside])
    wcol = []
    for ok, ld_k, lm_k in zip(inside, ld_wall, lm_wall):
        if not ok:
            wcol.append((0.965, 0.970, 0.975, 0.55))
            continue
        rgb = band(ld_k)
        rgb = 0.80 * rgb + 0.20 if lm_k <= eps_M else 0.80 * _gray(rgb, keep) + 0.20
        wcol.append((*rgb, 0.80))
    ax.add_collection3d(Poly3DCollection(wall, facecolors=wcol, edgecolors="none", zorder=0.5))

    # the three cut faces below the boundary, in grays of the same bands
    skirt, centers = [], []
    n_v = 26
    for edge in ([(a, a) for a in g], [(g[0], c) for c in g], [(a, g[-1]) for a in g]):
        tops = [surf_z(a, c) for a, c in edge]
        for k, ((a1, c1), (a2, c2)) in enumerate(zip(edge[:-1], edge[1:])):
            z1, z2 = tops[k], tops[k + 1]
            if max(z1, z2) <= floor + 1e-6:
                continue
            fr = np.linspace(0.0, 1.0, n_v + 1)
            for j in range(n_v):
                b1, t1 = floor + fr[j] * (z1 - floor), floor + fr[j + 1] * (z1 - floor)
                b2, t2 = floor + fr[j] * (z2 - floor), floor + fr[j + 1] * (z2 - floor)
                skirt.append([(L10(a1), L10(c1), L10(b1)), (L10(a1), L10(c1), L10(t1)), (L10(a2), L10(c2), L10(t2)),
                              (L10(a2), L10(c2), L10(b2))])
                centers.append((0.5 * (a1 + a2), 0.5 * (c1 + c2), 0.25 * (b1 + t1 + b2 + t2)))
    ac, cc, zc = np.array(centers).T
    inside = np.array([in_range(v) for v in zc])
    ld_skirt = np.full(ac.size, np.nan)
    ld_skirt[inside] = loss("L_D", ac[inside], cc[inside], zc[inside])
    scol = []
    for ok, ld_k in zip(inside, ld_skirt):
        if not ok:
            scol.append((0.90, 0.905, 0.91, 1.0))
            continue
        gray = 0.38 + 0.55 * float(band(ld_k) @ np.array([0.299, 0.587, 0.114]))
        scol.append((gray, gray, gray * 1.01, 1.0))
    ax.add_collection3d(Poly3DCollection(skirt, facecolors=scol, edgecolors=scol, linewidths=0.15, zorder=2))

    # the search path (straight in log scales), with a curtain down to the boundary in its own L_D color
    P = path
    zi = mtri.LinearTriInterpolator(tri, L10(z))
    segs, quads, qcol = [], [], []
    for i in range(len(P) - 1):
        t = np.linspace(0, 1, 31)
        q = P[i, :3][None, :] + t[:, None] * (P[i + 1, :3] - P[i, :3])[None, :]
        segs += [[tuple(L10(q[j])), tuple(L10(q[j + 1]))] for j in range(30)]
    for i in range(len(P) - 1):
        t = np.linspace(0, 1, 41)
        q = P[i][None, :] + t[:, None] * (P[i + 1] - P[i])[None, :]
        base = [min(float(zi(a, c)) if np.isfinite(zi(a, c)) else l0, float(L10(h))) for a, c, h in q[:, :3]]
        for j in range(40):
            quads.append([(L10(q[j, 0]), L10(q[j, 1]), base[j]), (L10(q[j, 0]), L10(q[j, 1]), L10(q[j, 2])),
                          (L10(q[j + 1, 0]), L10(q[j + 1, 1]), L10(q[j + 1, 2])),
                          (L10(q[j + 1, 0]), L10(q[j + 1, 1]), base[j + 1])])
            qcol.append((*band(0.5 * (q[j, 3] + q[j + 1, 3])), 0.55))
    ax.add_collection3d(Poly3DCollection(quads, facecolors=qcol, edgecolors="none", zorder=5))
    ax.add_collection3d(Line3DCollection(segs, colors="white", linewidths=2.8, zorder=7))
    ax.add_collection3d(Line3DCollection(segs, colors=INK, linewidths=1.2, zorder=8))
    ax.scatter(L10(P[:-1, 0]), L10(P[:-1, 1]), L10(P[:-1, 2]), color="white", s=float(cfg["point_size"]), marker="o",
               edgecolors=INK, linewidths=0.45, depthshade=False, zorder=9)
    E = P[-1]
    ax.scatter([L10(E[0])], [L10(E[1])], [L10(E[2])], marker="*", s=44, color=STAR, edgecolors="none", linewidths=0,
               depthshade=False, zorder=13)
    ax.text(L10(P[0, 0]) + 0.02, L10(P[0, 1]), L10(P[0, 2]) + float(cfg["start_dz"]), f"start {labels[0]}",
            fontsize=6.2 * fs, color=INK, ha="left")
    ax.plot([t0, t0], [0.0, 0.0], [L10(surf_z(g[0], g[-1])), l1], color=EDGE, lw=0.6, alpha=0.7, zorder=14)

    tk = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    ax.set_xticks(np.log10(tk))
    ax.set_xticklabels([f"{v:g}" for v in tk])
    ax.set_yticks(np.log10(tk))
    ax.set_yticklabels([f"{v:g}" for v in tk])
    zt = [1.0 / float(v) for v in cfg["lam_ticks"]]
    ax.set_zticks(np.log10(zt))
    ax.set_zticklabels([f"{1.0 / v:.3g}" for v in zt])
    ax.set_xlim(t0 - 0.04, 0.04)
    ax.set_ylim(t0 - 0.04, 0.04)
    ax.set_zlim(l0, l1)
    ax.set_xlabel(r"$\theta_D$", labelpad=-5)
    ax.set_ylabel(r"$\theta_M$", labelpad=-5)
    ax.set_zlabel("")
    panel_scale.zlabel_on_top(ax, r"$\lambda$", xy=(0.945, 0.815), fontsize=7.5 * fs)
    handles = [_star_handle(labels[1]),
               Patch(facecolor=band_rgb[3], edgecolor="white", linewidth=0.6,
                     label=r"feasible, colored by $\mathcal{L}_D$"),
               Patch(facecolor="#9a9a9b", edgecolor="white", linewidth=0.6, label="infeasible")]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=legend_anchor, frameon=True, fancybox=False,
                     framealpha=1.0, edgecolor="#9aa3aa", fontsize=5.8 * fs, handlelength=1.6, borderpad=0.5,
                     labelspacing=0.45)
    leg.get_frame().set_linewidth(0.5)
    return len(polys)


def panel_front(fig, ax, mesh, path, labels, eps, sc, cfg, fs, legend_anchor):
    """path rows: L_f, L_M, L_D of the accepted iterates; labels: (start, s*)."""
    eps_f, eps_M = eps
    T, band, levels = sc["T"], sc["band"], sc["LEVELS"]
    S = mesh_interp.box_samples(mesh, cfg["lamp_range"], n_theta=48, n_lam=97, th_min=float(cfg["theta_min"]))
    P = path
    if cfg.get("window"):
        w = [float(v) for v in cfg["window"]]
        XL, YL = (w[0], w[1]), (w[2], w[3])
    else:
        XL, YL = panel_scale.window_from(P[:, 0], P[:, 1], eps)
    nx, ny = 88, 74
    gx, gy = np.linspace(*XL, nx), np.linspace(*YL, ny)
    X, Y = np.meshgrid(gx, gy)
    V = mesh_interp.front(S, X, Y)
    feas = np.isfinite(V)
    v_range = (float(np.nanmin(V)), float(np.nanmax(V)))
    # V is a minimum over a finite sample and descends in steps; smoothing inside the defined region keeps it monotone
    W = feas.astype(float)
    Vs = gaussian_filter(np.where(feas, V, 0.0) * W, 1.5, mode="nearest") / np.maximum(
        gaussian_filter(W, 1.5, mode="nearest"), 1e-9)
    V = np.where(feas, Vs, np.nan)
    Z = T(V)
    zb = -0.07

    def front_at(ef, em):
        i = np.clip(np.searchsorted(gx, ef) - 1, 0, nx - 2)
        j = np.clip(np.searchsorted(gy, em) - 1, 0, ny - 2)
        u, v = (ef - gx[i]) / (gx[i + 1] - gx[i]), (em - gy[j]) / (gy[j + 1] - gy[j])
        q = np.array([[V[j, i], V[j, i + 1]], [V[j + 1, i], V[j + 1, i + 1]]])
        if not np.isfinite(q).all():
            return float(np.nanmin(q)) if np.isfinite(q).any() else np.nan
        return float((1 - v) * ((1 - u) * q[0, 0] + u * q[0, 1]) + v * ((1 - u) * q[1, 0] + u * q[1, 1]))

    _style_3d(ax, 26, 40, (1.15, 1, 0.95))
    sx, sy = 1.0 / (XL[1] - XL[0]), 1.0 / (YL[1] - YL[0])
    polys, cols = [], []
    for j in range(ny - 1):
        for i in range(nx - 1):
            if not feas[j:j + 2, i:i + 2].all():
                continue
            q = [(X[j, i], Y[j, i], Z[j, i]), (X[j, i + 1], Y[j, i + 1], Z[j, i + 1]),
                 (X[j + 1, i + 1], Y[j + 1, i + 1], Z[j + 1, i + 1]), (X[j + 1, i], Y[j + 1, i], Z[j + 1, i])]
            a_ = np.array([(q[1][0] - q[0][0]) * sx, 0, q[1][2] - q[0][2]])
            b_ = np.array([0, (q[3][1] - q[0][1]) * sy, q[3][2] - q[0][2]])
            nrm = np.cross(a_, b_)
            nrm /= np.linalg.norm(nrm) + 1e-12
            nrm = nrm if nrm[2] > 0 else -nrm
            rgb = np.clip(band(V[j:j + 2, i:i + 2].mean()) * min(0.80 + 0.20 * float(np.clip(nrm @ LIGHT, 0, 1))
                                                                / LIGHT[2], 1.0), 0, 1)
            polys.append(q)
            cols.append((*rgb, 1.0))
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.2, zorder=3))

    faces = []   # the solid under the front: losses no choice of the scales attains
    for xs, ys, zs, ok in ((gx, np.full(nx, YL[0]), Z[0], feas[0]), (gx, np.full(nx, YL[1]), Z[-1], feas[-1]),
                           (np.full(ny, XL[0]), gy, Z[:, 0], feas[:, 0]),
                           (np.full(ny, XL[1]), gy, Z[:, -1], feas[:, -1])):
        for k in range(len(xs) - 1):
            if ok[k] and ok[k + 1]:
                faces.append([(xs[k], ys[k], zb), (xs[k], ys[k], zs[k]), (xs[k + 1], ys[k + 1], zs[k + 1]),
                              (xs[k + 1], ys[k + 1], zb)])
    ax.add_collection3d(Poly3DCollection(faces, facecolors="#f1f3f5", edgecolors="#f1f3f5", linewidths=0.2, zorder=2))

    f0, a0 = plt.subplots()
    for lv, lw, alpha in ((sc["MINOR"], 0.3, 0.55), (levels, 0.8, 0.97)):
        cs = a0.contour(X, Y, np.where(feas, V, np.nan), levels=lv)
        for segs_ in cs.allsegs:
            for seg in segs_:
                if len(seg) <= 3:
                    continue
                zc = np.array([front_at(a, c) for a, c in seg])
                if not np.isfinite(zc).all() or band(float(np.nanmedian(zc)) - 1e-6).mean() >= 0.58:
                    continue   # pale bands carry no lines
                ax.plot(seg[:, 0], seg[:, 1], T(zc) + 0.004, color=(1, 1, 1, alpha), lw=lw, zorder=4)
    plt.close(f0)

    # the two tolerances as edges of the feasible block, from the front up to the top; labels at their near ends
    edges = ((r"$\varepsilon_f$", (0.115, "right"), np.full(40, eps_f), np.linspace(YL[0], eps_M, 40)),
             (r"$\varepsilon_M$", (0.06, "left"), np.linspace(XL[0], eps_f, 40), np.full(40, eps_M)))
    for label, (dz, ha), xs, ys in edges:
        zs = np.array([front_at(a, c) for a, c in zip(xs, ys)])
        ok = np.isfinite(zs)
        if ok.sum() < 2:
            continue
        xs, ys, zs = xs[ok], ys[ok], T(zs[ok])
        wall = [[(xs[k], ys[k], zs[k]), (xs[k], ys[k], 1.0), (xs[k + 1], ys[k + 1], 1.0),
                 (xs[k + 1], ys[k + 1], zs[k + 1])] for k in range(len(xs) - 1)]
        ax.add_collection3d(Poly3DCollection(wall, facecolors="#9fb4c7", edgecolors="none", alpha=0.10, zorder=1))
        ax.plot(xs, ys, zs + 0.006, color="white", lw=2.4, zorder=5)
        ax.plot(xs, ys, zs + 0.007, color=TOLERANCE, lw=1.15, ls=(0, (3.4, 1.5)), zorder=5.5)
        ax.plot(xs, ys, np.full(len(xs), 1.0), color=EDGE, lw=0.5, zorder=1)
        ax.text(xs[0], ys[0], zs[0] + dz, label, fontsize=8 * fs, color=TOLERANCE, ha=ha, va="bottom", weight="bold",
                zorder=16)
    ax.plot([eps_f] * 2, [eps_M] * 2, [T(front_at(eps_f, eps_M)), 1.0], color=EDGE, lw=0.6, zorder=1)

    quads, qcol, segs = [], [], []
    for i in range(len(P) - 1):
        t_ = np.linspace(0, 1, 9)
        q = P[i][None, :] + t_[:, None] * (P[i + 1] - P[i])[None, :]
        base = np.array([front_at(a, c) for a, c in q[:, :2]])
        top = q[:, 2]
        base = np.where(np.isfinite(base), base, top)
        bz, tz = T(base), T(top)
        for j in range(8):
            quads.append([(q[j, 0], q[j, 1], min(bz[j], tz[j])), (q[j, 0], q[j, 1], tz[j]),
                          (q[j + 1, 0], q[j + 1, 1], tz[j + 1]), (q[j + 1, 0], q[j + 1, 1], min(bz[j + 1], tz[j + 1]))])
            qcol.append((*band(0.5 * (q[j, 2] + q[j + 1, 2])), 0.55))
            segs.append([(q[j, 0], q[j, 1], tz[j]), (q[j + 1, 0], q[j + 1, 1], tz[j + 1])])
    ax.add_collection3d(Poly3DCollection(quads, facecolors=qcol, edgecolors="none", zorder=5))
    ax.add_collection3d(Line3DCollection(segs, colors="white", linewidths=2.8, zorder=7))
    ax.add_collection3d(Line3DCollection(segs, colors=INK, linewidths=1.2, zorder=8))
    near = float(cfg["hide_near_star"])            # markers that would sit under the star are not drawn
    keep = ~((np.abs(P[:-1, 0] - P[-1, 0]) < near * (XL[1] - XL[0]))
             & (np.abs(P[:-1, 1] - P[-1, 1]) < near * (YL[1] - YL[0])))
    keep[0] = True
    Q = P[:-1][keep]
    ax.scatter(Q[:, 0], Q[:, 1], T(Q[:, 2]), color="white", s=float(cfg["point_size"]), edgecolors=INK, linewidths=0.45,
               depthshade=False, zorder=9)
    E = P[-1]
    ax.scatter([E[0]], [E[1]], [T(E[2])], marker="*", s=44, color=STAR, edgecolors="none", linewidths=0,
               depthshade=False, zorder=13, alpha=float(cfg["star_alpha"]))
    ax.text(P[0, 0], P[0, 1], T(P[0, 2]) + 0.06, "start", fontsize=6.2 * fs, color=INK, ha="center")

    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    if cfg.get("tick_steps"):  # fixed steps, so the tick labels do not depend on the matplotlib version
        for set_ticks, (lo, hi), step in zip((ax.set_xticks, ax.set_yticks), (XL, YL), cfg["tick_steps"]):
            set_ticks(np.round(np.arange(np.ceil(lo / step - 1e-9) * step, hi + 1e-9, step), 6))
    ax.set_zlim(zb, 1.0)
    labels_z = panel_scale.tick_labels(sc["TICKS"])     # a tick whose label repeats its neighbor's is dropped here
    ax.set_zticks(T(np.array([round(v, 4) for v, lab in zip(sc["TICKS"], labels_z) if lab])))
    ax.set_zticklabels([lab for lab in labels_z if lab])
    ax.set_xlabel(r"flow loss $\mathcal{L}_f$", labelpad=-4)
    ax.set_ylabel(r"mode loss $\mathcal{L}_M$", labelpad=-4)
    ax.set_zlabel("")
    panel_scale.zlabel_on_top(ax, r"$\mathcal{L}_D$", xy=(0.15, 0.775), fontsize=7.5 * fs)
    handles = [_star_handle(labels[1]),
               Line2D([], [], color=INK, lw=1.2, marker="o", ms=float(cfg["point_size"]) ** 0.5, mfc="white", mec=INK,
                      mew=0.45, label=f"search from {labels[0]}"),
               Line2D([], [], color=TOLERANCE, lw=1.15, ls=(0, (3.4, 1.5)),
                      label=r"tolerances $\varepsilon_f$, $\varepsilon_M$")]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=legend_anchor, frameon=True, fancybox=False,
                     framealpha=1.0, edgecolor="#9aa3aa", fontsize=5.6 * fs, handlelength=1.6, borderpad=0.5,
                     labelspacing=0.4)
    leg.get_frame().set_linewidth(0.5)
    return dict(front_quads=len(polys), front_range=v_range, front_defined=float(feas.mean()))


def fig_outer(mesh_files, outer_rows, eps, cfg):
    """outer_rows: the calibration's outer history (run.json 'outer'); eps: (eps_f, eps_M)."""
    acc = [r for r in outer_rows if r["accepted"]]
    if len(acc) < 2:
        raise SystemExit("the calibration has fewer than two accepted iterates; nothing to draw")
    rows, levels, dropped = mesh_interp.load(mesh_files)
    mesh = mesh_interp.Mesh(levels)
    sc = panel_scale.scale(*panel_scale.span(rows, [r["L_D"] for r in acc]))
    path_a = np.array([[*np.log([r["theta"][0], r["theta"][1], 1.0 / r["theta"][2]]), r["L_D"], r["L_M"], r["L_f"]]
                       for r in acc])
    path_b = np.array([[r["L_f"], r["L_M"], r["L_D"]] for r in acc])
    labels = (panel_scale.scales_label(acc[0]["theta"]), panel_scale.scales_label(acc[-1]["theta"]))

    fs = float(cfg["font_scale"])
    style.use({"font.family": "sans-serif", "font.sans-serif": style.SANS, "font.size": 6.5 * fs,
               "axes.labelsize": 7.5 * fs, "xtick.labelsize": 6 * fs, "ytick.labelsize": 6 * fs, **style.TRUETYPE})
    fig = plt.figure(figsize=tuple(cfg["size_in"]))
    ax_a = fig.add_subplot(1, 2, 1, projection="3d")
    ax_b = fig.add_subplot(1, 2, 2, projection="3d")
    for ax in (ax_a, ax_b):
        ax.patch.set_alpha(0.0)          # transparent, so the two axes rectangles may overlap
    # the axes exist at the scaled sizes; each panel is then drawn under its own type sizes, as in the paper
    style.use({**PANEL_RC, "axes.labelsize": 8}, reset=False)
    n_tri = panel_feasible_set(fig, ax_a, mesh, path_a, labels, eps, sc, cfg, fs, (0.0, 0.998))
    style.use({**PANEL_RC, "axes.labelsize": 7.5}, reset=False)
    info = panel_front(fig, ax_b, mesh, path_b, labels, eps, sc, cfg, fs, (0.53, 0.998))
    for x, y, lab in ((0.26, 0.085, "(a)"), (0.76, 0.085, "(b)")):
        fig.text(x, y, lab, fontsize=8.5 * fs, ha="center", va="center", color=INK)
    cax = fig.add_axes([0.28, 0.025, 0.44, 0.03])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=BoundaryNorm(sc["EDGES"], len(sc["BAND_RGB"])),
                                            cmap=ListedColormap(sc["BAND_RGB"])),
                      cax=cax, orientation="horizontal", spacing="uniform", ticks=sc["TICKS"])
    cb.ax.set_xticklabels(panel_scale.tick_labels(sc["TICKS"]))     # a repeated label stays a bare mark
    cb.ax.tick_params(labelsize=5.5 * fs, pad=1, length=2)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r"destination loss $\mathcal{L}_D$: darker is better", fontsize=5.8 * fs, labelpad=1)
    fig.subplots_adjust(left=-0.16, right=1.15, bottom=0.17, top=0.985, wspace=-0.16)
    notes = dict(mesh_rows=len(rows), levels=[float(1.0 / v) for v in mesh.lams], dropped_levels=dropped,
                 triangles=n_tri, path_iterates=len(acc), **info)
    return fig, notes
