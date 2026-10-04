"""Figure code on synthetic inputs: mesh interpolation, the trade-off front, the color scale and two renders."""
import json
import sys

import numpy as np
import pytest

from conftest import REPO

pytest.importorskip("matplotlib")
sys.path.insert(0, str(REPO / "figures"))

import mesh_interp  # noqa: E402
import panel_scale  # noqa: E402

GRID = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
LAMBDAS = [0.02, 0.1, 0.5, 2.0]


def _losses(thD, thM, lam):
    x, y, z = np.log(thD), np.log(thM), np.log(1.0 / lam)
    return dict(L_D=4.0 + 0.01 * x - 0.004 * y + 0.002 * z, L_M=4.2 - 0.05 * x + 0.02 * z,
                L_f=1.78 + 0.004 * y - 0.003 * z)


def _mesh_files(tmp_path):
    rows = [dict(theta_D=a, theta_M=b, lam=lam, **_losses(a, b, lam))
            for lam in LAMBDAS for a in GRID for b in GRID if a <= b]
    path = tmp_path / "mesh_A.json"
    path.write_text(json.dumps(dict(meta={}, rows=rows)))
    return [path], rows


def test_mesh_interpolation_is_exact_for_linear_losses(tmp_path):
    files, rows = _mesh_files(tmp_path)
    loaded, levels, dropped = mesh_interp.load(files)
    assert len(loaded) == len(rows) and not dropped
    mesh = mesh_interp.Mesh(levels)
    assert np.allclose(sorted(mesh.lams), sorted(1.0 / np.array(LAMBDAS)))
    rng = np.random.default_rng(0)
    thD = np.exp(rng.uniform(np.log(0.03), np.log(0.4), 50))
    thM = np.minimum(1.0, thD * np.exp(rng.uniform(0.1, 1.0, 50)))
    lamp = np.exp(rng.uniform(np.log(1.0), np.log(40.0), 50))
    exact = _losses(thD, thM, 1.0 / lamp)
    for key in mesh_interp.LOSSES:
        assert np.allclose(mesh.loss(key, thD, thM, lamp), exact[key], atol=1e-9)
    ceiling = mesh.ceiling(0.1, 0.5, eps_f=1.772)
    assert np.isfinite(ceiling)
    assert 1.0 < ceiling < 50.0 and abs(mesh.loss("L_f", 0.1, 0.5, ceiling) - 1.772) < 1e-4


def test_front_is_monotone(tmp_path):
    files, _ = _mesh_files(tmp_path)
    mesh = mesh_interp.Mesh(mesh_interp.load(files)[1])
    S = mesh_interp.box_samples(mesh, (0.1, 250), n_theta=12, n_lam=15)
    ef = np.linspace(1.76, 1.80, 9)
    V = mesh_interp.front(S, ef, np.full(ef.size, 4.5))
    finite = V[np.isfinite(V)]
    assert finite.size > 2 and np.all(np.diff(finite) <= 1e-12)


def test_color_scale():
    sc = panel_scale.scale(4.0, 4.1)
    assert np.all(np.diff(sc["EDGES"]) > 0) and len(sc["BAND_RGB"]) == len(sc["EDGES"]) - 1
    assert sc["T"](4.0) == 0.0 and sc["T"](4.1) == 1.0
    assert sc["TICKS"][0] == 4.0 and abs(sc["TICKS"][-1] - 4.1) < 1e-12
    assert panel_scale.scales_label((0.35083, 1.0, 0.036883)) == "(0.35, 1, 0.037)"


def test_outer_and_distribution_figures_render(tmp_path):
    import pandas as pd
    import style
    from distributions import fig_profile_distance
    from outer_search import fig_outer

    files, _ = _mesh_files(tmp_path)
    path = [(1.0, 1.0, 1.0), (0.6, 1.0, 0.5), (0.3, 1.0, 0.1)]
    outer = [dict(theta=list(s), accepted=True, **{k: float(v) for k, v in _losses(*s).items()}) for s in path]
    eps = (outer[0]["L_f"], outer[0]["L_M"])
    cfg = dict(size_in=[3.45, 2.05], font_scale=0.68, theta_min=0.02, lamp_range=[0.1, 250],
               lam_ticks=[0.02, 0.1, 0.5, 2], window=[], gray_keep=0.25, start_dz=-0.22, point_size=3.2,
               star_alpha=0.85, hide_near_star=0.03)
    fig, notes = fig_outer(files, outer, eps, cfg)
    pdf, png = style.save(fig, tmp_path, "outer_panels", dpi=100)
    assert notes["path_iterates"] == 3 and png.exists() and not style.type3_fonts(pdf)

    rng = np.random.default_rng(1)
    pairs = pd.DataFrame({"origin_index": np.repeat(np.arange(4), 20), "h": np.repeat(np.arange(4), 20),
                          "w": np.tile(np.arange(20), 4), "distance_km": rng.uniform(0.5, 70.0, 80),
                          "observed_prob": rng.dirichlet(np.ones(80)), "modeled_prob": rng.dirichlet(np.ones(80))})
    fig, notes = fig_profile_distance(pairs, pairs, 5000.0, "(0.3, 1, 0.1)", "(1, 1, 1)",
                                      dict(draws=20, seed=1, band_km=2, max_km=60))
    pdf, _ = style.save(fig, tmp_path, "profile_distance")
    assert 0 <= notes["tv_distance_calibrated"] <= 1 and not style.type3_fonts(pdf)
