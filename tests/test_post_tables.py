import json

import numpy as np

from conftest import paper_post
from hldcal.config import SolverConfig, scales
from hldcal.hld import HLDSolver
from hldcal.losses import detector_log_rmse
from hldcal.mesh import run_lane, sweep_order
from hldcal.tables import interpretation, table_cost, table_parameters

PAPER = paper_post()


def test_interpretation_numbers_of_the_paper():
    n = interpretation(PAPER)
    assert round(n["doubling_jobs_odds"], 1) == 1.6
    assert round(1 - n["odds_20_vs_10_km"], 1) == 0.4
    assert round(n["match_plus_0.1_odds"], 1) == 1.6
    assert round(n["plus_1h_travel_time_change"], 2) == -0.26


def test_parameter_table_marks():
    tex = table_parameters(PAPER, PAPER["tolerances"])
    assert r"$\mathbf{4.069}$" in tex and "$4.097$" in tex
    assert r"$\mathbf{4.118}$" in tex
    assert tex.count(r"\\") >= 15


def test_cost_table(tmp_path):
    run = tmp_path / "cal" / "hld_100"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps(dict(
        run=dict(inner="hld", origins=100), instance=dict(train_routes=99885), wall_seconds=59.0,
        tolerances=dict(eps_M=3.1, eps_f=1.7, start_solve_seconds=4.0),
        outer=[dict(solve=dict(seconds=12.0)), dict(solve=dict(seconds=8.4))], final={})))
    rec = tmp_path / "conic_100.json"
    rec.write_text(json.dumps(dict(method="conic", origins=100, solve_seconds=2094.0, peak_rss_gib=153.7,
                                   route_states=99885)))
    df = table_cost([run], [rec], tmp_path / "tables")
    row = df.iloc[0]
    assert row.routes == 99885 and np.isclose(row.total_h_hld, 59 / 3600)
    assert np.isclose(row.solve_min_hld, 4.0 / 60) and np.isclose(row.solve_min_hld_mean, 0.17)
    assert row.total_h_conic is None and np.isclose(row.solve_min_conic, 34.9)
    tex = (tmp_path / "tables" / "table_cost.tex").read_text()
    assert "100 & 99,885 & 0.02 & -- & 0.07 & 35 & -- & 154" in tex


def test_detector_log_rmse(train, problem):
    from conftest import make_counts

    flow = np.array([300.0, 500.0, 800.0, 100.0, 7.0, 9.0])
    out = detector_log_rmse(train.link_ids, flow, make_counts())
    lr = np.log([400.0 / 400.0, 800.0 / 900.0, 100.0 / 250.0])
    assert np.isclose(out["detector_log_rmse_free_intercept"], np.sqrt(np.mean((lr - lr.mean()) ** 2)))
    assert out["detectors"] == 3 and out["matched_link_rows"] == 4


def test_mesh_sweep_order():
    grid = np.array([0.02, 0.032, 0.05, 0.08, 0.125, 0.2, 0.32, 0.5, 1.0])
    order = sweep_order(grid)
    pairs = [p for p, _ in order]
    assert len(pairs) == len(set(pairs)) == 45 and all(j <= k for j, k in pairs)
    seen = set()
    for (j, k), pred in order:
        if pred is not None:
            assert pred in seen and abs(pred[0] - j) + abs(pred[1] - k) == 1
        seen.add((j, k))
    assert order[0] == ((5, 5), None)


def test_run_lane_on_the_synthetic_instance(tmp_path, problem, evaluator, tight_solver):
    sol = tight_solver.solve(scales(1, 1, 1))
    seed = tmp_path / "it0.npz"
    np.savez(seed, z=sol.z, s=scales(1, 1, 1))
    solver = HLDSolver(problem, SolverConfig(stall_restarts=2, reseed_patience=None))
    rows = run_lane(solver, evaluator, [0.5], [0.5, 1.0], seed, tmp_path / "mesh_X.json", start_iter=500,
                    step_iter=200)
    assert len(rows) == 3 and {(r["theta_D"], r["theta_M"]) for r in rows} == {(0.5, 0.5), (0.5, 1.0), (1.0, 1.0)}
    again = run_lane(solver, evaluator, [0.5], [0.5, 1.0], seed, tmp_path / "mesh_X.json", resume=True)
    assert len(again) == 3


def test_evaluate_points_writes_post_and_dumps(tmp_path, train, test_instance, tight_solver):
    import pandas as pd

    from conftest import acs_shares, make_counts
    from hldcal.instance import InstancePair
    from hldcal.post import evaluate_points

    pair = InstancePair(train=train, test=test_instance, acs_shares=acs_shares((101, 102, 103, 201, 202, 203)),
                        counts=make_counts(), summary={})
    points = {}
    for name, s in (("ref", scales(1, 1, 1)), ("sol", scales(0.5, 0.8, 0.6))):
        points[name] = tmp_path / f"{name}.npz"
        np.savez(points[name], z=tight_solver.solve(s).z, s=s)
    tol = dict(eps_M=4.0, eps_f=1.0)
    res = evaluate_points(pair, points, tmp_path / "post", tolerances=tol)
    post = json.loads((tmp_path / "post" / "post.json").read_text())
    assert post["tolerances"] == tol and res["tolerances"] == tol
    assert np.allclose(post["points"]["sol"]["theta"], [0.5, 0.8, 0.6])
    assert set(post["points"]["ref"]["losses"]) == {"L_D", "L_M", "L_f", "R2", "CPC"}
    dump = pd.read_parquet(tmp_path / "post" / post["points"]["sol"]["dump"])
    assert len(dump) == post["points"]["sol"]["dump_rows"] and np.isclose(dump["modeled_prob"].sum(), 1.0)
