import numpy as np

from hldcal.config import scales
from hldcal.hld.sensitivity import diagonal_scaling, implicit_sensitivity

S = scales(0.7, 0.9, 0.8)


def test_sensitivities_match_finite_difference_resolves(tight_solver):
    problem = tight_solver.problem
    sol = tight_solver.solve(S)
    U, info = tight_solver.sensitivity(sol.z, S, rtol=1e-10, restart=40, maxiter=50)
    assert all(row["rel_residual"] < 1e-6 for row in info)
    h = 3e-3
    split = problem.split
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        zp = tight_solver.solve(S + e, start=problem.parts(sol.z)).z
        zm = tight_solver.solve(S - e, start=problem.parts(sol.z)).z
        fd = (zp - zm) / (2 * h)
        assert np.allclose(U[:split, k], fd[:split], rtol=1e-3, atol=5e-5), (k, U[:split, k], fd[:split])
        free = sol.z[split:] > 1e-12
        assert np.allclose(U[split:, k][free], fd[split:][free], rtol=1e-3, atol=1e-5)


def test_active_set_excludes_links_at_the_bound(tight_solver):
    problem = tight_solver.problem
    sol = tight_solver.solve(S)
    z = sol.z.copy()
    z[problem.split] = 0.0
    D = diagonal_scaling(problem, z, S)
    assert np.all(D[problem.split:] == problem.price_scale)
    U, info = implicit_sensitivity(problem, z, S, D)
    assert np.all(U[problem.split, :] == 0.0)
    assert info[0]["fixed"] == 1 and info[0]["free"] == problem.n_cong - 1
