import numpy as np
from scipy.special import logsumexp

from hldcal.config import scales
from hldcal.hld.oracle import (
    beckmann_conjugate,
    hierarchical_loading,
    inverse_bpr_share,
    reduced_dual_objective,
    segment_logsumexp,
)


def test_segment_logsumexp_matches_scipy():
    rng = np.random.default_rng(3)
    parent = rng.integers(0, 5, size=40)
    parent[:5] = np.arange(5)
    values = 30 * rng.standard_normal(40)
    values[[2, 7]] = -np.inf
    lse, cond = segment_logsumexp(values, parent, 5)
    for p in range(5):
        sel = parent == p
        assert np.isclose(lse[p], logsumexp(values[sel]))
        assert np.isclose(cond[sel].sum(), 1.0)
    assert np.all(cond[[2, 7]] == 0.0)


def test_loading_sums_to_origin_shares(train):
    d = train.data
    rng = np.random.default_rng(0)
    price = d.lambda_hat * d.free_flow_time + 0.01 * rng.random(d.free_flow_time.size)
    ld = hierarchical_loading(d, rng.standard_normal(2), rng.standard_normal(4), 0.3, -0.2, link_price=price)
    origins = np.bincount(d.destination_origin, weights=ld.destination_probability)
    assert np.allclose(origins, d.origin_probability, atol=1e-14)
    assert np.allclose(np.bincount(d.route_mode, weights=ld.route_probability, minlength=d.mode_nest.size),
                       ld.mode_probability, atol=1e-15)
    assert np.all(ld.mode_probability[~d.mode_availability] == 0.0)
    assert np.isclose(ld.route_probability.sum(), 1.0)


def _value_grad(problem, x, s):
    nd, split = problem.nd, problem.split
    value, g_d, g_m, g_p, _ = problem.gradient(x[:nd], x[nd:split], x[split:], s)
    return value, np.concatenate([g_d, g_m, g_p])


def test_reduced_dual_gradient_matches_finite_differences(problem):
    s = scales(0.6, 0.8, 0.5)
    rng = np.random.default_rng(1)
    price = problem.floor(s) + np.where(problem.congestible, 0.02 * rng.random(problem.n_links), 0.0)
    x = np.concatenate([0.3 * rng.standard_normal(problem.split), price])
    _, g = _value_grad(problem, x, s)
    for j in range(x.size):
        h = 1e-6 * max(1.0, abs(x[j]))
        up, dn = x.copy(), x.copy()
        up[j] += h
        dn[j] -= h
        fd = (_value_grad(problem, up, s)[0] - _value_grad(problem, dn, s)[0]) / (2 * h)
        assert np.isclose(fd, g[j], rtol=1e-5, atol=1e-8), (j, fd, g[j])


def test_value_includes_entropy_target_constant(train):
    d = train.data
    v0, *_ = reduced_dual_objective(d, np.zeros(2), np.zeros(4), 0.0, 0.0)
    v1, *_ = reduced_dual_objective(d, np.zeros(2), np.zeros(4), 0.5, 0.0)
    ld = hierarchical_loading(d, np.zeros(2), np.zeros(4), 0.5, 0.0)
    assert np.isclose(v1, ld.inner_value - 0.5 * d.destination_entropy_target)
    assert v0 != v1


def test_beckmann_conjugate_derivative_is_inverse_bpr(train):
    d = train.data.with_lambda(0.7)
    rng = np.random.default_rng(2)
    y = d.lambda_hat * d.free_flow_time * (1.0 + 0.5 * rng.random(d.free_flow_time.size))
    share = inverse_bpr_share(d, y)
    for a in np.flatnonzero(d.bpr_alpha > 0):
        h = 1e-7
        up, dn = y.copy(), y.copy()
        up[a] += h
        dn[a] -= h
        fd = (beckmann_conjugate(d, up) - beckmann_conjugate(d, dn)) / (2 * h)
        assert np.isclose(fd, share[a], rtol=1e-6, atol=1e-12)
    assert np.all(share[d.bpr_alpha == 0] == 0.0)


def test_inverse_bpr_inverts_the_latency(train):
    d = train.data.with_lambda(1.3)
    cong = d.bpr_alpha > 0
    share = np.where(cong, np.linspace(0.05, 0.6, d.free_flow_time.size), 0.0)
    flow = share * d.total_demand
    latency = d.free_flow_time * (1.0 + d.bpr_alpha * (flow / d.capacity) ** d.bpr_beta)
    recovered = inverse_bpr_share(d, d.lambda_hat * latency)
    assert np.allclose(recovered[cong], share[cong], rtol=1e-10)
    below = inverse_bpr_share(d, 0.5 * d.lambda_hat * d.free_flow_time)
    assert np.all(below == 0.0)
