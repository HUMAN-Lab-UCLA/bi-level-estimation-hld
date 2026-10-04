"""The inner problem as a conic program with exponential and power cones (the conic baseline).

    max  w_D H_D(p) + w_M H_M(p) + H_R(p) - lambda B(f)
    s.t. hierarchy consistency, unavailable modes at zero, f = A p_route,
         observed moments = model moments (the duals of these equalities are the taste coefficients beta)

with conditional entropies written through -rel_entr, the path-size term in the route entropy and one power-cone
group per BPR exponent in the Beckmann potential B. The entropy weights are (1/theta_D, 1/theta_M).
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from ..instance.data import InstanceData

if TYPE_CHECKING:
    import cvxpy


def aggregation_matrix(parent: np.ndarray, parent_count: int) -> sparse.csr_matrix:
    child = np.arange(parent.size, dtype=np.int64)
    return sparse.csr_matrix((np.ones(parent.size, dtype=np.float64), (parent, child)),
                             shape=(parent_count, parent.size))


def build_conic_problem(data: InstanceData, entropy_weights: tuple[float, float] = (1.0, 1.0)
                        ) -> tuple[cvxpy.Problem, dict[str, Any]]:
    """Returns (cvxpy.Problem, refs) with refs['moment']['destination'|'mode'] the moment constraints."""
    import cvxpy as cp

    n_dest = data.destination_origin.size
    n_nest = data.nest_destination.size
    n_mode = data.mode_nest.size
    n_route = data.route_mode.size
    n_link = data.free_flow_time.size
    with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        p_destination = cp.Variable(n_dest, nonneg=True, name="p_ij")
        p_nest = cp.Variable(n_nest, nonneg=True, name="p_ijN")
        p_mode = cp.Variable(n_mode, nonneg=True, name="p_ijm")
        p_route = cp.Variable(n_route, nonneg=True, name="p_ijmr")
        flow_share = cp.Variable(n_link, nonneg=True, name="f_am_over_N")
        constraints = [
            aggregation_matrix(data.destination_origin, data.origin_probability.size) @ p_destination
            == data.origin_probability,
            aggregation_matrix(data.nest_destination, n_dest) @ p_nest == p_destination,
            aggregation_matrix(data.mode_nest, n_nest) @ p_mode == p_nest,
            aggregation_matrix(data.route_mode, n_mode) @ p_route == p_mode,
            flow_share == data.link_route_incidence @ p_route,
        ]
        unavailable = np.flatnonzero(~data.mode_availability)
        if unavailable.size:
            constraints.append(p_mode[unavailable] == 0.0)

        destination_entropy = cp.sum(-cp.rel_entr(p_destination, data.origin_probability[data.destination_origin]))
        upper_nest_entropy = cp.sum(-cp.rel_entr(p_nest, p_destination[data.nest_destination]))
        mode_tau = data.nest_tau[data.nest_type[data.mode_nest]]
        within_nest_entropy = cp.sum(cp.multiply(mode_tau, -cp.rel_entr(p_mode, p_nest[data.mode_nest])))
        mode_entropy = upper_nest_entropy + within_nest_entropy
        route_entropy = cp.sum(-cp.rel_entr(p_route, p_mode[data.route_mode]))
        route_entropy = route_entropy + cp.sum(cp.multiply(p_route, np.log(data.path_size)))

        refs = {"moment": {}}
        if data.destination_attributes.shape[1]:
            refs["moment"]["destination"] = (
                data.observed_destination_moments - data.destination_attributes.T @ p_destination == 0.0)
            constraints.append(refs["moment"]["destination"])
        if data.mode_attributes.shape[1]:
            refs["moment"]["mode"] = data.observed_mode_moments - data.mode_attributes.T @ p_mode == 0.0
            constraints.append(refs["moment"]["mode"])

        normalized_capacity = data.capacity / data.total_demand
        potential = cp.sum(cp.multiply(data.free_flow_time, flow_share))
        for b in np.unique(data.bpr_beta[data.bpr_alpha > 0.0]):
            selected = np.flatnonzero((data.bpr_alpha > 0.0) & np.isclose(data.bpr_beta, b))
            exponent = float(b + 1.0)
            weights = (data.free_flow_time[selected] * data.bpr_alpha[selected] * normalized_capacity[selected]
                       / exponent)
            ratios = cp.multiply(1.0 / normalized_capacity[selected], flow_share[selected])
            potential += cp.sum(cp.multiply(weights, cp.power(ratios, exponent)))

        w_destination, w_mode = (float(w) for w in entropy_weights)
        if w_destination != 1.0:
            destination_entropy = w_destination * destination_entropy
        if w_mode != 1.0:
            mode_entropy = w_mode * mode_entropy
        objective = destination_entropy + mode_entropy + route_entropy - data.lambda_hat * potential
        problem = cp.Problem(cp.Maximize(objective), constraints)
    refs["flow_share"] = flow_share
    return problem, refs
