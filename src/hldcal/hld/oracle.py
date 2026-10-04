"""The HLD oracle: closed-form hierarchical loading, the reduced dual and its BPR/Beckmann terms.

Given the taste coefficients, the entropy multipliers alpha = 1/theta - 1 and link prices y, one backward pass
(routes -> nested modes -> destinations) accumulates logsums and one forward pass returns joint probabilities,
moments and link flow shares. Utilities scale by theta = 1/(1 + alpha); the destination level inherits the mode
level's optimal value, logsum/theta_M. The reduced-dual gradient in the taste block is the moment residual.

The operation order here is load-bearing: the solver's L-BFGS-B trajectory is reproduced bit for bit only if
the reductions (bincount, maximum.at, CSR products) run in the same order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._typing import ArrayLike, FloatArray
from ..instance.data import InstanceData

PRICE_SCALE_FACTOR = 10.0


@dataclass(frozen=True)
class Loading:
    """Joint probabilities (they sum to one over the hierarchy), logsums, moments and link flow shares."""

    destination_probability: np.ndarray
    nest_probability: np.ndarray
    mode_probability: np.ndarray
    route_probability: np.ndarray
    route_logsum: np.ndarray
    mode_logsum: np.ndarray
    origin_logsum: np.ndarray
    destination_moments: np.ndarray
    mode_moments: np.ndarray
    link_flow_share: np.ndarray
    inner_value: float


def segment_logsumexp(values: FloatArray, parent: np.ndarray, parent_count: int) -> tuple[FloatArray, FloatArray]:
    """Log-sum-exp and softmax within parent groups, shifted by the per-parent maximum."""
    shift = np.full(parent_count, -np.inf)
    np.maximum.at(shift, parent, values)
    shift = np.where(np.isfinite(shift), shift, 0.0)
    exponentials = np.exp(values - shift[parent])
    totals = np.bincount(parent, weights=exponentials, minlength=parent_count)
    with np.errstate(divide="ignore"):
        logsum = np.where(totals > 0.0, np.log(totals) + shift, -np.inf)
    conditional = np.divide(exponentials, totals[parent], out=np.zeros_like(exponentials),
                            where=totals[parent] > 0.0)
    return logsum, conditional


def hierarchical_loading(data: InstanceData, beta_destination: ArrayLike, beta_mode: ArrayLike,
                         alpha_destination: float, alpha_mode: float, link_price: ArrayLike | None = None) -> Loading:
    """Evaluate the hierarchy in closed form at one dual point. Without prices, routes are scored by path size alone."""
    if alpha_destination < -1.0 or alpha_mode < -1.0:
        raise ValueError("entropy multipliers must satisfy alpha > -1")
    theta_destination = 1.0 / (1.0 + float(alpha_destination))
    theta_mode = 1.0 / (1.0 + float(alpha_mode))
    mode_count = data.mode_nest.size
    nest_count = data.nest_destination.size
    destination_count = data.destination_origin.size
    origin_count = data.origin_probability.size

    route_utility = np.log(np.asarray(data.path_size, dtype=float))
    if link_price is not None:
        prices = np.asarray(link_price, dtype=float)
        if prices.size != data.link_route_incidence.shape[0]:
            raise ValueError("link_price length does not match the link dimension")
        route_utility = route_utility - np.asarray(data.link_route_incidence.T @ prices, dtype=float).reshape(-1)
    route_logsum, route_conditional = segment_logsumexp(route_utility, data.route_mode, mode_count)

    mode_utility = route_logsum.copy()
    if data.mode_attributes.size:
        mode_utility = mode_utility + data.mode_attributes @ np.asarray(beta_mode, dtype=float)
    mode_utility = np.where(data.mode_availability, mode_utility, -np.inf)
    scaled_mode_utility = theta_mode * mode_utility / data.mode_tau
    nest_logsum, mode_conditional = segment_logsumexp(scaled_mode_utility, data.mode_nest, nest_count)
    inclusive_value = data.nest_tau_by_nest * nest_logsum
    mode_logsum, nest_conditional = segment_logsumexp(inclusive_value, data.nest_destination, destination_count)

    mode_value = mode_logsum / theta_mode
    destination_utility = mode_value.copy()
    if data.destination_attributes.size:
        destination_utility = destination_utility + data.destination_attributes @ np.asarray(beta_destination,
                                                                                             dtype=float)
    origin_logsum, destination_conditional = segment_logsumexp(theta_destination * destination_utility,
                                                               data.destination_origin, origin_count)
    origin_probability = np.asarray(data.origin_probability, dtype=float)
    inner_value = float(np.sum(origin_probability * origin_logsum / theta_destination))

    destination_probability = origin_probability[data.destination_origin] * destination_conditional
    nest_probability = destination_probability[data.nest_destination] * nest_conditional
    mode_probability = nest_probability[data.mode_nest] * mode_conditional
    route_probability = mode_probability[data.route_mode] * route_conditional

    destination_moments = (data.destination_attributes.T @ destination_probability
                           if data.destination_attributes.size else np.zeros(0))
    mode_moments = data.mode_attributes.T @ mode_probability if data.mode_attributes.size else np.zeros(0)
    link_flow_share = np.asarray(data.link_route_incidence @ route_probability, dtype=float).reshape(-1)
    return Loading(
        destination_probability=destination_probability, nest_probability=nest_probability,
        mode_probability=mode_probability, route_probability=route_probability, route_logsum=route_logsum,
        mode_logsum=mode_logsum, origin_logsum=origin_logsum,
        destination_moments=np.asarray(destination_moments, dtype=float).reshape(-1),
        mode_moments=np.asarray(mode_moments, dtype=float).reshape(-1),
        link_flow_share=link_flow_share, inner_value=inner_value)


def reduced_dual_objective(data: InstanceData, beta_destination: ArrayLike, beta_mode: ArrayLike,
                           alpha_destination: float = 0.0, alpha_mode: float = 0.0,
                           link_price: ArrayLike | None = None) -> tuple[float, FloatArray, FloatArray, Loading]:
    """Value V(beta) - beta'm_hat - alpha_D H_D - alpha_M H_M of the reduced dual and its moment gradients."""
    loading = hierarchical_loading(data, beta_destination, beta_mode, alpha_destination, alpha_mode, link_price)
    observed_destination = np.asarray(data.observed_destination_moments, dtype=float)
    observed_mode = np.asarray(data.observed_mode_moments, dtype=float)
    value = (loading.inner_value
             - float(np.asarray(beta_destination, dtype=float) @ observed_destination)
             - float(np.asarray(beta_mode, dtype=float) @ observed_mode)
             - float(alpha_destination) * float(data.destination_entropy_target)
             - float(alpha_mode) * float(data.mode_entropy_target))
    return (value, loading.destination_moments - observed_destination, loading.mode_moments - observed_mode,
            loading)


def inverse_bpr_share(data: InstanceData, link_price: ArrayLike) -> FloatArray:
    """Link flow share implied by a price: g_a(N s_a) = y_a / lambda, zero below lambda t0, BPR links only."""
    price = np.asarray(link_price, dtype=float)
    free_flow = np.asarray(data.free_flow_time, dtype=float)
    alpha = np.asarray(data.bpr_alpha, dtype=float)
    beta = np.asarray(data.bpr_beta, dtype=float)
    capacity = np.asarray(data.capacity, dtype=float)
    scale = float(data.lambda_hat)
    share = np.zeros_like(price)
    congestible = data.congestible & (scale > 0.0)
    if not np.any(congestible):
        return share
    ratio = np.zeros_like(price)
    np.divide(price, scale * free_flow, out=ratio, where=congestible)
    excess = np.maximum(ratio - 1.0, 0.0)
    normalized = np.divide(excess, alpha, out=np.zeros_like(price), where=congestible)
    flow = capacity * np.power(normalized, np.divide(1.0, beta, out=np.ones_like(beta), where=beta > 0.0))
    share[congestible] = flow[congestible] / float(data.total_demand)
    return share


def beckmann_conjugate(data: InstanceData, link_price: ArrayLike) -> float:
    """max_s { y's - lambda B(s) } for the Beckmann potential written over flow shares."""
    share = inverse_bpr_share(data, link_price)
    price = np.asarray(link_price, dtype=float)
    free_flow = np.asarray(data.free_flow_time, dtype=float)
    alpha = np.asarray(data.bpr_alpha, dtype=float)
    beta = np.asarray(data.bpr_beta, dtype=float)
    capacity = np.asarray(data.capacity, dtype=float)
    demand = float(data.total_demand)
    potential = free_flow * share
    congestible = data.congestible
    if np.any(congestible):
        coefficient = np.zeros_like(share)
        coefficient[congestible] = (free_flow[congestible] * alpha[congestible] * capacity[congestible]
                                    / (demand * (beta[congestible] + 1.0)))
        ratio = np.zeros_like(share)
        ratio[congestible] = demand * share[congestible] / capacity[congestible]
        potential = potential + coefficient * np.power(ratio, np.where(congestible, beta + 1.0, 1.0))
    return float(price @ share - float(data.lambda_hat) * np.sum(potential))
