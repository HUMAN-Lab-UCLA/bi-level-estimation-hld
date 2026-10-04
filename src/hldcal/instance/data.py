"""The inner-problem data contract.

States are flattened along the hierarchy origin -> destination -> nest -> mode -> route: each entry of
``destination_origin`` is the origin of one feasible (i, j) pair, each entry of ``route_mode`` the (i, j, m)
parent of one route, and so on. Rows of ``link_route_incidence`` are link states, columns are routes.
Observed probabilities are joint (they sum to one over the whole hierarchy).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from scipy import sparse


class InstanceDataError(ValueError):
    """The arrays do not form a valid instance."""


def _float_vector(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise InstanceDataError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise InstanceDataError(f"{name} contains non-finite values")
    return array.copy()


def _index_vector(value: Any, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise InstanceDataError(f"{name} must be one-dimensional")
    integer = raw.astype(np.int64)
    if not np.array_equal(raw, integer):
        raise InstanceDataError(f"{name} must hold integer indices")
    return integer


def _feature_matrix(value: Any, rows: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != rows:
        raise InstanceDataError(f"{name} must have shape ({rows}, K); got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise InstanceDataError(f"{name} contains non-finite values")
    return array.copy()


def conditional_entropy(child: np.ndarray, parent: np.ndarray, child_parent: np.ndarray) -> float:
    """-sum_x p(x) log[p(x) / p(parent(x))] over the positive entries."""
    child = np.asarray(child, dtype=np.float64)
    parent = np.asarray(parent, dtype=np.float64)
    mapping = np.asarray(child_parent, dtype=np.int64)
    child_positive = child > 0.0
    parent_positive = parent[mapping] > 0.0
    if np.any(child_positive & ~parent_positive):
        raise InstanceDataError("positive child probability has a zero-probability parent")
    positive = child_positive & parent_positive
    if not np.any(positive):
        return 0.0
    return float(-np.sum(child[positive] * (np.log(child[positive]) - np.log(parent[mapping[positive]]))))


@dataclass(frozen=True)
class InstanceData:
    origin_probability: np.ndarray
    destination_origin: np.ndarray
    nest_destination: np.ndarray
    nest_type: np.ndarray
    mode_nest: np.ndarray
    route_mode: np.ndarray
    link_route_incidence: sparse.csr_matrix

    observed_destination_probability: np.ndarray
    observed_mode_probability: np.ndarray
    destination_attributes: np.ndarray
    mode_attributes: np.ndarray

    path_size: np.ndarray
    nest_tau: np.ndarray
    total_demand: float
    lambda_hat: float

    free_flow_time: np.ndarray
    capacity: np.ndarray
    bpr_alpha: np.ndarray
    bpr_beta: np.ndarray
    mode_availability: np.ndarray | None = None

    def __post_init__(self) -> None:
        origin = _float_vector(self.origin_probability, "origin_probability")
        destination_origin = _index_vector(self.destination_origin, "destination_origin")
        nest_destination = _index_vector(self.nest_destination, "nest_destination")
        nest_type = _index_vector(self.nest_type, "nest_type")
        mode_nest = _index_vector(self.mode_nest, "mode_nest")
        route_mode = _index_vector(self.route_mode, "route_mode")
        observed_destination = _float_vector(self.observed_destination_probability, "observed_destination_probability")
        observed_mode = _float_vector(self.observed_mode_probability, "observed_mode_probability")
        path_size = _float_vector(self.path_size, "path_size")
        tau = _float_vector(self.nest_tau, "nest_tau")
        t0 = _float_vector(self.free_flow_time, "free_flow_time")
        capacity = _float_vector(self.capacity, "capacity")
        alpha = _float_vector(self.bpr_alpha, "bpr_alpha")
        beta = _float_vector(self.bpr_beta, "bpr_beta")

        if origin.size == 0 or np.any(origin <= 0.0):
            raise InstanceDataError("origin_probability must be positive for every origin")
        if not np.isclose(origin.sum(), 1.0, atol=1.0e-9):
            raise InstanceDataError("origin_probability must sum to one")
        counts = {"destination": destination_origin.size, "nest": nest_destination.size,
                  "mode": mode_nest.size, "route": route_mode.size, "link": t0.size}
        if any(v == 0 for v in counts.values()):
            raise InstanceDataError(f"all state spaces must be nonempty; got {counts}")
        if observed_destination.size != counts["destination"]:
            raise InstanceDataError("observed_destination_probability does not match destination_origin")
        if observed_mode.size != counts["mode"]:
            raise InstanceDataError("observed_mode_probability does not match mode_nest")
        if self.mode_availability is None:
            availability = np.ones(counts["mode"], dtype=bool)
        else:
            raw = np.asarray(self.mode_availability)
            if raw.shape != (counts["mode"],):
                raise InstanceDataError("mode_availability does not match mode_nest")
            if raw.dtype != np.bool_:
                numeric = np.asarray(raw, dtype=float)
                if not np.all((numeric == 0.0) | (numeric == 1.0)):
                    raise InstanceDataError("mode_availability must be boolean or zero/one")
            availability = np.asarray(raw, dtype=bool).copy()
        if path_size.size != counts["route"]:
            raise InstanceDataError("path_size does not match route_mode")
        if nest_type.size != counts["nest"]:
            raise InstanceDataError("nest_type does not match nest_destination")
        if any(a.size != counts["link"] for a in (capacity, alpha, beta)):
            raise InstanceDataError("capacity and BPR parameters must match free_flow_time")
        for mapping, parent_count, name in ((destination_origin, origin.size, "destination_origin"),
                                            (nest_destination, counts["destination"], "nest_destination"),
                                            (mode_nest, counts["nest"], "mode_nest"),
                                            (route_mode, counts["mode"], "route_mode")):
            if np.any(mapping < 0) or np.any(mapping >= parent_count):
                raise InstanceDataError(f"{name} holds an invalid parent index")
            missing = np.flatnonzero(np.bincount(mapping, minlength=parent_count) == 0)
            if missing.size:
                raise InstanceDataError(f"{name} leaves parent states without children: {missing[:10].tolist()}")
        if tau.size == 0 or np.any(tau <= 0.0) or np.any(tau > 1.0 + 1.0e-12):
            raise InstanceDataError("nest_tau must satisfy 0 < tau <= 1")
        if np.any(nest_type < 0) or np.any(nest_type >= tau.size):
            raise InstanceDataError("nest_type holds an invalid tau index")
        if np.any(path_size <= 0.0) or np.any(path_size > 1.0 + 1.0e-9):
            raise InstanceDataError("path_size must satisfy 0 < psi <= 1")
        if np.any(observed_destination < 0.0) or np.any(observed_mode < 0.0):
            raise InstanceDataError("observed probabilities must be nonnegative")
        if np.any((observed_mode > 0.0) & ~availability):
            raise InstanceDataError("every positive observed mode choice must be available")
        available = np.bincount(nest_destination[mode_nest], weights=availability.astype(np.int64),
                                minlength=counts["destination"])
        if np.any(available == 0):
            raise InstanceDataError("every destination state needs at least one available mode")
        destination_attributes = _feature_matrix(self.destination_attributes, counts["destination"],
                                                 "destination_attributes")
        mode_attributes = _feature_matrix(self.mode_attributes, counts["mode"], "mode_attributes")
        by_origin = np.bincount(destination_origin, weights=observed_destination, minlength=origin.size)
        if not np.allclose(by_origin, origin, atol=1.0e-9, rtol=0.0):
            raise InstanceDataError("observed destination probabilities do not reproduce origin_probability")
        by_destination = np.bincount(nest_destination[mode_nest], weights=observed_mode,
                                     minlength=counts["destination"])
        if not np.allclose(by_destination, observed_destination, atol=1.0e-9, rtol=0.0):
            raise InstanceDataError("observed mode probabilities do not reproduce destination probabilities")
        incidence = sparse.csr_matrix(self.link_route_incidence, dtype=np.float64)
        if incidence.shape != (counts["link"], counts["route"]):
            raise InstanceDataError(f"link_route_incidence must have shape ({counts['link']}, {counts['route']})")
        if incidence.nnz == 0 or not np.all(np.isclose(incidence.data, 1.0, atol=1.0e-12)):
            raise InstanceDataError("link_route_incidence must be binary")
        if np.any(np.asarray(incidence.sum(axis=0)).reshape(-1) == 0.0):
            raise InstanceDataError("every route must use at least one link")
        if not np.isfinite(self.total_demand) or self.total_demand <= 0.0:
            raise InstanceDataError("total_demand must be positive and finite")
        if not np.isfinite(self.lambda_hat) or self.lambda_hat < 0.0:
            raise InstanceDataError("lambda_hat must be finite and nonnegative")
        if np.any(t0 <= 0.0) or np.any(capacity <= 0.0):
            raise InstanceDataError("free_flow_time and capacity must be strictly positive")
        if np.any(alpha < 0.0) or np.any(beta < 0.0):
            raise InstanceDataError("BPR alpha and beta must be nonnegative")

        for name, value in (("origin_probability", origin), ("destination_origin", destination_origin),
                            ("nest_destination", nest_destination), ("nest_type", nest_type),
                            ("mode_nest", mode_nest), ("route_mode", route_mode),
                            ("link_route_incidence", incidence),
                            ("observed_destination_probability", observed_destination),
                            ("observed_mode_probability", observed_mode),
                            ("destination_attributes", destination_attributes),
                            ("mode_attributes", mode_attributes), ("mode_availability", availability),
                            ("path_size", path_size), ("nest_tau", tau),
                            ("total_demand", float(self.total_demand)), ("lambda_hat", float(self.lambda_hat)),
                            ("free_flow_time", t0), ("capacity", capacity), ("bpr_alpha", alpha), ("bpr_beta", beta)):
            object.__setattr__(self, name, value)

    def with_lambda(self, lam: float) -> "InstanceData":
        """The same instance at another congestion scale: a shallow copy, no revalidation."""
        new = copy.copy(self)
        object.__setattr__(new, "lambda_hat", float(lam))
        return new

    @cached_property
    def congestible(self) -> np.ndarray:
        """Links with BPR congestion; the others are uncongested carriers (alpha = 0)."""
        return (self.bpr_alpha > 0.0) & (self.capacity > 0.0) & (self.free_flow_time > 0.0)

    @cached_property
    def mode_tau(self) -> np.ndarray:
        return np.asarray(self.nest_tau, dtype=float)[np.asarray(self.nest_type)[self.mode_nest]]

    @cached_property
    def nest_tau_by_nest(self) -> np.ndarray:
        return np.asarray(self.nest_tau, dtype=float)[np.asarray(self.nest_type)]

    @cached_property
    def observed_nest_probability(self) -> np.ndarray:
        return np.bincount(self.mode_nest, weights=self.observed_mode_probability, minlength=self.nest_destination.size)

    @cached_property
    def destination_entropy_target(self) -> float:
        return conditional_entropy(self.observed_destination_probability, self.origin_probability,
                                   self.destination_origin)

    @cached_property
    def mode_entropy_target(self) -> float:
        observed_nest = self.observed_nest_probability
        upper = conditional_entropy(observed_nest, self.observed_destination_probability, self.nest_destination)
        within = np.zeros_like(self.observed_mode_probability)
        positive = self.observed_mode_probability > 0.0
        parent = observed_nest[self.mode_nest]
        if np.any(parent[positive] <= 0.0):
            raise InstanceDataError("positive observed mode probability has a zero nest parent")
        within[positive] = -self.observed_mode_probability[positive] * (
            np.log(self.observed_mode_probability[positive]) - np.log(parent[positive]))
        mode_tau = self.nest_tau[self.nest_type[self.mode_nest]]
        return float(upper + np.dot(mode_tau, within))

    @cached_property
    def observed_destination_moments(self) -> np.ndarray:
        return self.destination_attributes.T @ self.observed_destination_probability

    @cached_property
    def observed_mode_moments(self) -> np.ndarray:
        return self.mode_attributes.T @ self.observed_mode_probability
