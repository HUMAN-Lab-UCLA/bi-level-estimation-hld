"""The inner problem in the unknowns z = (beta_D, beta_M, xi) at log-scales s = log(theta_D, theta_M, lambda).

Link prices are y = lambda t0 + xi on congestible links and y = lambda t0 elsewhere; xi >= 0 is the excess
(congestion) price. The residual R(z, s) stacks the moment residuals and the forward-latency congestion residual
xi - lambda [g(f) - t0], so R(z, s) = 0 is the equilibrium the outer level differentiates.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._typing import ArrayLike, FloatArray
from ..instance.data import InstanceData
from .oracle import PRICE_SCALE_FACTOR, Loading, beckmann_conjugate, inverse_bpr_share, reduced_dual_objective

if TYPE_CHECKING:
    from ..instance.assemble import Instance


class InnerProblem:
    """Bookkeeping around one estimation instance: unknown layout, link prices, the dual and its residual.

    ``calls`` counts oracle evaluations (one per gradient or residual).
    """

    def __init__(self, train: Instance | InstanceData, lambda0: float = 0.05) -> None:
        data: InstanceData = train.data if hasattr(train, "data") else train
        self.instance = train
        self.data = data
        self.t0 = np.asarray(data.free_flow_time, dtype=float)
        self.alpha = np.asarray(data.bpr_alpha, dtype=float)
        self.bpr_beta = np.asarray(data.bpr_beta, dtype=float)
        self.capacity = np.asarray(data.capacity, dtype=float)
        self.total_demand = float(data.total_demand)
        self.nd = int(data.destination_attributes.shape[1])
        self.nm = int(data.mode_attributes.shape[1])
        self.split = self.nd + self.nm
        self.n_links = int(self.t0.size)
        self.congestible = np.asarray(data.congestible)
        self.free_index = np.flatnonzero(self.congestible)
        self.n_cong = int(self.free_index.size)
        self.lambda0 = float(lambda0)
        self.price_scale = PRICE_SCALE_FACTOR * float(np.median(self.lambda0 * self.t0[self.congestible]))
        self.calls = 0

    @property
    def size(self) -> int:
        return self.split + self.n_cong

    @staticmethod
    def alphas(s: ArrayLike) -> tuple[float, float]:
        """Entropy multipliers (alpha_D, alpha_M) = 1 / theta - 1."""
        thD, thM = np.exp(s[0]), np.exp(s[1])
        return 1.0 / thD - 1.0, 1.0 / thM - 1.0

    def data_at(self, s: ArrayLike) -> InstanceData:
        return self.data.with_lambda(float(np.exp(s[2])))

    def floor(self, s: ArrayLike) -> FloatArray:
        """Free-flow prices lambda t0 on every link."""
        return float(np.exp(s[2])) * self.t0

    def price_from_xi(self, xi: ArrayLike, s: ArrayLike) -> FloatArray:
        price = self.floor(s)
        price[self.free_index] = price[self.free_index] + xi
        return price

    def parts(self, z: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """(beta_D, beta_M, xi) views of z."""
        return z[:self.nd], z[self.nd:self.split], z[self.split:]

    def gradient(self, beta_d: ArrayLike, beta_m: ArrayLike, price: FloatArray, s: ArrayLike
                 ) -> tuple[float, FloatArray, FloatArray, FloatArray, Loading]:
        """Dual value and gradient blocks at one point: one oracle call."""
        self.calls += 1
        aD, aM = self.alphas(s)
        data = self.data_at(s)
        value, g_d, g_m, loading = reduced_dual_objective(data, beta_d, beta_m, aD, aM, link_price=price)
        g_price = inverse_bpr_share(data, price) - np.asarray(loading.link_flow_share, dtype=float)
        value = value + beckmann_conjugate(data, price)
        return value, g_d, g_m, g_price, loading

    def bpr_excess(self, link_flow_share: ArrayLike) -> FloatArray:
        """Excess BPR latency t0 a (f / c)^b on the congestible links, f = N x flow share (negative shares at 0)."""
        fi = self.free_index
        f = (np.asarray(link_flow_share, dtype=float) * self.total_demand)[fi]
        return self.t0[fi] * self.alpha[fi] * np.power(np.maximum(f, 0.0) / self.capacity[fi], self.bpr_beta[fi])

    def congestion_residual(self, xi: FloatArray, loading: Loading, s: ArrayLike) -> FloatArray:
        lam = float(np.exp(s[2]))
        return xi - lam * self.bpr_excess(loading.link_flow_share)

    def residual(self, z: FloatArray, s: ArrayLike) -> tuple[FloatArray, Loading]:
        """R(z, s): moment residuals, then the congestion residual on every congestible link."""
        beta_d, beta_m, xi = self.parts(z)
        price = self.price_from_xi(xi, s)
        _, g_d, g_m, _, loading = self.gradient(beta_d, beta_m, price, s)
        return np.concatenate([g_d, g_m, self.congestion_residual(xi, loading, s)]), loading
