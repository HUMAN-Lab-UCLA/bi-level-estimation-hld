"""Losses of the outer level.

L_D  destination loss: log loss on the validation origins, scored without link prices (routes by path size alone);
L_M  mode loss: mean over the five modes of the equal-origin MAE (percentage points) of tract mode shares against
     ACS, over validation origins with their own ACS entry;
L_f  flow loss: detector log RMSE with a free intercept, on the estimation (train) equilibrium link flows
     (in-sample, since a detector counts every vehicle on its link).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd

from ._typing import ArrayLike, FloatArray
from .hld.oracle import Loading, hierarchical_loading
from .hld.problem import InnerProblem

if TYPE_CHECKING:
    from .data.counts import DetectorCounts
    from .instance import Instance


def prediction_metrics(instance: Instance, loading: Loading, acs_shares: dict[int, np.ndarray] | None
                       ) -> dict[str, Any]:
    """Destination and mode scores of one instance, observed LODES and ACS against the model."""
    data = instance.data
    orig = np.asarray(data.destination_origin, dtype=np.int64)
    n_orig = int(orig.max()) + 1
    p_obs = np.asarray(instance.observed_destination, dtype=float)
    p_obs = p_obs / p_obs.sum()
    p_mod = np.asarray(loading.destination_probability, dtype=float)
    o_obs = np.bincount(orig, weights=p_obs, minlength=n_orig)
    o_mod = np.bincount(orig, weights=p_mod, minlength=n_orig)
    q = p_mod / np.maximum(o_mod[orig], 1e-300)
    c_obs = p_obs / np.maximum(o_obs[orig], 1e-300)
    k = np.bincount(orig, minlength=n_orig)
    pos = p_obs > 0
    zero_hits = int((pos & (q <= 0)).sum())
    with np.errstate(divide="ignore"):
        log_loss = float(-(p_obs[pos] * np.log(q[pos])).sum()) if zero_hits == 0 else float("inf")
        entropy = float(-(p_obs[pos] * np.log(c_obs[pos])).sum())
    total = float(data.total_demand)
    t_obs = total * p_obs
    t_pred = total * q * o_obs[orig]
    sst = float(((t_obs - t_obs.mean()) ** 2).sum())
    lp = pos & (t_pred > 0)
    lo, lm = np.log(t_obs[lp]), np.log(t_pred[lp])
    out: dict[str, Any] = {
        "pairs": int(p_obs.size), "origins": int(n_orig), "commuters": total,
        "destination_log_loss": log_loss,
        "observed_conditional_entropy": entropy,
        "log_loss_minus_entropy_kl": log_loss - entropy,
        "uniform_log_loss": float((o_obs * np.log(np.maximum(k, 1))).sum()),
        "positive_outcomes_with_zero_probability": zero_hits,
        "cpc": float(2.0 * np.minimum(t_obs, t_pred).sum() / (t_obs.sum() + t_pred.sum())),
        "flow_rmse": float(np.sqrt(((t_pred - t_obs) ** 2).mean())),
        "flow_mean_observed": float(t_obs.mean()),
        "r2_raw_flows_identity": float(1.0 - ((t_obs - t_pred) ** 2).sum() / sst),
        "r2_log_flows_identity": float(1.0 - ((lo - lm) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()),
        "pearson_raw_flows": float(np.corrcoef(t_obs, t_pred)[0, 1]),
    }
    names = list(instance.mode_names)
    ids = list(instance.origins)
    if len(ids) != n_orig or not acs_shares:
        out["mode"] = {"skipped": "origin ids do not align or no ACS entries"}
        return out
    nm = len(names)
    pm = np.asarray(loading.mode_probability, dtype=float).reshape(-1, nm)
    s_mod = np.zeros((n_orig, nm))
    np.add.at(s_mod, orig, pm)
    s_mod /= np.maximum(s_mod.sum(axis=1, keepdims=True), 1e-300)
    has = np.array([o in acs_shares for o in ids])
    if has.sum() < 3:
        out["mode"] = {"skipped": f"{int(has.sum())} origins with own ACS entry"}
        return out
    s_obs = np.array([np.asarray(acs_shares[o], dtype=float) for o in ids if o in acs_shares])
    s_obs = s_obs / s_obs.sum(axis=1, keepdims=True)
    err = (s_mod[has] - s_obs) * 100.0
    w = o_obs[has] / o_obs[has].sum()
    county = (w[:, None] * s_obs).sum(axis=0)
    err_c = (county[None, :] - s_obs) * 100.0
    out["mode"] = {
        "origins_with_acs": int(has.sum()), "county_share": county.tolist(),
        "county_constant_mae_pp": {n: float(np.abs(err_c[:, m]).mean()) for m, n in enumerate(names)},
        "by_mode": {n: {"mae_pp_equal_origin": float(np.abs(err[:, m]).mean()),
                        "mae_pp_commuter_weighted": float((w * np.abs(err[:, m])).sum()),
                        "mean_signed_error_pp": float(err[:, m].mean()),
                        "observed_mean_share": float(s_obs[:, m].mean()),
                        "predicted_mean_share": float(s_mod[has][:, m].mean())}
                    for m, n in enumerate(names)}}
    return out


def detector_log_rmse(link_ids: Sequence[Any], link_flow: ArrayLike, counts: DetectorCounts) -> dict[str, Any]:
    """Free-intercept log RMSE over detectors; a detector's modeled flow is the mean over its matched links."""
    flow = np.asarray(link_flow, dtype=float)
    model = pd.DataFrame({"link": [str(i) for i in link_ids], "model_flow": flow[: len(link_ids)]})
    model = model[model["link"] != "None"]
    m = counts.links.merge(model, on="link", how="inner")
    m["pems"] = m["vds"].map(counts.window)
    m = m.dropna(subset=["pems"])
    det = (m.groupby("vds")
           .agg(model=("model_flow", "mean"), pems=("pems", "first"), links=("link", "count"))
           .reset_index(drop=False))
    d = det[(det["model"] > 0) & (det["pems"] > 0)]
    lr = np.log(d["model"].to_numpy()) - np.log(d["pems"].to_numpy())
    intercept = float(lr.mean()) if lr.size else float("nan")
    rmse = float(np.sqrt(((lr - intercept) ** 2).mean())) if lr.size else float("nan")
    return {"detector_log_rmse_free_intercept": rmse, "detector_model_to_count_ratio": float(np.exp(intercept)),
            "matched_link_rows": int(len(m)), "detectors": int(len(det)), "detectors_positive": int(len(d)),
            "links_per_detector_mean": float(det["links"].mean()) if len(det) else float("nan")}


class LossEvaluator:
    """L_D, L_M, L_f at a solved point, the per-origin decomposition of L_D and its paired-bootstrap SE.

    The flow loss needs ``counts`` and an InnerProblem built on an Instance (its link ids map links to detectors).
    """

    def __init__(self, problem: InnerProblem, test: Instance, acs_shares: dict[int, np.ndarray] | None,
                 counts: DetectorCounts | None, draws: int = 2000, seed: int = 20260917) -> None:
        self.problem = problem
        self.train = problem.instance
        self.link_ids: tuple | None = getattr(problem.instance, "link_ids", None)
        if counts is not None and self.link_ids is None:
            raise TypeError("the flow loss L_f needs an InnerProblem built on an Instance (link ids), not on "
                            "bare InstanceData")
        self.test = test
        self.shares = acs_shares
        self.counts = counts
        self.draws = int(draws)
        self.t_orig = np.asarray(test.data.destination_origin, np.int64)
        self.t_norig = int(self.t_orig.max()) + 1
        w = np.asarray(test.observed_destination, float)
        self.t_w = w / w.sum()
        self.t_O = np.bincount(self.t_orig, weights=self.t_w, minlength=self.t_norig)
        self.t_groups = [np.flatnonzero(self.t_orig == i) for i in range(self.t_norig)]
        self.rng = np.random.default_rng(seed)

    def losses(self, z: FloatArray, s: ArrayLike, detail: bool = False) -> dict[str, Any]:
        """L_D, L_M, L_f, R2 and CPC at (z, s); detail adds the validation log-probabilities and per-origin L_D."""
        P = self.problem
        beta_d, beta_m, xi = P.parts(z)
        _, _, _, _, loading = P.gradient(beta_d, beta_m, P.price_from_xi(xi, s), s)
        aD, aM = P.alphas(s)
        tl = hierarchical_loading(self.test.data, np.asarray(beta_d, float), np.asarray(beta_m, float), aD, aM)
        m = prediction_metrics(self.test, tl, self.shares)
        if "by_mode" not in m["mode"]:
            raise ValueError(f"L_M is undefined on these validation origins: {m['mode'].get('skipped')}")
        LM = float(np.mean([v["mae_pp_equal_origin"] for v in m["mode"]["by_mode"].values()]))
        if self.counts is None or self.link_ids is None:
            Lf = float("nan")
        else:
            flow = np.asarray(loading.link_flow_share, float) * P.total_demand
            Lf = float(detector_log_rmse(self.link_ids, flow, self.counts)["detector_log_rmse_free_intercept"])
        out: dict[str, Any] = dict(L_D=float(m["destination_log_loss"]), L_M=LM, L_f=Lf,
                                   R2=float(m["r2_raw_flows_identity"]), CPC=float(m["cpc"]))
        if detail:
            pm = np.asarray(tl.destination_probability, float)
            om = np.bincount(self.t_orig, weights=pm, minlength=self.t_norig)
            out["logq"] = np.log(np.maximum(pm / np.maximum(om[self.t_orig], 1e-300), 1e-300))
            out["ell"] = self.per_origin(out["logq"])
        return out

    def per_origin(self, a: FloatArray) -> FloatArray:
        """Per-origin validation loss of log-probabilities a (renormalized): -sum_j w_ij a_ij + O_i lse_i(a)."""
        lse = np.array([np.log(np.sum(np.exp(a[g]))) if g.size else 0.0 for g in self.t_groups])
        return -np.bincount(self.t_orig, weights=self.t_w * a, minlength=self.t_norig) + self.t_O * lse

    def paired_se(self, delta: FloatArray) -> float:
        """Paired-bootstrap SE over validation origins of sum_i delta_i / sum_i O_i (one RNG stream, call order)."""
        n = self.t_norig
        m = self.rng.multinomial(n, np.full(n, 1.0 / n), size=self.draws)
        vals = (m @ delta) / np.maximum(m @ self.t_O, 1e-300)
        return float(np.std(vals, ddof=1))
