"""Score stored iterates without re-solving: post.json and the pair-level dumps the figures read."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .hld import InnerProblem
from .hld.oracle import Loading, hierarchical_loading
from .losses import LossEvaluator, detector_log_rmse, prediction_metrics
from .runlog import write_json

if TYPE_CHECKING:
    from .instance import Instance, InstancePair

logger = logging.getLogger("hldcal")


def _scalars(m: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in m.items():
        if isinstance(v, dict):
            out[k] = _scalars(v)
        elif isinstance(v, (list, tuple, np.ndarray)):
            if len(v) <= 8:
                out[k] = [float(x) for x in v]
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out[k] = float(v)
        else:
            out[k] = str(v)
    return out


def dump_pairs(instance: Instance, loading: Loading, commuters: float, path: Path) -> int:
    """One row per (origin, workplace) pair: observed and modeled shares, workers, mode shares (log_jobs is ln A_j)."""
    d = instance.data
    obs = np.asarray(instance.observed_destination, float)
    mod = np.asarray(loading.destination_probability, float)
    pairs = instance.pairs.reset_index(drop=True)
    out = pd.DataFrame({
        "h": pairs["h"].astype("int64"), "w": pairs["w"].astype("int64"),
        "origin_index": np.asarray(d.destination_origin, np.int64),
        "distance_km": np.asarray(d.destination_attributes, float)[:, 0],
        "log_jobs": np.asarray(d.destination_attributes, float)[:, 1],
        "observed_prob": obs / obs.sum(), "modeled_prob": mod / mod.sum()})
    out["observed_workers"] = out["observed_prob"] * commuters
    out["modeled_workers"] = out["modeled_prob"] * commuters
    nm = len(instance.mode_names)
    pm = np.asarray(loading.mode_probability, float).reshape(-1, nm)
    om = np.asarray(instance.observed_mode, float).reshape(-1, nm)
    for k, name in enumerate(instance.mode_names):
        out["mod_mode_" + name] = pm[:, k] / pm.sum()
        out["obs_mode_" + name] = om[:, k] / om.sum()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return len(out)


def _mean_km(instance: Instance, loading: Loading) -> dict[str, float]:
    km = np.asarray(instance.data.destination_attributes, float)[:, 0]
    obs = np.asarray(instance.observed_destination, float)
    mod = np.asarray(loading.destination_probability, float)
    return dict(observed=float(obs @ km / obs.sum()), modeled=float(mod @ km / mod.sum()))


def evaluate_points(pair: InstancePair, points: dict[str, Path], out_dir: str | Path, dump_train: bool = False,
                    lambda0: float = 0.05, tolerances: dict[str, Any] | None = None) -> dict[str, Any]:
    """Held-out metrics, losses and theta x beta at each stored iterate (name -> it<k>.npz).

    Writes post.json (with the calibration's tolerances when given) and one pair-level parquet dump of the validation
    pairs per point. 'in_sample' (and the dump_train parquet) is a diagnostic: the estimation origins scored the same
    way as the validation origins, with the coefficients fixed and no link prices, not the fitted equilibrium.
    """
    out_dir = Path(out_dir)
    problem = InnerProblem(pair.train, lambda0=lambda0)
    evaluator = LossEvaluator(problem, pair.test, pair.acs_shares, pair.counts)
    train, test = pair.train, pair.test
    res: dict[str, Any] = dict(instance=dict(
        train_origins=int(train.audit["origins_retained"]), test_origins=int(test.audit["origins_retained"]),
        train_pairs=int(train.audit["destination_states"]), test_pairs=int(test.audit["destination_states"]),
        train_routes=int(train.audit["route_states"]), test_routes=int(test.audit["route_states"]),
        links=int(train.audit["link_states"]), congestible=int(problem.n_cong),
        train_commuters=float(train.data.total_demand), test_commuters=float(test.data.total_demand),
        mode_names=list(test.mode_names), dest_attributes=pair.summary.get("dest_attributes"),
        origin_order_pinned=pair.summary.get("origin_order_pinned")), points={})
    if pair.counts is not None:
        # detectors matched to links of the estimation instance; the matching does not depend on the flows
        match = detector_log_rmse(train.link_ids, np.ones(len(train.link_ids)), pair.counts)
        res["instance"].update(detectors=int(pair.counts.n_detectors), detectors_matched=match["detectors"],
                               links_per_detector=match["links_per_detector_mean"])
    if tolerances is not None:
        res["tolerances"] = tolerances
    for name, npz in points.items():
        f = np.load(npz)
        z, s = np.asarray(f["z"], float), np.asarray(f["s"], float)
        if z.size != problem.size:
            raise ValueError(f"{Path(npz).name} holds {z.size} unknowns, this instance has {problem.size}")
        bd, bm, _ = problem.parts(z)
        thD, thM, lam = (float(np.exp(v)) for v in s)
        aD, aM = problem.alphas(s)
        logger.info(f"point {name}: theta=({thD:.4g},{thM:.4g}) lambda={lam:.4g}")
        tl = hierarchical_loading(test.data, bd, bm, aD, aM)
        mh = prediction_metrics(test, tl, pair.acs_shares)
        ti = hierarchical_loading(train.data, bd, bm, aD, aM)
        mi = prediction_metrics(train, ti, pair.acs_shares)
        L = evaluator.losses(z, s) if pair.counts is not None else {}
        path = out_dir / f"{name}_test.parquet"
        n = dump_pairs(test, tl, float(mh["commuters"]), path)
        if dump_train:
            dump_pairs(train, ti, float(mi["commuters"]), out_dir / f"{name}_train.parquet")
        res["points"][name] = dict(
            theta=[thD, thM, lam], beta_d=np.asarray(bd).tolist(), beta_m=np.asarray(bm).tolist(),
            theta_beta_d=(thD * np.asarray(bd)).tolist(), theta_beta_m=(thM * np.asarray(bm)).tolist(),
            losses={k: float(v) for k, v in L.items()}, held_out=_scalars(mh), in_sample=_scalars(mi),
            mean_km=_mean_km(test, tl), dump=path.name, dump_rows=n)
        logger.info(f"  held-out L_D {mh['destination_log_loss']:.5f} R2 {mh['r2_raw_flows_identity']:.4f} "
                    f"CPC {mh['cpc']:.4f} | theta*beta_D {np.round(thD * np.asarray(bd), 4).tolist()}")
    write_json(out_dir / "post.json", res)
    return res
