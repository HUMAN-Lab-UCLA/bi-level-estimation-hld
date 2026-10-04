"""Table I (cost of calibration from s_ref) and Table II (estimates and predictive performance).

Table I definitions
  Routes            route states of the estimation instance
  Total time (h)    HLD: calibration wall_seconds / 3600; conic: the conic calibration's wall time, a dash when the
                    run is absent or did not finish
  Per inner solve   time (min): one cold solve at s_ref. HLD: the calibration's start solve (tolerances in run.json),
                    else the hldcal solve record; conic: the hldcal solve record. Memory (GiB, the paper's GB): peak
                    RSS of the hldcal solve process at s_ref, instance build included. The CSV also holds
                    solve_min_hld_mean, the mean over all solves of the HLD calibration (the cold start solve and the
                    warm-started trials).

Table II rows
  log jobs          ln(max(A_j, 1)), A_j the number of commuters arriving at workplace tract j in the LODES OD table
                    (county residents, from other tracts)
  L_D, L_M, R2, CPC on the validation origins
  L_f               on the equilibrium link flows of the estimation instance (in-sample)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

DEST_ATTRIBUTES = ("distance_km", "log_size", "logdist", "match20")
DEST_ROWS = {"distance_km": r"distance $\widehat d_{ij}$ (km)", "log_size": r"log jobs $\ln\widehat A_j$",
             "logdist": r"log distance $\ln\widehat d_{ij}$", "match20": r"sector match $\widehat\kappa_{ij}$"}
MODE_ROWS = ["carpool constant", "walk constant", "bicycle constant", "transit constant",
             r"travel time $\widehat t_{ijm}$ (h)"]
DASH = "--"
DAGGER = "^{\\dagger}"


def _load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _calibrations(paths: Iterable[str | Path]) -> dict[tuple[str, int], dict[str, Any]]:
    out = {}
    for p in paths:
        p = Path(p)
        run = p / "run.json" if p.is_dir() else p
        if not run.exists():
            continue
        rec = _load(run)
        meta = rec.get("run", {})
        out[(meta.get("inner", "hld"), int(meta.get("origins", rec.get("instance", {}).get("origins", -1))))] = rec
    return out


def _solves(paths: Iterable[str | Path]) -> dict[tuple[str, int], dict[str, Any]]:
    out = {}
    for p in paths:
        rec = _load(p)
        out[(rec["method"], int(rec["origins"]))] = rec
    return out


def table_cost(calibration_runs: Iterable[str | Path], solve_records: Iterable[str | Path],
               out_dir: str | Path | None = None) -> pd.DataFrame:
    """Table I from calibration run directories and single-solve records (CSV and LaTeX when out_dir is set)."""
    cal = _calibrations(calibration_runs)
    sol = _solves(solve_records)
    origins = sorted({n for _, n in cal} | {n for _, n in sol})
    rows = []
    for n in origins:
        hld, conic = cal.get(("hld", n)), cal.get(("conic", n))
        s_hld, s_conic = sol.get(("hld", n)), sol.get(("conic", n))
        routes = next((int(r["instance"]["train_routes"]) for r in (hld, conic) if r and "instance" in r), None)
        if routes is None:
            routes = next((int(r["route_states"]) for r in (s_hld, s_conic) if r), None)
        solve_secs = [row["solve"]["seconds"] for row in (hld or {}).get("outer", []) if "solve" in row]
        cold = ((hld or {}).get("tolerances") or {}).get("start_solve_seconds")
        if cold is None and s_hld:
            cold = s_hld["solve_seconds"]
        rows.append({
            "origins": n, "routes": routes,
            "total_h_hld": hld["wall_seconds"] / 3600.0 if hld and "wall_seconds" in hld else None,
            "total_h_conic": conic["wall_seconds"] / 3600.0 if conic and "final" in conic and "wall_seconds" in conic
            else None,
            "solve_min_hld": cold / 60.0 if cold is not None else None,
            "solve_min_conic": s_conic["solve_seconds"] / 60.0 if s_conic else None,
            "mem_gib_hld": s_hld["peak_rss_gib"] if s_hld else None,
            "mem_gib_conic": s_conic["peak_rss_gib"] if s_conic else None,
            "solve_min_hld_mean": float(np.mean(solve_secs)) / 60.0 if solve_secs else None,
        })
    df = pd.DataFrame(rows)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "table_cost.csv", index=False)
        (out / "table_cost.tex").write_text(_cost_latex(df))
    return df


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _fmt(v: Any, digits: int) -> str:
    return DASH if _missing(v) else f"{v:.{digits}f}"


def _fmt_minutes(v: Any) -> str:
    """Two decimals below one minute, one above (0.07, 0.78, 7.5)."""
    return DASH if _missing(v) else f"{v:.2f}" if v < 1.0 else f"{v:.1f}"


def _cost_latex(df: pd.DataFrame) -> str:
    lines = [r"% Table I; needs booktabs, multirow and threeparttable", r"\begin{threeparttable}",
             r"\begin{tabular}{@{}rrrrrrrr@{}}", r"\toprule",
             r"\multicolumn{2}{c}{\multirow{2}{*}{Problem size}} & \multicolumn{2}{c}{\multirow{2}{*}{Total time (h)}}"
             r" & \multicolumn{4}{c}{Per inner solve} \\",
             r"\cmidrule(l){5-8}",
             r" & & & & \multicolumn{2}{c}{Time (min)} & \multicolumn{2}{c}{Memory (GB)} \\",
             r"\cmidrule(r){1-2}\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"Origins & Routes & HLD & Conic & HLD & Conic & HLD & Conic \\", r"\midrule"]
    for r in df.itertuples():
        routes = DASH if _missing(r.routes) or pd.isna(r.routes) else f"{int(r.routes):,}"
        lines.append(f"{r.origins:,} & {routes} & {_fmt(r.total_h_hld, 2)} & {_fmt(r.total_h_conic, 1)} & "
                     f"{_fmt_minutes(r.solve_min_hld)} & {_fmt(r.solve_min_conic, 0)} & {_fmt(r.mem_gib_hld, 1)} & "
                     f"{_fmt(r.mem_gib_conic, 0)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}[flushleft]\scriptsize",
              r"\item[] -- marks a calibration not finished within the 24~h cap. Time and memory per inner solve are "
              r"those of one cold solve at $\mathbf s^{\mathrm{ref}}$.",
              r"\end{tablenotes}", r"\end{threeparttable}"]
    return "\n".join(lines) + "\n"


def _f3(x: float) -> str:
    return f"{x:.3f}"


def _bold_better(a: float, b: float, lower: bool = True) -> tuple[str, str]:
    ra, rb = round(a, 3), round(b, 3)
    if ra == rb:
        return f"${_f3(a)}$", f"${_f3(b)}$"
    a_wins = (ra < rb) if lower else (ra > rb)
    bold = lambda x: f"$\\mathbf{{{_f3(x)}}}$"
    return (bold(a), f"${_f3(b)}$") if a_wins else (f"${_f3(a)}$", bold(b))


def _constrained(a: float, b: float, eps: float) -> tuple[str, str]:
    """A dagger marks a value above its tolerance; only a feasible value can be bold (three decimals)."""
    ra, rb, re = round(a, 3), round(b, 3), round(eps, 3)
    oa, ob = ra > re, rb > re
    ba = (not oa) and (ob or ra < rb)
    bb = (not ob) and (oa or rb < ra)
    fa = f"$\\mathbf{{{_f3(a)}}}$" if ba else f"${_f3(a)}{DAGGER if oa else ''}$"
    fb = f"$\\mathbf{{{_f3(b)}}}$" if bb else f"${_f3(b)}{DAGGER if ob else ''}$"
    return fa, fb


def _dest_names(post: dict[str, Any]) -> list[str]:
    return list(post["instance"].get("dest_attributes") or DEST_ATTRIBUTES)


def interpretation(post: dict[str, Any], point: str = "sol") -> dict[str, float]:
    """Odds ratios and percentages quoted in the text, from theta x beta at one point."""
    p = post["points"][point]
    names = _dest_names(post)
    bd = dict(zip(names, p["theta_beta_d"]))
    out = {"doubling_jobs_odds": float(np.exp(bd["log_size"] * np.log(2.0)))}
    lin = bd.get("distance_km", 0.0) * 10.0 + bd.get("logdist", 0.0) * np.log(2.0)
    out["odds_20_vs_10_km"] = float(np.exp(lin))
    if "match20" in bd:
        out["match_plus_0.1_odds"] = float(np.exp(bd["match20"] * 0.1))
    out["plus_1h_travel_time_change"] = float(np.exp(p["theta_beta_m"][-1]) - 1.0)
    if "mean_km" in p:
        out["mean_km_observed"] = p["mean_km"]["observed"]
        out["mean_km_modeled"] = p["mean_km"]["modeled"]
    if "ref" in post["points"] and "mean_km" in post["points"]["ref"]:
        out["mean_km_modeled_ref"] = post["points"]["ref"]["mean_km"]["modeled"]
    return out


def table_parameters(post: dict[str, Any], tolerances: dict[str, float] | None = None, ref: str = "ref",
                     sol: str = "sol") -> str:
    """Table II as LaTeX: theta x beta at s_ref and s*, then the predictive performance (L_D, L_M, R2 and CPC on the
    validation origins, L_f on the estimation flows)."""
    r, s = post["points"][ref], post["points"][sol]
    if not (r.get("losses") and s.get("losses")):
        raise ValueError("post.json has no losses (written without traffic counts): rerun hldcal post with the "
                         "counts (docs/data.md)")
    names = _dest_names(post)
    scales = lambda p: "({:.2g},{:.2g},{:.2g})".format(*p["theta"])
    lines = [f"% Table II; (theta_D, theta_M, lambda) = {scales(r)} (reference), {scales(s)} (calibrated)",
             r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
             r"$(\theta_D,\theta_M,\lambda)$ & Reference $\mathbf s^{\mathrm{ref}}$ & Calibrated $\mathbf s^\star$ \\",
             r"\midrule",
             r"\emph{Estimates, destination level} & $\theta_D\boldsymbol\beta^D$ & $\theta_D\boldsymbol\beta^D$ \\"]
    for name, a, b in zip(names, r["theta_beta_d"], s["theta_beta_d"]):
        lines.append(f"{DEST_ROWS.get(name, name)} & ${a:.3f}$ & ${b:.3f}$ \\\\")
    lines.append(r"\emph{Estimates, mode level} & $\theta_M\boldsymbol\beta^M$ & $\theta_M\boldsymbol\beta^M$ \\")
    for name, a, b in zip(MODE_ROWS, r["theta_beta_m"], s["theta_beta_m"]):
        lines.append(f"{name} & ${a:.3f}$ & ${b:.3f}$ \\\\")
    Lr, Ls = r["losses"], s["losses"]
    lines += [r"\midrule", r"\multicolumn{3}{@{}l}{\emph{Predictive performance}} \\"]
    lines.append("$\\mathcal L_D$ & {} & {} \\\\".format(*_bold_better(Lr["L_D"], Ls["L_D"])))
    for key, label in (("L_M", "$\\mathcal L_M$"), ("L_f", "$\\mathcal L_f$")):
        eps = (tolerances or {}).get("eps_M" if key == "L_M" else "eps_f")
        cells = _constrained(Lr[key], Ls[key], eps) if eps is not None else _bold_better(Lr[key], Ls[key])
        lines.append(f"{label} & {cells[0]} & {cells[1]} \\\\")
    lines.append("$R^2$ & {} & {} \\\\".format(*_bold_better(Lr["R2"], Ls["R2"], lower=False)))
    lines.append("CPC & {} & {} \\\\".format(*_bold_better(Lr["CPC"], Ls["CPC"], lower=False)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_parameter_tables(post_path: str | Path, out_dir: str | Path, tolerances: dict[str, float] | None = None
                           ) -> dict[str, Any]:
    post = _load(Path(post_path))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table_parameters.tex").write_text(table_parameters(post, tolerances))
    numbers = interpretation(post)
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1))
    return numbers
