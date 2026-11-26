"""Command line: hldcal {fetch, prepare, build, calibrate, solve, mesh, post, tables}.

Paths given on the command line are relative to the working directory: the flags (--config, --run, --out, ...) and
the path values of --set (paths.*, instance.origin_order). Paths inside a config file resolve against the config
(see hldcal.config); the calibration named in a lanes file resolves against the lanes file's root. When --config
or --lanes is omitted and configs/ is not in the working directory, the files of the source checkout are used.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import RunConfig
    from .instance import InstancePair

CHECKOUT = Path(__file__).resolve().parents[2]


def _value(text: str) -> Any:
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def _overrides(pairs: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in pairs or []:
        key, _, value = item.partition("=")
        if "." not in key or not value:
            raise SystemExit(f"--set expects section.key=value, got {item!r}")
        section, name = key.split(".", 1)
        out[f"{section}__{name}"] = _value(value)
    return out


def _default_file(given: str | None, relative: str) -> Path:
    """The given path, else ./<relative>, else <checkout>/<relative>."""
    if given is not None:
        path = Path(given)
        if not path.exists():
            raise SystemExit(f"{given} not found")
        return path
    for path in (Path(relative), CHECKOUT / relative):
        if path.exists():
            return path
    raise SystemExit(f"{relative} not found: run from the repository root or pass the file explicitly")


def _config(args: argparse.Namespace, **extra: Any) -> RunConfig:
    from .config import load_config

    path = _default_file(args.config, "configs/paper.toml")
    return load_config(path, **_overrides(getattr(args, "set", None)), **extra)


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    out = {"python": platform.python_version(), "platform": platform.system()}
    for pkg in ("hldcal", "numpy", "scipy", "pandas", "cvxpy", "clarabel", "mosek"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            continue
    return out


def _add_common(p: argparse.ArgumentParser, origins: bool = True) -> None:
    p.add_argument("--config", help="TOML config (default configs/paper.toml)")
    if origins:
        p.add_argument("--origins", type=int, required=True, help="number of estimation origins N")
    p.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE",
                   help="override one config key (repeatable), e.g. outer.max_outer=5")


def cmd_fetch(args: argparse.Namespace) -> None:
    from .data.fetch import fetch_public_data

    raw = fetch_public_data(args.out)
    print(f"public inputs are in {raw}; next: "
          f"hldcal prepare lodes --raw {raw / 'lodes'} --out {raw.parent / 'processed'}")


def cmd_prepare(args: argparse.Namespace) -> None:
    if args.what == "lodes":
        from .data.lodes import OD_FILE, SECTOR_FILE, prepare_od_table, prepare_sector_table

        out = Path(args.out)
        print(prepare_od_table(args.raw, out / OD_FILE))
        print(prepare_sector_table(args.raw, out / SECTOR_FILE))
    elif args.what == "tracts":
        from .data.tracts import prepare_county_tracts

        print(prepare_county_tracts(args.tiger, args.out))
    elif args.what == "network":
        from .data.network import network_from_matsim, write_network

        net = network_from_matsim(args.matsim)
        write_network(net, args.out)
        print(f"{len(net.links):,} links ({len(net.car_links()):,} with car), {len(net.nodes):,} nodes -> {args.out}")
    elif args.what == "counts":
        from .data.counts import prepare_detector_counts

        for path in prepare_detector_counts(args.pems, args.link_map, args.out, hours=tuple(args.hours),
                                            lane_type=args.lane_type):
            print(path)


def _check(args: argparse.Namespace, cfg: RunConfig, counts: bool = False) -> None:
    """Exit with a clear message, before any building, when an input (or the traffic counts if needed) is missing or
    the network's CRS differs from instance.crs."""
    from .instance import check_inputs

    try:
        check_inputs(cfg, counts=counts)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"hldcal {args.command}: {error}") from None


def _pair(args: argparse.Namespace, cfg: RunConfig) -> InstancePair:
    from .instance import build_instances

    return build_instances(cfg, args.origins)


def cmd_build(args: argparse.Namespace) -> None:
    from .runlog import setup_console

    setup_console()
    cfg = _config(args)
    _check(args, cfg)
    pair = _pair(args, cfg)
    print(json.dumps(pair.summary, indent=1))


def cmd_calibrate(args: argparse.Namespace) -> None:
    from .config import scales
    from .hld import HLDSolver, InnerProblem
    from .losses import LossEvaluator
    from .outer import calibrate
    from .outer.search import check_box
    from .runlog import RunRecorder

    conic_over = {k: v for k, v in (("threads", args.conic_threads), ("fd_threads", args.conic_fd_threads))
                  if v is not None}
    if args.conic_fd_parallel:
        conic_over["fd_parallel"] = True
    cfg = _config(args, conic=conic_over)
    _check(args, cfg, counts=True)
    if args.inner == "conic":
        from .conic import require_mosek

        require_mosek()
    try:
        check_box(scales(*cfg.outer.start), cfg.outer)
        rec = RunRecorder(args.out, console=True, overwrite=args.overwrite)
    except (ValueError, FileExistsError) as error:
        raise SystemExit(f"hldcal calibrate: {error}") from None
    out = Path(args.out)
    with rec:
        pair = _pair(args, cfg)
        problem = InnerProblem(pair.train, lambda0=cfg.instance.lambda0)
        evaluator = LossEvaluator(problem, pair.test, pair.acs_shares, pair.counts, draws=cfg.outer.bootstrap_draws,
                                  seed=cfg.outer.bootstrap_seed)
        if args.inner == "conic":
            from .conic import ConicSolver

            solver = ConicSolver(problem, cfg.conic, recorder=rec)
        else:
            solver = HLDSolver(problem, cfg.solver)
        rec.log(f"links {problem.n_links:,}; congestible {problem.n_cong:,}; taste block {problem.split}; "
                f"validation origins {evaluator.t_norig}")
        rec.update(run=dict(command="calibrate", inner=args.inner, origins=args.origins, tag=args.tag or out.name,
                            config=cfg.to_dict(), versions=_versions()), instance=pair.summary)
        calibrate(solver, evaluator, cfg.outer, rec)


def cmd_solve(args: argparse.Namespace) -> None:
    from .benchmark import single_solve
    from .config import scales
    from .runlog import setup_console, write_json

    setup_console()
    cfg = _config(args)
    _check(args, cfg)
    pair = _pair(args, cfg)
    record = single_solve(pair, args.method, scales(*args.scales), cfg, threads=args.threads)
    record["versions"] = _versions()
    write_json(Path(args.out), record)
    print(f"wrote {args.out}")


def _iterate(run_dir: Path, which: str) -> Path:
    its = sorted((p for p in (run_dir / "iterates").glob("it*.npz") if p.stem[2:].isdigit()),
                 key=lambda p: int(p.stem[2:]))
    if not its:
        raise SystemExit(f"no iterates under {run_dir}")
    if which in ("last", "final"):
        run = run_dir / "run.json"
        if run.exists():
            final = json.loads(run.read_text()).get("final")
            if final is not None and (run_dir / "iterates" / f"it{final['iter']}.npz").exists():
                return run_dir / "iterates" / f"it{final['iter']}.npz"
        return its[-1]
    if which == "start":
        return its[0]
    path = run_dir / "iterates" / f"it{int(which)}.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found")
    return path


def cmd_mesh(args: argparse.Namespace) -> None:
    from .config import config_root, resolve_path
    from .hld import HLDSolver, InnerProblem
    from .losses import LossEvaluator
    from .mesh import run_lane
    from .runlog import setup_console

    setup_console()
    cfg = _config(args)
    _check(args, cfg, counts=True)
    lanes_file = _default_file(args.lanes, "configs/mesh_lanes.toml")
    lanes = tomllib.loads(lanes_file.read_text())
    if args.lane not in lanes["lanes"]:
        raise SystemExit(f"lane {args.lane!r} not in {lanes_file}")
    lane, settings = lanes["lanes"][args.lane], lanes.get("settings", {})
    grid = lanes["grids"][lane["grid"]] if isinstance(lane["grid"], str) else lane["grid"]
    if args.run is not None:
        run_dir = Path(args.run)
    else:
        run_dir = resolve_path(lanes.get("calibration", "results/calibrate/hld_2250"), config_root(lanes_file))
    seed = _iterate(run_dir, lane.get("seed", "start"))
    solver_cfg = replace(cfg.solver, stall_restarts=int(settings.get("stall_restarts", cfg.solver.stall_restarts)),
                         reseed_patience=(cfg.solver.reseed_patience if settings.get("reseed", False) else None))
    pair = _pair(args, cfg)
    problem = InnerProblem(pair.train, lambda0=cfg.instance.lambda0)
    evaluator = LossEvaluator(problem, pair.test, pair.acs_shares, pair.counts)
    run_lane(HLDSolver(problem, solver_cfg), evaluator, lane["lam"], grid, seed,
             Path(args.out) / f"mesh_{args.lane}.json", resume=args.resume,
             start_iter=int(settings.get("start_iter", 6000)), step_iter=int(settings.get("step_iter", 1500)),
             stop_flow=float(settings.get("stop_flow", cfg.solver.stop_flow or 4e-3)), lane=args.lane)


def cmd_post(args: argparse.Namespace) -> None:
    from .instance import check_inputs
    from .post import evaluate_points
    from .runlog import setup_console

    setup_console()
    cfg = _config(args)
    _check(args, cfg)
    try:
        check_inputs(cfg, counts=True)
    except FileNotFoundError as error:
        logging.getLogger("hldcal").warning(f"{error}\npost.json gets no losses (L_D, L_M, L_f) without the traffic "
                                            "counts, so Table II cannot be made from it")
    run_dir = Path(args.run)
    points = {"ref": _iterate(run_dir, args.ref), "sol": _iterate(run_dir, args.sol)}
    run = run_dir / "run.json"
    tolerances = json.loads(run.read_text()).get("tolerances") if run.exists() else None
    pair = _pair(args, cfg)
    evaluate_points(pair, points, args.out, dump_train=args.dump_train, lambda0=cfg.instance.lambda0,
                    tolerances=tolerances)
    print(f"wrote {Path(args.out) / 'post.json'}")


def cmd_tables(args: argparse.Namespace) -> None:
    from .tables import table_cost, write_parameter_tables

    out = Path(args.out)
    if not (args.calibrations or args.solves or args.post):
        raise SystemExit("give --calibrations and/or --solves (Table I), or --post (Table II)")
    if args.calibrations or args.solves:
        cal = sorted(Path(args.calibrations).glob("*/run.json")) if args.calibrations else []
        sol = sorted(Path(args.solves).glob("*.json")) if args.solves else []
        df = table_cost([p.parent for p in cal], sol, out)
        print(df.to_string(index=False))
    if args.post:
        post = json.loads(Path(args.post).read_text())
        try:
            numbers = write_parameter_tables(args.post, out, post.get("tolerances"))
        except ValueError as error:
            raise SystemExit(f"hldcal tables: {error}") from None
        print(json.dumps(numbers, indent=1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hldcal", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download the public inputs (LODES, Gazetteer, ACS, TIGER), about 170 MB")
    p.add_argument("--out", help="raw-data directory (default $HLDCAL_DATA/raw, else data/raw)")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("prepare", help="prepare the public inputs and convert a network or counts")
    psub = p.add_subparsers(dest="what", required=True)
    q = psub.add_parser("lodes", help="LODES OD and sector tables for LA County")
    q.add_argument("--raw", required=True, help="directory with the LODES files (see docs/data.md)")
    q.add_argument("--out", required=True, help="output directory, e.g. data/processed")
    q = psub.add_parser("tracts", help="LA County TIGER tract polygons (maps figure)")
    q.add_argument("--tiger", required=True, help="tl_2020_06_tract.zip")
    q.add_argument("--out", required=True, help="output GeoPackage, e.g. data/processed/la_tracts_2020.gpkg")
    q = psub.add_parser("network", help="MATSim network to the links/nodes parquet format")
    q.add_argument("--matsim", required=True, help="MATSim network.xml or network.xml.gz")
    q.add_argument("--out", required=True, help="output directory, e.g. data/network")
    q = psub.add_parser("counts", help="detector counts and the link-to-detector map")
    q.add_argument("--pems", required=True, help="station-hour CSV (Station, Hour, Total Flow, Lane Type)")
    q.add_argument("--link-map", required=True, help="CSV with columns link and vds")
    q.add_argument("--hours", type=int, nargs=2, default=(6, 9), metavar=("FIRST", "LAST"),
                   help="first and last hour of the count window (default 6 9, i.e. 6-10 am)")
    q.add_argument("--lane-type", default="ML", help="PeMS lane type to keep (default ML, mainline)")
    q.add_argument("--out", required=True, help="output directory, e.g. data/counts")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("build", help="assemble (and cache) the instances and print the problem scale")
    _add_common(p)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("calibrate", help="bi-level calibration from the start scales")
    _add_common(p)
    p.add_argument("--inner", choices=("hld", "conic"), default="hld", help="inner solver (default hld)")
    p.add_argument("--conic-threads", type=int, help="MOSEK threads per cold solve (default: MOSEK's, all cores)")
    p.add_argument("--conic-fd-parallel", action="store_true",
                   help="run the three finite-difference conic solves at once (forked, Linux)")
    p.add_argument("--conic-fd-threads", type=int,
                   help="MOSEK threads of each parallel difference solve (default max(1, (threads or CPUs) // 3))")
    p.add_argument("--tag", help="label stored in run.json (default: the output directory name)")
    p.add_argument("--out", required=True, help="output directory for run.log, run.json and iterates/")
    p.add_argument("--overwrite", action="store_true",
                   help="replace a run already in --out (its run.log, run.json and iterates/ are removed first)")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("solve", help="one cold inner solve, timed, with the peak RSS of the process "
                                     "(instance build included)")
    _add_common(p)
    p.add_argument("--method", choices=("hld", "conic"), required=True, help="inner solver")
    p.add_argument("--scales", type=float, nargs=3, default=(1.0, 1.0, 1.0), metavar=("THETA_D", "THETA_M", "LAMBDA"),
                   help="scales of the solve (default 1 1 1, i.e. s_ref)")
    p.add_argument("--threads", type=int, help="MOSEK threads (conic only; default from the config)")
    p.add_argument("--out", required=True, help="output JSON record")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("mesh", help="one lane of the loss mesh behind the outer-search figure")
    _add_common(p)
    p.add_argument("--lanes", help="lane definitions (default configs/mesh_lanes.toml)")
    p.add_argument("--lane", required=True, help="lane name, A to L")
    p.add_argument("--run", help="calibration directory holding the seed iterates (default: from the lanes file)")
    p.add_argument("--resume", action="store_true", help="skip the points already in the lane's output")
    p.add_argument("--out", required=True, help="output directory; the lane writes mesh_<LANE>.json")
    p.set_defaults(func=cmd_mesh)

    p = sub.add_parser("post", help="score the reference and calibrated iterates without re-solving")
    _add_common(p)
    p.add_argument("--run", required=True, help="calibration directory")
    p.add_argument("--ref", default="0", help="iterate index of the reference point (default 0)")
    p.add_argument("--sol", default="last", help="iterate index of the solution (default: the final iterate)")
    p.add_argument("--dump-train", action="store_true",
                   help="also dump the estimation pairs, scored the same way as the validation origins (fixed "
                        "coefficients, no link prices; a diagnostic)")
    p.add_argument("--out", required=True, help="output directory for post.json and the parquet dumps")
    p.set_defaults(func=cmd_post)

    p = sub.add_parser("tables", help="Table I as CSV and LaTeX, Table II as LaTeX")
    p.add_argument("--calibrations", help="directory of calibration runs (each with run.json)")
    p.add_argument("--solves", help="directory of single-solve records")
    p.add_argument("--post", help="post.json")
    p.add_argument("--out", required=True, help="output directory")
    p.set_defaults(func=cmd_tables)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
