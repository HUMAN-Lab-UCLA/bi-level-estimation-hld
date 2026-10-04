"""The paper's figures from hldcal outputs.

    python figures/make_figures.py --results results [--out results/figures] [--only maps|distributions|outer]

outer_panels.pdf       Fig. 2: feasible set and trade-off front with the search path (hldcal calibrate, hldcal mesh)
maps.pdf               Fig. 3: observed and modeled arrivals by workplace tract (hldcal post, TIGER tract polygons)
profile_distance.pdf   Fig. 4: destination concentration and commute distance (hldcal post)

Inputs default to the [inputs] paths of configs/figures.toml under --results; --post, --calibration and --mesh
override them (paths relative to the working directory).

Every PDF embeds TrueType fonts only; the script fails if one contains a Type 3 font.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
import style  # noqa: E402
from panel_scale import scales_label  # noqa: E402

FIGURES = ("maps", "distributions", "outer")


def _tracts_default() -> Path:
    try:
        from hldcal.config import make_paths

        return make_paths(REPO).tracts
    except ImportError:
        return REPO / "data" / "processed" / "la_tracts_2020.gpkg"


def _existing(path: Path, hint: str) -> Path:
    if not path.exists():
        raise SystemExit(f"{path} not found: {hint}")
    return path


def _post(path: Path):
    post = json.loads(_existing(path, "run hldcal post first, or pass --post").read_text())
    sol, ref = post["points"]["sol"], post["points"]["ref"]
    label = lambda p: scales_label(p["theta"])
    return dict(sol=pd.read_parquet(path.parent / sol["dump"]), ref=pd.read_parquet(path.parent / ref["dump"]),
                commuters=float(sol["held_out"]["commuters"]), sol_label=label(sol), ref_label=label(ref))


def _save(fig, out: Path, name: str, **kw) -> Path:
    pdf, png = style.save(fig, out, name, **kw)
    if style.type3_fonts(pdf):
        raise SystemExit(f"{pdf} embeds a Type 3 font")
    return pdf


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="results directory written by hldcal")
    ap.add_argument("--config", default=str(REPO / "configs" / "figures.toml"))
    ap.add_argument("--out", help="output directory (default <results>/figures)")
    ap.add_argument("--tracts", help="LA County tract polygons (default <data>/processed/la_tracts_2020.gpkg)")
    ap.add_argument("--only", choices=FIGURES, action="append", help="draw only this figure (repeatable)")
    ap.add_argument("--post", help="post.json of hldcal post (default <results>/post/post.json)")
    ap.add_argument("--calibration", help="calibration directory with run.json (default <results>/calibrate/hld_2250)")
    ap.add_argument("--mesh", help="directory of mesh_*.json (default <results>/mesh)")
    args = ap.parse_args(argv)
    cfg = tomllib.loads(Path(args.config).read_text())
    results = Path(args.results)
    inputs = {key: Path(getattr(args, key)) if getattr(args, key) else results / cfg["inputs"][key]
              for key in ("post", "calibration", "mesh")}
    out = Path(args.out) if args.out else results / "figures"
    which = args.only or list(FIGURES)
    notes: dict = {}

    if "maps" in which or "distributions" in which:
        post = _post(inputs["post"])
    if "maps" in which:
        from maps import fig_maps

        tracts = Path(args.tracts or _tracts_default())
        if not tracts.exists():
            raise SystemExit(f"{tracts} not found: run hldcal prepare tracts (see docs/data.md) or pass --tracts")
        fig, notes["maps"] = fig_maps(post["sol"], post["commuters"], tracts, cfg["maps"])
        print("wrote", _save(fig, out, "maps", pad=0.01))
    if "distributions" in which:
        from distributions import fig_profile_distance

        fig, notes["profile_distance"] = fig_profile_distance(post["sol"], post["ref"], post["commuters"],
                                                              post["sol_label"], post["ref_label"],
                                                              cfg["distributions"])
        print("wrote", _save(fig, out, "profile_distance", pad=0.01))
    if "outer" in which:
        from outer_search import fig_outer

        run_json = _existing(inputs["calibration"] / "run.json", "run hldcal calibrate first, or pass --calibration")
        run = json.loads(run_json.read_text())
        eps = (float(run["tolerances"]["eps_f"]), float(run["tolerances"]["eps_M"]))
        mesh_files = sorted(inputs["mesh"].glob("mesh_*.json"))
        if not mesh_files:
            raise SystemExit(f"no mesh_*.json under {inputs['mesh']}: run hldcal mesh first, or pass --mesh")
        fig, notes["outer_panels"] = fig_outer(mesh_files, run["outer"], eps, cfg["outer"])
        print("wrote", _save(fig, out, "outer_panels", dpi=400, pad=0.02))

    out.mkdir(parents=True, exist_ok=True)
    notes_file = out / "figure_notes.json"  # updated, so per-figure runs keep each other's notes
    old = json.loads(notes_file.read_text()) if notes_file.exists() else {}
    notes_file.write_text(json.dumps({**old, **notes}, indent=1, default=float))
    for name, values in notes.items():
        print(f"  {name}: {values}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
