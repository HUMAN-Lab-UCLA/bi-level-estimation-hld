"""Run configuration: frozen dataclasses loaded from TOML.

A config file has the sections ``[instance]``, ``[solver]``, ``[outer]``, ``[conic]`` and ``[paths]``; a top-level
``inherit = "other.toml"`` key (relative to the file's directory) loads that file first. TOML has no null: the string
"none" sets an optional key to None (for example ``stop_flow = "none"`` runs the corrector without the flow stop rule).

Paths. The root of a config file is the parent of its directory when that directory is named ``configs``, else its
directory.
  - ``paths.data_root`` and ``instance.origin_order`` resolve against the root of the file that sets them, so an
    inherited value keeps the root of the file it comes from. A key that no file sets takes its default against the
    root of the base config (the file that inherits nothing): a config anywhere that inherits configs/paper.toml
    keeps paper.toml's paths.
  - The data root is ``--set paths.data_root``, else ``$HLDCAL_DATA``, else ``paths.data_root`` of the config,
    else ``<root>/data`` with the base config's root. The other ``[paths]`` entries are relative to it.
  - Overrides (``--set`` on the command line, keyword arguments of load_config) and ``$HLDCAL_DATA`` resolve
    against the working directory, every ``[paths]`` entry included.
"""
from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._typing import FloatArray


@dataclass(frozen=True)
class InstanceConfig:
    min_flow: int = 5
    holdout_fraction: float = 0.1
    split_seed: int = 21
    capacity_hours: float = 4.0
    dest_extra: tuple[str, ...] = ("logdist", "match20")
    lambda0: float = 0.05
    routes_per_road_mode: int = 3
    bpr_alpha: float = 0.15
    bpr_beta: float = 4.0
    walk_max_km: float = 5.0
    bike_max_km: float = 15.0
    speed_walk_kph: float = 4.8
    speed_bike_kph: float = 15.0
    speed_pt_kph: float = 22.0
    uncongested_capacity: float = 1.0e12
    county: str = "06037"
    crs: str = "EPSG:26945"
    origin_order: str | None = "configs/origin_order_la2019.txt"


@dataclass(frozen=True)
class SolverConfig:
    max_iter: int = 30000
    stop_flow: float | None = 4.0e-3
    stop_moment: float = 1.0e-4
    stop_quantile: float = 0.9999
    stall_patience: int = 400
    stall_restarts: int = 3
    reseed_patience: int | None = 15
    reseed_max: int = 50
    gtol: float = 1.0e-8


@dataclass(frozen=True)
class OuterConfig:
    start: tuple[float, float, float] = (1.0, 1.0, 1.0)
    eps_from_start: bool = True
    eps_M: float | None = None
    eps_f: float | None = None
    theta_min: float = 0.02
    lam_min: float = 0.001
    lam_max: float = 10.0
    delta0: float = 0.3
    delta_max: float = 0.6
    max_outer: int = 20
    stay_feasible: bool = True
    feasible_tol: float = 5.0e-4
    stop_at_full_radius: bool = True
    resolution_factor: float = 1.0
    bootstrap_draws: int = 2000
    bootstrap_seed: int = 20260917
    filter_gamma: float = 1.0e-4
    gmres_rtol: float = 1.0e-6
    gmres_restart: int = 40
    gmres_maxiter: int = 20


@dataclass(frozen=True)
class ConicConfig:
    pfeas: float = 1.0e-5
    dfeas: float = 1.0e-7
    rel_gap: float = 1.0e-4
    mu_red: float = 1.0e-8
    solve_form: str = "MSK_SOLVE_DUAL"
    threads: int = 0
    fd_step: float = 0.05
    fd_parallel: bool = False
    fd_threads: int = 0
    isolation: str = "auto"
    verbose: bool = False

    def parallel_fd_threads(self) -> int:
        """MOSEK threads of each parallel difference solve: fd_threads, else max(1, (threads or CPU count) // 3)."""
        return self.fd_threads or max(1, (self.threads or os.cpu_count() or 3) // 3)

    def mosek_params(self, threads: int | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {
            "MSK_DPAR_INTPNT_CO_TOL_PFEAS": self.pfeas,
            "MSK_DPAR_INTPNT_CO_TOL_DFEAS": self.dfeas,
            "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": self.rel_gap,
            "MSK_DPAR_INTPNT_CO_TOL_MU_RED": self.mu_red,
            "MSK_IPAR_INTPNT_SOLVE_FORM": self.solve_form,
        }
        threads = self.threads if threads is None else threads
        if threads:
            params["MSK_IPAR_NUM_THREADS"] = int(threads)
        return params


@dataclass(frozen=True)
class Paths:
    """Absolute input locations; ``root`` is the base config's root (rules in the module docstring)."""

    root: Path
    data_root: Path
    od: Path
    sectors: Path
    gazetteer: Path
    acs_seq27: Path
    acs_seq22: Path
    acs_geography: Path
    network: Path
    counts: Path
    cache: Path
    tracts: Path


def resolve_path(value: str | Path, base: Path) -> Path:
    """``value`` with ~ expanded; a relative path is taken relative to ``base``."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path(base) / p


_PATH_DEFAULTS = {
    "od": "processed/la_tract_od_2019.parquet",
    "sectors": "processed/la_tract_sectors_2019.parquet",
    "gazetteer": "raw/gazetteer/2020_Gaz_tracts_national.txt",
    "acs_seq27": "raw/acs/seq0027",
    "acs_seq22": "raw/acs/seq0022",
    "acs_geography": "raw/acs/geography.xlsx",
    "network": "network",
    "counts": "counts",
    "cache": "cache",
    "tracts": "processed/la_tracts_2020.gpkg",
}


@dataclass(frozen=True)
class RunConfig:
    instance: InstanceConfig = field(default_factory=InstanceConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    outer: OuterConfig = field(default_factory=OuterConfig)
    conic: ConicConfig = field(default_factory=ConicConfig)
    paths: Paths | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The settings for run.json, with paths written relative to <data> or <repo> where possible."""
        out: dict[str, Any] = {"source": self.source}
        for name in ("instance", "solver", "outer", "conic"):
            out[name] = dataclasses.asdict(getattr(self, name))
        if self.paths is not None:
            if self.instance.origin_order is not None:
                out["instance"]["origin_order"] = _portable(Path(self.instance.origin_order), self.paths)
            out["paths"] = {f.name: _portable(getattr(self.paths, f.name), self.paths)
                            for f in dataclasses.fields(self.paths) if f.name not in ("root", "data_root")}
        return out


def _portable(path: Path, paths: Paths) -> str:
    for base, label in ((paths.data_root, "<data>"), (paths.root, "<repo>")):
        try:
            return f"{label}/{Path(path).relative_to(base)}"
        except ValueError:
            continue
    return Path(path).name


_SECTIONS = {"instance": InstanceConfig, "solver": SolverConfig, "outer": OuterConfig, "conic": ConicConfig}


_ROOTED = (("paths", "data_root"), ("instance", "origin_order"))


def _anchor(raw: dict[str, Any], base: Path, keys: tuple[tuple[str, str], ...] = _ROOTED) -> dict[str, Any]:
    """Make the path keys of one file (or of the overrides) absolute against ``base``."""
    for section, key in keys:
        part = raw.get(section)
        if not isinstance(part, dict):
            continue
        value = part.get(key)
        if isinstance(value, (str, Path)) and str(value).lower() != "none":
            part[key] = str(resolve_path(value, base))
    return raw


def _read_toml(path: Path, seen: tuple[Path, ...] = ()) -> tuple[dict[str, Any], Path]:
    """The merged settings of ``path`` and the files it inherits, and the root of the base file."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config inheritance cycle at {path}")
    raw = _anchor(tomllib.loads(path.read_text()), config_root(path))
    parent = raw.pop("inherit", None)
    if parent is None:
        return raw, config_root(path)
    base, root = _read_toml((path.parent / parent), seen + (path,))
    return _merge(base, raw), root


def _merge(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in top.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _coerce(cls: type, values: dict[str, Any]) -> Any:
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(names)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)} (known: {', '.join(names)})")
    kw = {}
    for key, value in values.items():
        if isinstance(value, list):
            value = tuple(value)
        if isinstance(value, str) and value.lower() == "none" and "None" in str(names[key].type):
            value = None
        if key in ("dest_extra",) and isinstance(value, str):
            value = tuple(t.strip() for t in value.split(",") if t.strip())
        kw[key] = value
    return cls(**kw)


def config_root(config_path: Path) -> Path:
    """The root of a config file: the parent of its directory when that is named ``configs``, else its directory."""
    config_path = Path(config_path).resolve()
    return config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent


def make_paths(root: Path, entries: dict[str, Any] | None = None, data_root: str | Path | None = None) -> Paths:
    """Input locations from the ``[paths]`` entries. The data root is ``data_root`` (a command-line value), else
    ``$HLDCAL_DATA`` (relative to the working directory), else ``entries['data_root']``, else ``<root>/data``;
    relative entries resolve against it."""
    entries = dict(entries or {})
    from_config = entries.pop("data_root", None)
    env = os.environ.get("HLDCAL_DATA")
    if data_root is None and env:
        data_root = resolve_path(env, Path.cwd())
    base = resolve_path(data_root or from_config or "data", root)
    resolved = {key: resolve_path(entries.pop(key, default), base) for key, default in _PATH_DEFAULTS.items()}
    if entries:
        raise ValueError(f"unknown [paths] keys: {sorted(entries)} (known: data_root, {', '.join(_PATH_DEFAULTS)})")
    return Paths(root=Path(root), data_root=base, **resolved)


def load_config(path: str | Path, **overrides: Any) -> RunConfig:
    """Load a TOML config. Overrides are ``section={"key": value}`` dicts or ``section__key=value`` pairs; relative
    paths among them resolve against the working directory."""
    path = Path(path)
    raw, root = _read_toml(path)
    top: dict[str, Any] = {}
    for key, value in overrides.items():
        if value is None:
            continue
        if "__" in key:
            section, name = key.split("__", 1)
            top.setdefault(section, {})[name] = value
        elif isinstance(value, dict):
            top[key] = _merge(top.get(key, {}), value)
        else:
            raise ValueError(f"override {key!r} must be a dict or use the section__key form")
    over_paths = top.get("paths", {})
    _anchor(top, Path.cwd(), _ROOTED + tuple(("paths", key) for key in over_paths))
    raw = _merge(raw, top)
    unknown = set(raw) - set(_SECTIONS) - {"paths"}
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    sections = {name: _coerce(cls, raw.get(name, {})) for name, cls in _SECTIONS.items()}
    order = sections["instance"].origin_order
    if order is not None:  # a default (no file sets it) resolves against the base config's root
        sections["instance"] = dataclasses.replace(sections["instance"], origin_order=str(resolve_path(order, root)))
    paths = make_paths(root, raw.get("paths"), data_root=over_paths.get("data_root"))
    return RunConfig(**sections, paths=paths, source=_portable(path.resolve(), paths))


def scales(theta_D: float, theta_M: float, lam: float) -> FloatArray:
    """Log-scale vector s = log(theta_D, theta_M, lambda)."""
    import numpy as np

    return np.log(np.array([theta_D, theta_M, lam], float))
