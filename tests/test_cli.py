import json

import numpy as np
import pytest

from conftest import REPO, paper_post
from hldcal.cli import _default_file, _iterate, _overrides, build_parser, main
from hldcal.config import SolverConfig, load_config

COMMANDS = [
    "prepare lodes --raw data/raw/lodes --out data/processed",
    "prepare network --matsim data/raw/network/network.xml.gz --out data/network",
    "prepare counts --pems s.csv --link-map m.csv --out data/counts",
    "build --config configs/paper.toml --origins 10",
    "calibrate --config configs/paper.toml --origins 100 --inner conic --conic-threads 184 --conic-fd-parallel "
    "--conic-fd-threads 61 --tag conic_100 --out results/calibrate/conic_100 --overwrite",
    "solve --config configs/paper.toml --origins 100 --method conic --scales 1 1 1 --threads 8 --out x.json",
    "mesh --origins 2250 --lane A --resume --out results/mesh",
    "post --origins 2250 --run results/calibrate/hld_2250 --ref 0 --sol last --dump-train --out results/post",
    "tables --calibrations results/calibrate --solves results/solve --post p.json --out results/tables",
]


@pytest.mark.parametrize("line", COMMANDS)
def test_documented_commands_parse(line):
    args = build_parser().parse_args(line.split())
    assert callable(args.func)


def test_set_overrides():
    over = _overrides(["solver.max_iter=100", "outer.start=[0.5, 1, 1]", "instance.crs=EPSG:3310"])
    assert over == {"solver__max_iter": 100, "outer__start": [0.5, 1, 1], "instance__crs": "EPSG:3310"}
    with pytest.raises(SystemExit):
        _overrides(["max_iter=100"])


def test_none_disables_an_optional_key():
    cfg = load_config(REPO / "configs" / "paper.toml", **_overrides(["solver.stop_flow=none", "solver.max_iter=7"]))
    assert cfg.solver.stop_flow is None and cfg.solver.max_iter == 7
    assert SolverConfig().stop_flow == 4e-3


def test_default_config_falls_back_to_the_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _default_file(None, "configs/paper.toml").name == "paper.toml"
    with pytest.raises(SystemExit):
        _default_file(str(tmp_path / "missing.toml"), "configs/paper.toml")


def test_missing_inputs_stop_before_building(tmp_path):
    with pytest.raises(SystemExit, match="docs/data.md") as info:
        main(["calibrate", "--origins", "10", "--set", f"paths.data_root={tmp_path}", "--out", str(tmp_path / "o")])
    assert "detector_counts.parquet" in str(info.value) and not (tmp_path / "o").exists()


def test_tables_command(tmp_path):
    (tmp_path / "post.json").write_text(json.dumps(paper_post()))
    assert main(["tables", "--post", str(tmp_path / "post.json"), "--out", str(tmp_path / "t")]) == 0
    assert (tmp_path / "t" / "table_parameters.tex").exists()
    assert json.loads((tmp_path / "t" / "numbers.json").read_text())["doubling_jobs_odds"] > 1.5


def test_iterates_ignore_stray_files(tmp_path):
    iterates = tmp_path / "iterates"
    iterates.mkdir()
    for name in ("it0.npz", "it1.npz", "it2.tmp.npz"):
        np.savez(iterates / name, z=np.zeros(1), s=np.zeros(3))
    assert _iterate(tmp_path, "last").name == "it1.npz" and _iterate(tmp_path, "0").name == "it0.npz"
