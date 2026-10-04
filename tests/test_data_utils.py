import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import REPO
from hldcal.cli import _overrides
from hldcal.config import load_config
from hldcal.data.network import Network, NetworkError, network_from_matsim, read_network, write_network
from hldcal.instance import build_instances, check_inputs
from hldcal.instance.attributes import destination_attributes
from hldcal.instance.origins import holdout_count, pinned_order, rank_origins, read_origin_order, split_origins


def _od(jobs: dict[int, list[int]]) -> pd.DataFrame:
    rows = [(h, 9000 + k, j) for h, js in jobs.items() for k, j in enumerate(js)]
    return pd.DataFrame(rows, columns=["h", "w", "jobs"])


def test_paper_config_loads():
    cfg = load_config(REPO / "configs" / "paper.toml")
    assert cfg.instance.dest_extra == ("logdist", "match20")
    assert cfg.solver.reseed_patience == 15 and cfg.outer.start == (1.0, 1.0, 1.0)
    assert cfg.paths.root == REPO
    smoke = load_config(REPO / "configs" / "smoke.toml", solver__max_iter=10)
    assert smoke.solver.max_iter == 10 and smoke.instance == cfg.instance
    with pytest.raises(ValueError):
        load_config(REPO / "configs" / "paper.toml", solver={"no_such_key": 1})


def test_inherited_config_keeps_the_paths_of_its_file(tmp_path, monkeypatch):
    monkeypatch.delenv("HLDCAL_DATA", raising=False)
    exp = tmp_path / "experiments"
    exp.mkdir()
    (exp / "my.toml").write_text(f'inherit = "{REPO / "configs" / "paper.toml"}"\n[outer]\nmax_outer = 3\n')
    cfg = load_config(exp / "my.toml")
    assert cfg.instance.origin_order == str(REPO / "configs" / "origin_order_la2019.txt")
    assert cfg.paths.root == REPO and cfg.paths.data_root == REPO / "data" and cfg.outer.max_outer == 3
    assert cfg.to_dict()["instance"]["origin_order"] == "<repo>/configs/origin_order_la2019.txt"
    assert cfg.to_dict()["source"] == "my.toml"
    (exp / "own.toml").write_text('inherit = "my.toml"\n[instance]\norigin_order = "order.txt"\n'
                                  '[paths]\ndata_root = "d"\n')
    own = load_config(exp / "own.toml")
    assert own.instance.origin_order == str(exp / "order.txt") and own.paths.data_root == exp / "d"
    assert own.paths.network == exp / "d" / "network"


def test_command_line_paths_follow_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("HLDCAL_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = load_config(REPO / "configs" / "paper.toml", **_overrides(
        ["paths.network=mynet", "instance.origin_order=o.txt", "paths.data_root=d"]))
    assert cfg.paths.network == tmp_path / "mynet" and cfg.instance.origin_order == str(tmp_path / "o.txt")
    assert cfg.paths.data_root == tmp_path / "d" and cfg.paths.od == tmp_path / "d" / "processed" / cfg.paths.od.name
    assert load_config(REPO / "configs" / "paper.toml", instance__origin_order="none").instance.origin_order is None


def test_data_root_order(tmp_path, monkeypatch):
    (tmp_path / "c.toml").write_text('[paths]\ndata_root = "from_config"\n')
    monkeypatch.delenv("HLDCAL_DATA", raising=False)
    assert load_config(tmp_path / "c.toml").paths.data_root == tmp_path / "from_config"
    monkeypatch.setenv("HLDCAL_DATA", str(tmp_path / "env"))
    assert load_config(tmp_path / "c.toml").paths.data_root == tmp_path / "env"
    cli = load_config(tmp_path / "c.toml", paths__data_root=str(tmp_path / "cli"))
    assert cli.paths.data_root == tmp_path / "cli"
    with pytest.raises(ValueError, match="known: data_root"):
        load_config(tmp_path / "c.toml", paths__netwrok="x")


def test_missing_inputs_are_named(tmp_path):
    cfg = load_config(REPO / "configs" / "paper.toml", paths__data_root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="docs/data.md") as info:
        check_inputs(cfg)
    assert "links.parquet" in str(info.value) and "detector_counts" not in str(info.value)
    with pytest.raises(FileNotFoundError, match="detector_counts.parquet"):
        check_inputs(cfg, counts=True)
    with pytest.raises(FileNotFoundError):
        build_instances(cfg, 10)


def test_network_crs_must_match(tmp_path):
    cfg = load_config(REPO / "configs" / "paper.toml", paths__data_root=str(tmp_path))
    for path in (cfg.paths.od, cfg.paths.sectors, cfg.paths.gazetteer, cfg.paths.acs_geography,
                 cfg.paths.acs_seq27 / "e1.txt", cfg.paths.acs_seq22 / "e1.txt"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    write_network(Network(links=_network().links, nodes=_network().nodes, crs="EPSG:3310"), cfg.paths.network)
    with pytest.raises(ValueError, match="set instance.crs"):
        check_inputs(cfg)
    with pytest.raises(ValueError, match="set instance.crs"):
        build_instances(cfg, 10)


def test_pinned_order_file_is_complete():
    order = read_origin_order(REPO / "configs" / "origin_order_la2019.txt")
    assert len(order) == len(set(order)) == 2494
    assert all(str(o).startswith("6037") for o in order)


def test_pinned_order_and_fallback(tmp_path):
    od = _od({11: [5, 5], 12: [10], 13: [10], 14: [3]})
    path = tmp_path / "order.txt"
    path.write_text("13\n12\n11\n14\n")
    assert rank_origins(od, order_file=path) == [13, 12, 11, 14]
    path.write_text("13\n12\n11\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ranked = rank_origins(od, order_file=path)
    assert caught and ranked == [11, 12, 13, 14]
    assert rank_origins(od.sample(frac=1.0, random_state=3)) == ranked
    with pytest.warns(UserWarning, match="not found"):
        assert pinned_order(od, tmp_path / "missing.txt") is None
    with pytest.warns(UserWarning, match="differs from the paper"):
        assert rank_origins(od, order_file=tmp_path / "missing.txt") == ranked


def test_holdout_count_uses_bankers_rounding():
    assert holdout_count(10, 0.1) == 4
    assert holdout_count(45, 0.1) == 4
    assert holdout_count(55, 0.1) == 6
    assert holdout_count(65, 0.1) == 6
    assert holdout_count(2250, 0.1) == 225


def test_split_is_reproducible():
    ranked = list(range(100, 160))
    a = split_origins(ranked, 20, 0.1, 21)
    b = split_origins(ranked, 20, 0.1, 21)
    assert a == b and len(a[0]) == 20 and len(a[1]) == 4
    assert set(a[0]) | set(a[1]) == set(ranked[:24]) and not set(a[0]) & set(a[1])
    assert split_origins(ranked, 20, 0.1, 22) != a


def test_destination_attributes():
    sectors = pd.DataFrame({"wac_C000": [10.0, 20.0], "rac_C000": [5.0, 0.0],
                            **{f"wac_CNS{k:02d}": [10.0 if k == 1 else 0.0, 20.0 if k == 2 else 0.0]
                               for k in range(1, 21)},
                            **{f"rac_CNS{k:02d}": [5.0 if k == 2 else 0.0, 0.0] for k in range(1, 21)}},
                           index=pd.Index([6037000100, 6037000200], name="tract"))
    f = destination_attributes("logdist,match20", sectors)
    assert f(6037000100, 6037000200, 0.1) == [np.log(0.25), 1.0]
    assert f(6037000100, 6037000100, 4.0)[1] == 0.0
    assert f(6037000100, 6037999999, 4.0) == [np.log(4.0), 0.0]
    assert destination_attributes("") is None
    with pytest.raises(ValueError):
        destination_attributes("hinge:5", sectors)


def _network() -> Network:
    links = pd.DataFrame({"link_id": ["a", "b", "c"], "from_node": ["1", "2", "3"], "to_node": ["2", "3", "1"],
                          "length_m": [100.0, 200.0, 300.0], "free_speed_mps": [10.0, 20.0, 15.0],
                          "capacity_vph": [1800.0, 900.0, 600.0], "modes": ["car", "car,pt", "pt"]})
    nodes = pd.DataFrame({"node_id": ["1", "2", "3"], "x": [0.0, 100.0, 200.0], "y": [0.0, 0.0, 50.0]})
    return Network(links=links, nodes=nodes, crs="EPSG:26945")


def test_network_round_trip_and_validation(tmp_path):
    net = _network()
    write_network(net, tmp_path / "net")
    back = read_network(tmp_path / "net")
    assert back.crs == "EPSG:26945" and back.links.equals(net.links) and back.nodes.equals(net.nodes)
    assert back.car_links()["link_id"].tolist() == ["a", "b"]
    bad = _network()
    bad.links.loc[0, "capacity_vph"] = 0.0
    with pytest.raises(NetworkError):
        write_network(bad, tmp_path / "bad")
    loop = _network()
    loop.links.loc[1, "to_node"] = "2"
    with pytest.raises(NetworkError):
        write_network(loop, tmp_path / "loop")


def test_matsim_conversion(tmp_path):
    xml = """<?xml version="1.0"?><network><attributes>
<attribute name="coordinateReferenceSystem" class="java.lang.String">EPSG:26945</attribute></attributes>
<nodes><node id="1" x="0" y="0"/><node id="2" x="100" y="0"/></nodes>
<links capperiod="02:00:00"><link id="a" from="1" to="2" length="100" freespeed="10" capacity="3600" modes="car,bus"/>
<link id="b" from="2" to="2" length="5" freespeed="10" capacity="100" modes="car"/>
<link id="c" from="2" to="1" length="100" freespeed="0" capacity="100" modes="car"/></links></network>"""
    path = tmp_path / "network.xml"
    path.write_text(xml)
    net = network_from_matsim(path)
    assert net.crs == "EPSG:26945"
    assert net.links["link_id"].tolist() == ["a"] and net.links.loc[0, "capacity_vph"] == 1800.0
    assert net.links.loc[0, "modes"] == "bus,car"
    import gzip

    gz = tmp_path / "network.xml.gz"
    gz.write_bytes(gzip.compress(xml.encode()))
    assert network_from_matsim(gz).links.equals(net.links)
