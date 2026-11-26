# bi-level-estimation-hld

Tenglong Hong and Youngseo Kim, University of California, Los Angeles

This repository holds the code for *Learning Behavioral Parameters of Network Equilibrium Models from Aggregate
Mobility Data*. The Python package `hldcal` estimates the behavioral scales `s = (θ_D, θ_M, λ)` of a combined
destination, mode and route choice model with congestion from commute flows (LEHD LODES), tract mode shares (ACS)
and freeway detector counts. The estimation is bi-level. Its inner level solves a convex equilibrium model in the
dual with the matrix-free Hierarchical Lagrangian Dual (HLD) method, and its outer level searches over the scales,
driven by implicit differentiation of the inner solution.

**Paper:** [arXiv:2610.35723](https://arxiv.org/abs/2610.35723)

## Reproducing the paper's tables and figures

Open [`notebooks/reproduce_paper.ipynb`](notebooks/reproduce_paper.ipynb). It rebuilds Table I, Table II, the
numbers quoted in the text and Figs. 2-4 from the stored results of the paper's runs in
[`notebooks/paper_results/`](notebooks/paper_results/README.md).
It needs no large data, runs in about a minute and shows the `hldcal` command behind each result.

```bash
pip install -e ".[figures]" jupyter
jupyter lab notebooks/reproduce_paper.ipynb
```

An optional section, off by default (`RUN_FROM_ITERATES = False`), recomputes the post-processing from the paper's
county iterates in `notebooks/paper_results/county` when the data below are available.

## Data

The public inputs (LEHD LODES, ACS, the Census Gazetteer and TIGER/Line) are downloaded by
`data/fetch_public_data.sh` and prepared by `hldcal prepare`. The road network (OpenStreetMap roads and GTFS
transit, as `links.parquet` and `nodes.parquet`) and the paper's detector-to-link map for Caltrans PeMS counts are
not distributed, and both are available from the authors on request. [docs/data.md](docs/data.md) gives the
sources, the file formats and how to build your own network and counts.

```bash
bash data/fetch_public_data.sh                         # about 170 MB into data/raw
hldcal prepare lodes  --raw data/raw/lodes --out data/processed
hldcal prepare tracts --tiger data/raw/tiger/tl_2020_06_tract.zip --out data/processed/la_tracts_2020.gpkg
```

[docs/reproduction.md](docs/reproduction.md) explains how to install the package and run the code on these data: a
10-origin quick start and every table and figure of the paper, with commands, expected values and run times.
[docs/method.md](docs/method.md) covers the method, the configuration and the outputs.

## Repository layout

```
src/hldcal/      the package
  data/          prepare and load LODES, ACS, Gazetteer, TIGER, the network and the counts
  instance/      route pools, origin split, estimation and validation instances
  hld/           HLD inner solver and implicit sensitivities
  outer/         ε-constraint outer search (calibrate)
  conic/         conic baseline (CVXPY + MOSEK)
  *.py           losses, post-processing, tables, loss mesh, timed solves, command line
notebooks/       reproduce_paper.ipynb and the stored results it reads (paper_results/)
figures/         make_figures.py for Figs. 2-4
configs/         paper.toml (the paper's settings), quickstart.toml, pinned origin order and others
data/            fetch_public_data.sh; the downloaded and prepared inputs go here (not committed)
docs/            data, reproduction and method notes
tests/           unit tests on synthetic instances and data-backed regression tests
```

## Citation

If you use this code, please cite the paper. [CITATION.cff](CITATION.cff) has the metadata.

```bibtex
@misc{hong2026learning,
  title         = {Learning Behavioral Parameters of Network Equilibrium Models from Aggregate Mobility Data},
  author        = {Hong, Tenglong and Kim, Youngseo},
  year          = {2026},
  eprint        = {2610.35723},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  url           = {https://arxiv.org/abs/2610.35723}
}
```

## License

MIT ([LICENSE](LICENSE)). The data keep their own terms: LODES, ACS, Gazetteer and TIGER/Line are public domain,
OpenStreetMap data is under the ODbL, and PeMS data is subject to the Caltrans terms of use.
