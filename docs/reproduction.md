# Reproducing the paper

The fastest route to the paper's tables and figures is `notebooks/reproduce_paper.ipynb`. It rebuilds Table I,
Table II, the numbers quoted in the text and Figs. 2-4 from the stored results in `notebooks/paper_results/` (see
[its README](../notebooks/paper_results/README.md)) in about a minute, without the large data. This page lists the commands that
regenerate those results from the data, with the values to expect.

## Main results

On Los Angeles County (2,250 estimation origins, 1.23 million routes, 630,403 link states), the search moves from
`s_ref` to `s* = (0.35, 1, 0.037)`. The validation destination loss falls from 4.097 to 4.069, the mode loss from
4.448 to 4.118, and the flow loss stays at 1.785. The whole calibration takes 0.74 h. One cold HLD solve at
`s_ref` takes 7.5 min and 6.6 GB. The same inner problem as a conic program takes 3.2 h and 446 GB with MOSEK on
184 threads.

## Installation

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[figures,dev]"          # core, figures and tests
pip install jupyter                      # for the notebook
pip install -e ".[conic]"                # optional: the conic baseline (MOSEK 11.2.4 or newer, with a license)
```

HLD runs on one core; tested versions and thread settings are under [Software and threads](#software-and-threads).

## Quick start in detail

The quick start needs the prepared public data, a network and traffic counts in the data directory
([data.md](data.md)). A missing input stops `build`, `calibrate`, `solve`, `mesh` and `post` up front, with a list
of the missing files. Only `calibrate` and `mesh` require the counts. Run the commands from the repository root. A
10-origin instance runs on a laptop in a few minutes, and the times below are from an Apple-silicon laptop.

```bash
hldcal build     --config configs/quickstart.toml --origins 10                       # ~1 min (route pools, cached)
hldcal calibrate --config configs/quickstart.toml --origins 10 --out results/quick   # ~3 min, 4 outer steps
hldcal post      --config configs/quickstart.toml --origins 10 --run results/quick --out results/quick/post
hldcal tables    --post results/quick/post/post.json --out results/quick/tables
```

Every subcommand has `--help`. The quick-start config uses the paper's settings with the search started at
`(0.6, 0.9, 0.5)`. On an instance this small, the first step from `s_ref` is zero. The search takes four accepted
steps to `(0.659, 0.659, 0.061)`, using 9,344 oracle calls. `L_D` falls from 4.68729 to 4.68093, and `L_M` falls
from 2.684 to 2.018 at equal `L_f`. `results/quick` holds `run.log`, `run.json` and the accepted iterates. A
second `calibrate` into the same `--out` stops unless you pass `--overwrite`, which removes only `run.json`,
`run.log` and `iterates/`, so `results/quick/post` is kept. The same steps are available in Python
([method.md](method.md#python-interface)).

## Commands and expected values

`scripts/reproduce_paper.sh` runs everything below in order and skips calibrations that have already finished.
The conic steps run only with `RUN_CONIC=1`. Every command except `prepare` and `tables` takes `--config`, which
defaults to `configs/paper.toml`.

| Paper result | Command | Expected |
|---|---|---|
| Problem scale (data section) | `hldcal build --origins 2250` | estimation: 2,250 origins requested, of which 2,247 keep a workplace at the 5-commuter threshold (`train_origins`), 143,418 OD pairs, 1,233,892 routes, 630,403 link states (200,149 road links; the others are one walk, bicycle or transit connection per OD pair and mode), 1.71 million commuters; validation: 225 origins, 15,006 OD pairs, 129,006 routes, 184,630 commuters |
| Table I, HLD total time | `hldcal calibrate --origins N --out results/calibrate/hld_N`, N = 100, 200, 400, 2250 | 0.02, 0.03, 0.15, 0.74 h (`wall_seconds` in `run.json`) |
| Table I, HLD time per inner solve | same runs: the cold start solve at `s_ref` (`tolerances.start_solve_seconds` in `run.json`) | 0.07, 0.26, 0.78, 7.5 min |
| Table I, HLD memory per inner solve | `hldcal solve --origins N --method hld --out results/solve/hld_N.json` | 1.5, 1.9, 2.7, 6.6 GB on the paper's Linux server: `peak_rss_gib`, the peak RSS of the whole `hldcal solve` process (one cold solve at `s_ref`, instance build included) |
| Table I, conic time and memory per inner solve | `hldcal solve --origins N --method conic --threads 184 --out results/solve/conic_N.json` | 35, 61, 108, 194 min; 154, 159, 251, 446 GB. With `--threads 16`, the county solve needs 277 GB |
| Table I, conic total time | `hldcal calibrate --origins 100 --inner conic --conic-threads 184 --conic-fd-parallel --conic-fd-threads 61 --out results/calibrate/conic_100` | 8.1 h (17 cold solves). Larger sizes did not finish within 24 h (dashes) |
| Table I (assembled) | `hldcal tables --calibrations results/calibrate --solves results/solve --out results/tables` | `table_cost.csv`, `table_cost.tex` |
| Tolerances and s* | the county calibration above | ε_M = 4.4483, ε_f = 1.7849; s* = (0.3508, 1, 0.03688) on the paper's server (other platforms: see [Reproducibility](#determinism-and-caveats)) |
| Table II, exactly | `hldcal post --origins 2250 --run notebooks/paper_results/county --out results/post_paper`, then `hldcal tables --post results/post_paper/post.json --out results/tables_paper` | the values below, digit for digit: `notebooks/paper_results/county` holds the paper's own s_ref and s* iterates from the server |
| Table II, from your rerun | `hldcal post --origins 2250 --run results/calibrate/hld_2250 --out results/post`, then `hldcal tables --post results/post/post.json --out results/tables` | θ_D β_D: (−0.015, 0.688, −0.465, 5.036) → (−0.023, 0.641, −0.413, 4.438); θ_M β_M: (−2.100, −2.501, −3.792, −1.893, 0.618) → (−2.100, −2.508, −3.776, −1.863, −0.305); L_D 4.097 → 4.069, L_M 4.448 → 4.118, L_f 1.785 → 1.785, R² 0.609 → 0.624, CPC 0.785 → 0.804 |
| Numbers in the text | `results/tables/numbers.json` | doubling jobs ×1.6 odds; 20 km vs 10 km −40% odds; +0.1 sector match ×1.6; +1 h travel time −26%; mean commute 13.3 km observed, 15.2 km at s_ref, 13.3 km at s* (`mean_km_observed`, `mean_km_modeled_ref`, `mean_km_modeled`) |
| Fig. 2 (outer search) | `hldcal mesh --origins 2250 --lane L --out results/mesh` for L = A … L, then `python figures/make_figures.py --results results --only outer` | `outer_panels.pdf`; front V between 4.0676 and 4.0798 |
| Fig. 3 (maps) | `python figures/make_figures.py --results results --only maps` | `maps.pdf` |
| Fig. 4 (distributions) | `python figures/make_figures.py --results results --only distributions` | `profile_distance.pdf`; mean cumulative share of a tract's commuters at s* within 5.3 percentage points of the observed mean (`max_gap_pp_calibrated` = 5.25 in `figure_notes.json`) |

The table's rows run in the order shown. `post` needs the county calibration. The mesh lanes are seeded from it,
and each lane runs on its own (`--resume` continues an interrupted lane). Fig. 1 is a schematic and is not
produced by code. All figure PDFs embed TrueType fonts only, and `make_figures.py` fails if a Type 3 font appears.
`table_cost.tex` needs the LaTeX packages booktabs, multirow and threeparttable.

### Tracts and origins

The paper uses 2,475 of the county's 2,498 census tracts. The 2020 Gazetteer lists 2,498 LA County tracts. Of
these, 2,494 are home tracts in the LODES OD table, and `configs/origin_order_la2019.txt` ranks these 2,494. For
N = 2,250, the top N + round(0.1 N) = 2,475 tracts of the ranking are shuffled (seed 21) into 2,250 estimation and
225 validation origins. Three estimation origins have no workplace with 5 or more commuters, so 2,247 enter the
estimation instance.

## Hardware and run times

The runs behind Table I used one node with two 96-core AMD EPYC 9655 processors and 1.5 TB of memory, partly shared
with other jobs. The conic solves used 184 MOSEK threads, and MOSEK's memory grows with its thread count. HLD itself
runs on a laptop, and the county calibration needs about 7 GB. Building route pools takes about 3 s per origin on
one core, so about 2 h for the county the first time. They are cached in `data/cache/pools`. The twelve mesh lanes
take about 16 lane-hours in total. The conic baseline needs 150-450 GB per solve at 184 threads. Its cold solves
take 0.6-3.2 h each, so only the 100-origin conic calibration finished. `scripts/slurm/calibrate.sbatch` is a
generic Slurm example. MOSEK prints its factorization work (flops) per solve in its log. Pass
`--set conic.verbose=true` to see it.

## Software and threads

The core needs NumPy, SciPy, pandas, pyarrow, pyproj, openpyxl, CVXPY and Clarabel. Clarabel solves the outer step's
local model. The conic baseline (`pip install -e ".[conic]"`) needs MOSEK 11.2.4 or newer, since older releases overflow
at 200 or more origins, and a MOSEK license (free for academics). Forked conic solves need Linux, so on macOS the conic
solves run in-process.

Tested with Python 3.13.2, NumPy 2.5.1, SciPy 1.18.0, pandas 3.0.5, pyarrow 25.0.0, pyproj 3.7.2, CVXPY 1.9.2,
Clarabel 0.11.1, matplotlib 3.11.1 and geopandas 1.1.4. The paper's Linux runs used MOSEK 11.2.5.

HLD runs on one core. Its time goes to element-wise NumPy operations and sparse products, which do not
multithread, so more cores do not speed it up. Thread counts matter only for the conic baseline, set with
`--threads` (`hldcal solve`) or `--conic-threads` (`hldcal calibrate`).

## Determinism and caveats

- **Reproducibility.** On one platform, runs are deterministic. On the reference machine, the 10-origin
  regression test reproduces the stored start solve bit for bit, including the number of oracle calls. Another
  CPU or BLAS changes the L-BFGS-B trajectory, and each inner solve then stops at a different point inside the
  same stop rule. The outer search takes the same steps, but results agree to solver tolerance, not digit for
  digit. Rerun on an Apple-silicon laptop, the county calibration gives ε_M = 4.4504 and s* = (0.347, 1, 0.0369),
  and Table II entries move by up to about 0.01. To reproduce Table II exactly, post-process the paper's own
  iterates in `notebooks/paper_results/county`.
- **Origin split.** The paper's split needs `configs/origin_order_la2019.txt`. If the file is missing or does not
  hold exactly the home tracts of the data, a warning says so, origins are ranked by jobs instead (a different
  split), and `run.json` and `post.json` record `origin_order_pinned: false`.
- **Network CRS.** Every command that builds instances stops before building when `network.json` gives a CRS
  other than `instance.crs`.
- **Bootstrap SEs.** Paired-bootstrap standard errors come from one seeded random stream, consumed in call order.
- **Demand.** Total demand includes the jobs of OD pairs without a car path.
- **Timings.** They depend on load and thread counts. Memory is reported in GiB (the paper's "GB").
- **Mesh.** The paper's mesh was seeded from exploratory iterates and solved by an earlier corrector without
  re-seeding. A rerun therefore reproduces the outer-search figure within solver tolerance, not pixel for pixel.

## Tests

```bash
pytest                          # everything available; the synthetic unit tests alone take a few seconds
pytest -m "not data and not mosek"   # only the unit tests on synthetic instances (no data, no MOSEK)
pytest -m data                  # 10-origin regression against tests/reference/regression_10.json (~2 min)
pytest -m mosek                 # the conic baseline with MOSEK
```

Tests marked `data` or `mosek` skip themselves when the prepared data or a MOSEK license is missing. The unit tests
cover the oracle (log-sum-exp, gradients against finite differences, BPR and Beckmann identities) and inner solves
against the CVXPY formulation. They also cover implicit sensitivities against finite-difference re-solves and
against the conic forward differences, the filter and local step, short calibrations with the HLD and conic inner
solvers, post-processing, tables, figures, configuration, data utilities and the CLI. The data-backed tests need
the prepared data, a network and counts. Set `HLDCAL_POST=results/post_paper/post.json` (the post of `notebooks/paper_results/county`)
to also compare with the paper's Table II. The comparison is to three decimals, so the post of a rerun on another
platform can fail it (see [Reproducibility](#determinism-and-caveats)).
