# Method, configuration and outputs

## Overview

The package `hldcal` estimates the behavioral scales of a combined destination, mode and route choice model with
congestion from aggregate data. The data are commute flows between census tracts (LEHD LODES), tract mode shares
(ACS) and freeway detector counts. Estimation is a bi-level program.

- **Inner level.** For fixed scales `s = (θ_D, θ_M, λ)`, a convex entropy-maximizing equilibrium model matches the
  observed destination and mode moments under BPR congestion. Its solution is a nested logit model whose taste
  coefficients are the multipliers of the moment constraints. **HLD** (Hierarchical Lagrangian Dual) solves it in
  the dual, matrix-free, and never forms a Hessian or KKT matrix.
- **Outer level.** An ε-constraint search over `s` minimizes the destination loss on validation origins, keeping
  the mode and flow losses no worse than at the reference `s_ref = (1, 1, 1)`. It is driven by implicit
  differentiation of the inner solution.

## Package layout

```
src/hldcal/
  data/        prepare and load LODES, ACS, Gazetteer, TIGER, the network and the traffic counts
  instance/    route pools, origin ranking and split, assembly of the estimation and validation instances
  hld/         HLD: oracle (hierarchical loading), inner problem, L-BFGS-B corrector, implicit sensitivities
  losses.py    validation destination loss L_D, mode loss L_M, flow loss L_f, R², CPC, paired bootstrap
  outer/       local convex model, filter, ε-constraint search (calibrate)
  conic/       baseline: the inner problem as a conic program with exponential and power cones (CVXPY + MOSEK)
  benchmark.py single timed inner solves (Table I)
  mesh.py      the loss mesh behind the outer-search figure
  post.py      post-processing of stored iterates; pair-level dumps for the figures
  tables.py    Table I as CSV and LaTeX, Table II as LaTeX
  cli.py       the hldcal command line
```

## Method notes

**HLD oracle.** The dual variables are the taste coefficients `β` (one per moment) and an excess price `ξ ≥ 0`
(the paper's excess cost) on each congestible link. Link prices are `λ t0 + ξ`. One backward pass computes
logsums over routes, nested modes and destinations. One forward pass then returns the choice probabilities, the
moment residuals (the gradient in `β`) and the link flows. The congestion block adds the convex conjugate of the
Beckmann function, whose gradient is the inverse BPR flow. Memory is linear in the routes and links.

**HLD corrector** (`[solver]`). L-BFGS-B runs on the reduced dual with a diagonal rescaling. Central differences
give the curvature on the taste block, and the BPR curvature at the current price gives it on each `ξ`. A solve
stops when the moment residual is below `stop_moment` and the 0.9999 quantile of the flow residual is below
`stop_flow`. If the flow residual makes no 2% gain for `reseed_patience` oracle calls, the solver restarts from
the current point with the rescaling recomputed (re-seeding). Stalls return the best point and restart up to
`stall_restarts` times. A solve is recorded as converged only when the stop rule (or L-BFGS-B's own test) is met.

**Outer search** (`[outer]`). At an accepted point, the sensitivities `dz/ds` solve the linearized equilibrium
conditions with matrix-free GMRES on the active set (taste block plus links with `ξ > 0`). A local convex model of
`L_D`, with linearized `L_M` and `L_f` constraints, is solved with Clarabel inside an ∞-norm trust region and the box
`θ_min ≤ θ_D ≤ θ_M ≤ 1`, `λ_min ≤ λ ≤ λ_max`. The predicted point `z + U d` warm-starts the corrector. The loss
gradients of the local model and the Jacobian products inside GMRES are central differences. A filter with a
sufficient-decrease test accepts or rejects the trial. Once feasible, the search stays feasible. It stops when the
predicted decrease is below one paired-bootstrap standard error of the validation loss at full radius. It also stops
when the step or the trust region becomes negligible, or after `max_outer` steps. A start outside the box stops
`calibrate` before any solve.

**Choice sets and links.** An origin's choice set holds the other tracts that receive at least `min_flow` of its
LODES commuters. Within-tract commutes are dropped. Drive-alone and carpool routes load the same road links, so
each road link has one congestible state whose BPR latency depends on their summed flow.

**Destination attributes** (`instance.dest_extra`). The destination design is distance (km), log jobs `ln A_j`,
log distance and the sector match. `A_j` is the number of commuters arriving at workplace tract `j` in the LODES
OD table (county residents, from other tracts), and the code computes `ln max(A_j, 1)`. The sector match sums,
over the 20 NAICS sectors, the home tract's share of resident workers (RAC) times the workplace tract's share of
jobs (WAC).

**Losses.** `L_D` is the destination log loss on the validation origins. `L_M` is the mean absolute error of tract
mode shares against ACS in percentage points, averaged over the five modes. `L_f`, the flow loss, is the log RMSE
of modeled link flows against detector counts, with a free intercept. As in the paper's runs, `L_D`, `L_M`, R²
and CPC evaluate the validation origins with the estimated coefficients and routes weighted by path size alone,
without the route-level travel time `−λ g`. The estimation side prices every route at `λ (t0 + excess)`, so in the
fitted model a mode's time sensitivity is `θ_M (β_time − λ)`. Evaluated this way, the validation origins see
`θ_M β_time` alone, which matters when `λ` is large (at `s_ref`, `λ = 1`). `L_f` is computed on the estimation
instance, because a detector counts every vehicle on its link, over the detectors matched to links of that
instance (1,567 of the 1,593 in the paper's detector map at county scale, 3.4 links each).

**Conic baseline** (`[conic]`, `hldcal.conic`). The same inner problem is written in CVXPY as a conic program with
exponential and power cones. Its moment duals are the taste coefficients. MOSEK solves it in dual form from a cold
start. Sensitivities come from forward differences in `log s`. With `--conic-fd-parallel`, the three difference
solves run in forked processes, each with `--conic-fd-threads` MOSEK threads (default
`max(1, (threads or CPU count) // 3)`). Isolation `auto` forks on Linux and runs in-process elsewhere.

## Python interface

The pieces behind the command line are available in Python:

```python
from hldcal import HLDSolver, InnerProblem, LossEvaluator, build_instances, load_config, scales

cfg = load_config("configs/paper.toml")
pair = build_instances(cfg, origins=10)                       # estimation + validation instances
problem = InnerProblem(pair.train, lambda0=cfg.instance.lambda0)
sol = HLDSolver(problem, cfg.solver).solve(scales(1, 1, 1))   # one inner solve at s_ref
losses = LossEvaluator(problem, pair.test, pair.acs_shares, pair.counts).losses(sol.z, scales(1, 1, 1))
print(sol.beta_d, sol.beta_m, losses)                         # L_D 4.72809, L_M 4.97192, L_f 1.85292
```

## Configuration

`configs/paper.toml` holds the final settings in four sections: `[instance]`, `[solver]`, `[outer]` and
`[conic]`. An optional `[paths]` section moves inputs (keys in [data.md](data.md)). A config can inherit another
(`inherit = "paper.toml"`, relative to the file's directory). Override any key on the command line with
`--set section.key=value`, for example `--set outer.max_outer=5` or `--set "outer.start=[0.5, 1, 1]"`. The value
`none` clears an optional key. Pass the number of estimation origins with `--origins`.

**Paths.** The root of a config file is the parent of its directory when that directory is named `configs`, else
its directory. `paths.data_root` and `instance.origin_order` resolve against the root of the file that sets them.
Keys that no file sets take their defaults against the root of the base config (the one that inherits nothing).
So a config kept anywhere that inherits `configs/paper.toml` keeps the paper's origin order and data directory.
The data root is `--set paths.data_root`, else `$HLDCAL_DATA`, else `paths.data_root` from the config, else `data/`
under the base config's root. The other `[paths]` entries are relative to it. Paths on the command line, `--set`
values included, and a relative `$HLDCAL_DATA` resolve against the working directory.

| Key | Meaning | Paper |
|---|---|---|
| `instance.min_flow` | a workplace enters an origin's choice set with at least this many LODES commuters | 5 |
| `instance.holdout_fraction`, `split_seed` | validation origins `max(4, round(0.1 N))`, seeded shuffle | 0.1, 21 |
| `instance.capacity_hours` | hours of demand loaded on hourly capacities | 4 |
| `instance.dest_extra` | extra destination attributes besides distance and log jobs | `logdist`, `match20` |
| `solver.stop_flow`, `stop_moment` | convergence of an inner solve | 4e-3, 1e-4 |
| `solver.reseed_patience`, `stall_patience`, `stall_restarts` | re-seeding and stall rules | 15, 400, 3 |
| `outer.start`, `eps_from_start` | `s_ref` and tolerances taken from it | (1, 1, 1), true |
| `outer.theta_min`, `lam_max` | box of the scales | 0.02, 10 |
| `outer.delta0`, `delta_max` | trust region in `log s` | 0.3, 0.6 |
| `outer.stay_feasible`, `feasible_tol` | reject steps that leave the feasible set | true, 5e-4 |
| `outer.resolution_factor`, `bootstrap_draws` | stopping rule against the paired-bootstrap SE | 1.0, 2000 |
| `conic.pfeas`, `dfeas`, `rel_gap`, `mu_red`, `solve_form` | MOSEK tolerances | 1e-5, 1e-7, 1e-4, 1e-8, dual |

## Outputs

Scales in output files are on the natural scale, `theta = [θ_D, θ_M, λ]`. Iterates store the log scales `s`.

```
results/calibrate/hld_N/  (the --out directory) run.log, run.json (run: command, config and its source file,
                          versions; instance: problem size and origin_order_pinned; tolerances; outer: history
                          with each trial's inner solve; final; wall_seconds), iterates/it<k>.npz (z, s of
                          accepted iterates; it0 is outer.start, s_ref in the paper config)
results/solve/hld_N.json  one timed solve: solve_seconds, peak_rss_gib (process peak RSS, instance build
                          included), peak_rss_gib_before_solve, status, coefficients, instance size
results/mesh/mesh_<L>.json  mesh rows: theta_D, theta_M, lam, losses, oracle calls, residuals
results/post/             post.json (instance size and origin_order_pinned; detectors counted,
                          detectors_matched to links of the estimation instance and links_per_detector;
                          tolerances; at s_ref and s*: coefficients,
                          losses, held_out and in_sample metrics, mean commute),
                          <point>_test.parquet (one row per validation OD pair: observed and modeled shares,
                          distance, log jobs, mode shares), <point>_train.parquet (the estimation pairs, with
                          --dump-train)
results/tables/           table_cost.{csv,tex} (the CSV adds solve_min_hld_mean, the mean over all solves of a
                          calibration), table_parameters.tex, numbers.json
results/figures/          maps, profile_distance, outer_panels (.pdf, .png), figure_notes.json
```

`in_sample` and the `_train` dumps are a diagnostic. They evaluate the estimation origins the same way as the
validation origins (fixed coefficients, no link prices), not the fitted equilibrium. Without traffic counts,
`hldcal post` warns and writes no losses (`L_D`, `L_M`, `L_f`), so Table II cannot be made from its post.json.
