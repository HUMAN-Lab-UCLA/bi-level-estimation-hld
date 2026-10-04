# Stored results of the paper

The results behind the paper's tables and figures, so that `notebooks/reproduce_paper.ipynb` can redraw them without
the data. The calibrations, timed solves and mesh ran on a Linux server (two 96-core AMD EPYC 9655 processors,
1.5 TB of memory) between 26 September and 2 October 2026, with the research code from which `hldcal` was taken and
the same model and settings; the 16-thread memory run used a 16-core node of the same cluster. Their records were
converted to the file formats of the `hldcal` commands below, keeping the fields the tables and figures read plus a
`source` note that names the original run. No number was changed. `post/` was written by `hldcal post` from
`county/` and is identical to the server's post-processing; `tracts/` comes from the public TIGER/Line files.

| Path | Content | Produced by (abbreviated; full commands in `docs/reproduction.md`) |
|---|---|---|
| `county/iterates/it0.npz`, `it9.npz` | county calibration: dual solution `z` and log scales `s` at s_ref and s* | `hldcal calibrate --origins 2250` |
| `county/run.json` | its tolerances, search history (`outer`, the path in Fig. 2), end point and wall time | same |
| `records/calibrations/hld_N/run.json` | Table I, HLD: total time and the cold start solve (N = 100, 200, 400, 2250) | `hldcal calibrate --origins N` |
| `records/calibrations/conic_N/run.json` | Table I, conic total time: finished at 100 origins; at 200, 400 and 2250 the run did not finish, so the record has no `final` and the table prints a dash | `hldcal calibrate --origins N --inner conic` |
| `records/solves/hld_N.json` | Table I, HLD memory: peak RSS (GiB) of a cold solve at s_ref, instance build included | `hldcal solve --origins N --method hld` |
| `records/solves/conic_N.json` | Table I, conic time and memory of a cold solve at s_ref with 184 MOSEK threads | `hldcal solve --origins N --method conic --threads 184` |
| `records/conic_2250_16threads.json` | the 277 GB in the text: peak memory of a county conic solve with 16 threads (memory only; the solve did not finish within its job limit) | `hldcal solve --origins 2250 --method conic --threads 16` |
| `post/` | `post.json`, `ref_test.parquet`, `sol_test.parquet`: Table II and the inputs of Figs. 3 and 4 | `hldcal post --origins 2250 --run notebooks/paper_results/county --out notebooks/paper_results/post` |
| `mesh/mesh_A.json` ... `mesh_L.json` | the loss mesh behind Fig. 2: 620 inner solves in 12 lanes; `meta.seed` gives the scales of the iterate that warm-started each lane | `hldcal mesh --origins 2250 --lane A` ... `L` |
| `tracts/la_tracts_2020.gpkg` | LA County tract polygons from the Census TIGER/Line 2020 files (public domain), for Fig. 3 | `hldcal prepare tracts` |

The same tables and figures from the command line:

```bash
hldcal tables --calibrations notebooks/paper_results/records/calibrations --solves notebooks/paper_results/records/solves \
  --post notebooks/paper_results/post/post.json --out results/tables_paper
python figures/make_figures.py --post notebooks/paper_results/post/post.json \
  --calibration notebooks/paper_results/county --mesh notebooks/paper_results/mesh \
  --tracts notebooks/paper_results/tracts/la_tracts_2020.gpkg --out results/figures_paper
```
