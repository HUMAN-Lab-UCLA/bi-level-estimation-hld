#!/usr/bin/env bash
# Every result of the paper, in order. Run from anywhere; outputs go to results/.
# notebooks/reproduce_paper.ipynb rebuilds the tables and figures from the stored results in notebooks/paper_results/ without these runs.
#
# Needs the prepared public data, a network and traffic counts (docs/data.md). HLD steps run on one machine with
# about 8 GB of memory. The conic baseline steps need Linux, MOSEK >= 11.2.4 with a license and 150-450 GB of
# memory; they are skipped unless RUN_CONIC=1. HLD runs on one core; CONIC_THREADS sets the MOSEK threads.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

THREADS="${THREADS:-1}"
CONIC_THREADS="${CONIC_THREADS:-184}"
SIZES="${SIZES:-100 200 400 2250}"
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
CFG=configs/paper.toml

# A finished calibration (run.json with wall_seconds) is kept when the script is run again; an unfinished one is
# replaced (--overwrite), since a calibration cannot resume.
calibrate() {  # calibrate OUT [arguments of hldcal calibrate]
  local out=$1
  shift
  if grep -qs '"wall_seconds"' "$out/run.json"; then echo "have $out"; return; fi
  hldcal calibrate --config $CFG "$@" --out "$out" --overwrite
}

# Problem scale quoted in the data section (estimation and validation instances of the county run).
hldcal build --config $CFG --origins 2250

# Table I, HLD total time and HLD time per inner solve (the calibration's cold start solve at s_ref): one
# calibration per size from s_ref = (1, 1, 1). The county run (2250) also gives the tolerances, the solution s*, the
# Table II iterates and the search path of the outer-search figure.
for N in $SIZES; do
  calibrate "results/calibrate/hld_$N" --origins "$N" --tag "hld_$N"
done

# Table I, memory per inner solve: peak RSS of the hldcal solve process (one cold solve at s_ref, instance build
# included).
for N in $SIZES; do
  hldcal solve --config $CFG --origins "$N" --method hld --scales 1 1 1 --out "results/solve/hld_$N.json"
done

if [[ "${RUN_CONIC:-0}" == 1 ]]; then
  # Table I, conic columns (184 threads in the paper; MOSEK's memory grows with its thread count). hldcal solve runs
  # the cold solve in-process, so its peak RSS includes MOSEK. In the conic calibration, each cold solve runs in a
  # forked child on Linux and the three finite-difference solves run in parallel. Only the 100-origin calibration
  # finished in the paper (8.1 h); larger sizes did not within 24 h.
  for N in $SIZES; do
    hldcal solve --config $CFG --origins "$N" --method conic --scales 1 1 1 --threads "$CONIC_THREADS" \
      --out "results/solve/conic_$N.json"
  done
  OMP_NUM_THREADS=8 calibrate results/calibrate/conic_100 --origins 100 --inner conic \
    --conic-threads "$CONIC_THREADS" --conic-fd-parallel --conic-fd-threads $((CONIC_THREADS / 3)) --tag conic_100
fi

# Table II and the maps and distribution figures: score s_ref (iterate 0) and s* (final iterate) without re-solving.
hldcal post --config $CFG --origins 2250 --run results/calibrate/hld_2250 --ref 0 --sol last --out results/post

# Table I as CSV and LaTeX, Table II as LaTeX, plus the derived numbers quoted in the text.
hldcal tables --calibrations results/calibrate --solves results/solve --post results/post/post.json \
  --out results/tables

# Loss mesh behind the outer-search figure: 12 lanes, seeded from the county calibration (about 16 lane-hours;
# the lanes are independent and can run in parallel, and --resume continues an interrupted lane).
for L in A B C D E F G H I J K L; do
  hldcal mesh --config $CFG --origins 2250 --lanes configs/mesh_lanes.toml --lane "$L" --resume --out results/mesh
done

# Figures 2-4 (needs the figures extra and data/processed/la_tracts_2020.gpkg).
python figures/make_figures.py --results results --out results/figures
