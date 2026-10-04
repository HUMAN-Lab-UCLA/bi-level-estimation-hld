#!/bin/bash
# One county HLD calibration on a Slurm cluster. Fill in the partition and account for your site, then:
#   sbatch scripts/slurm/calibrate.sbatch            (from the repository root)
#
#SBATCH --job-name=hldcal-2250
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=hldcal-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# Activate the environment that has hldcal installed, e.g.  source .venv/bin/activate
export OMP_NUM_THREADS=1                       # HLD runs on one core
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
# export HLDCAL_DATA=/path/to/data            # if the data are not in data/ of the repository

# An --out directory that already holds a run is refused; add --overwrite to replace that run.
srun hldcal calibrate --config configs/paper.toml --origins 2250 --tag hld_2250 --out results/calibrate/hld_2250

# Conic baseline (Linux, MOSEK license): request a large-memory node, e.g. --cpus-per-task=184 --mem=650G
# --time=24:00:00, and run
#   OMP_NUM_THREADS=8 srun hldcal calibrate --config configs/paper.toml --origins 100 --inner conic \
#     --conic-threads 184 --conic-fd-parallel --conic-fd-threads 61 --tag conic_100 --out results/calibrate/conic_100
# At 184 threads, a single conic solve needs about 150 GB at 100 origins and 450 GB for the county.
