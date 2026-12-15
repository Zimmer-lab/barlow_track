#!/usr/bin/env bash
# Run on the cluster with the wbfm environment activated and both reviewed branches deployed.
set -euo pipefail
code=/lisc/data/scratch/neurobiology/zimmer/wbfm/code
out=/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/barlow_tracklets
cd "$code/barlow_track"
export PYTHONPATH="$code/wbfm:$code/barlow_track${PYTHONPATH:+:$PYTHONPATH}"
export BARLOW_DISPATCHER=barlow_track/scripts/scratch/wbfm_tracker_baseline/run_wbfm_tracker.py
export BARLOW_STRICT_LOAD=1
# UMAP uses numba, including parallel random updates without a fixed random_state.
export NUMBA_NUM_THREADS=1
mkdir -p "$out"
exec sbatch --job-name=barlow_tracklets_dispatch --output="$out/dispatcher_%j.log" \
    barlow_track/scripts/sbatch_dispatcher.sbatch --barlow --dataset all --out_root "$out" --slurm "$@"
