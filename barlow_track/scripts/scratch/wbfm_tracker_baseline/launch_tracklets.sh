#!/usr/bin/env bash
# Shared environment and Slurm settings for the two 13-recording rows.
set -euo pipefail
checkout=$(cd "$(dirname "$0")/../../../.." && pwd -P)
wbfm=$(dirname "$checkout")/wbfm
base=/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions
fail() { echo "$*" >&2; exit 2; }

case "${1:-}" in
    --barlow)    mode=(--barlow); name=barlow_tracklets; out="$base/barlow_tracklets" ;;
    --superglue) mode=(); name=wbfm_tracker_rerun; out= ;;
    *) fail "usage: $0 --barlow | --superglue --out_root PATH [--dry-run]" ;;
esac
shift
dry_run=false
options=()
while (($#)); do
    case "$1" in
        --out_root)
            [[ -z "$out" && -n "${2:-}" && "$2" == /* ]] || fail "Specify one absolute SuperGlue --out_root"
            out=$2
            shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        --minutes|--cpus)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || fail "$1 needs a positive integer"
            options+=("$1" "$2")
            shift 2 ;;
        --rerun) options+=("$1"); shift ;;
        *) fail "Unknown argument: $1" ;;
    esac
done
[[ -n "$out" ]] || fail "SuperGlue requires --out_root for a fresh rerun"
out=$(realpath -m -- "$out")
old=$(realpath -m -- "$base/wbfm_tracker_baseline")
barlow=$(realpath -m -- "$base/barlow_tracklets")
[[ "$out/" != "$old/"* ]] || fail "Refusing to run in the historical SuperGlue baseline"
if [[ "$name" == wbfm_tracker_rerun && "$out/" == "$barlow/"* ]]; then
    fail "SuperGlue needs a separate output root from Barlow"
fi

export BARLOW_DISPATCHER_ROOT="$checkout"
export PYTHONPATH="$wbfm:$checkout${PYTHONPATH:+:$PYTHONPATH}"
export BARLOW_DISPATCHER=barlow_track/scripts/scratch/wbfm_tracker_baseline/run_wbfm_tracker.py
export BARLOW_STRICT_LOAD=1
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
job=(sbatch --job-name="${name}_dispatch" --output="$out/dispatcher_%j.log"
     barlow_track/scripts/sbatch_dispatcher.sbatch "${mode[@]}" --dataset all --out_root "$out" --slurm "${options[@]}")
if "$dry_run"; then
    printf '%q ' "${job[@]}"
    printf '\n'
    exit 0
fi
[[ -f "$wbfm/wbfm/__init__.py" ]] || fail "Expected a wbfm checkout at $wbfm"
cd "$checkout"
mkdir -p "$out"
exec "${job[@]}"
