#!/usr/bin/env bash
# Release copies of the paper's NWB files (finalize_nwb_release.py): copy, patch the metadata, verify.
# CPU only. Reads the sources, writes only into OUT_DIR. Review the --dry_run output first.
#
#   OUT_DIR=/path/to/release WBFM=/path/to/wbfm_checkout_with_PR1184 sbatch finalize_nwb_release.sbatch --dry_run
#   OUT_DIR=/path/to/release WBFM=/path/to/wbfm_checkout_with_PR1184 sbatch finalize_nwb_release.sbatch
#   OUT_DIR=... WBFM=... sbatch finalize_nwb_release.sbatch --only samuel_153 samuel_137
#
# WBFM: a wbfm checkout with the corrected NWB reader (PR #1184); it goes first on PYTHONPATH, and the script refuses
# a wbfm without it. One job does the files one after the other (Leifer is ~38 GB + ~27 GB: copy, two sha256 passes,
# byte-identity hashing of source and copy, pynwb, nwbinspector and wbfm loads). Several jobs with disjoint --only
# lists may share OUT_DIR: each file has its own manifest, and release_manifest.json is rebuilt from them.
#
#SBATCH --job-name=nwb_release
#SBATCH --time=2-00:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --output=nwb_release_%j.log

set -euo pipefail
pwd; hostname; date

: "${OUT_DIR:?set OUT_DIR, the release directory}"
: "${WBFM:?set WBFM, a wbfm checkout with the corrected NWB reader (PR #1184)}"
CODE=${CODE:-/lisc/data/scratch/neurobiology/zimmer/wbfm/code/barlow_track}

export CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 HDF5_USE_FILE_LOCKING=FALSE
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID:-$$} MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_${SLURM_JOB_ID:-$$}
export PYTHONPATH=${WBFM}:${CODE}:${PYTHONPATH:-}

echo "barlow_track: $(git -C "$CODE" rev-parse HEAD)   wbfm: $(git -C "$WBFM" rev-parse HEAD 2>/dev/null || echo '?')"
cd "$CODE"
python barlow_track/scripts/paper_scripts/data_release/finalize_nwb_release.py --out_dir "$OUT_DIR" "$@"
date
