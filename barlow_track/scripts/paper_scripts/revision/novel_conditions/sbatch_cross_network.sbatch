#!/usr/bin/env bash
# cross_network.py (TEST_PLAN T8) as one Slurm GPU job: the four trial 59 replicate networks track every re-tracked
# condition one after another, then the cross-network proxy. Resumable (finished replicates are skipped), so a rerun
# after a failure or timeout continues. Arguments go to cross_network.py:
#
#   OUT=/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/revision_analysis/novel_conditions
#   sbatch --output=$OUT/logs/cross_network_%j.log \
#       barlow_track/scripts/paper_scripts/revision/novel_conditions/sbatch_cross_network.sbatch [--conditions larval]

#SBATCH --job-name=novel_cross_network
#SBATCH --time=2-00:00:00
#SBATCH --mem=150G
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1

pwd; hostname; date
echo "cross_network job $SLURM_JOB_ID: $*"
cd /lisc/data/scratch/neurobiology/zimmer/wbfm/code/barlow_track || exit 1
git log --oneline -1
# numba / matplotlib need writable caches (umap / hdbscan imports fail otherwise)
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
python -u -m barlow_track.scripts.paper_scripts.revision.novel_conditions.cross_network "$@"
