#!/usr/bin/env bash
# Rebuild the Leifer worm 1 ground truth at the true voxel size (0.25 um xy, 1.5 um z; leifer_units.py) instead of
# the Zimmer 0.3226 um copied into the NWB. Tracks are NOT rerun; only the click rules and the GT files change.
#
#   cd /lisc/data/scratch/neurobiology/zimmer/wbfm/code/barlow_track    # at a commit with leifer_units.py
#   sbatch --output=/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/leifer_click_assignment_025um/rebuild_%j.log \
#       barlow_track/scripts/project_reanalysis/leifer_click_assignment/rebuild_leifer_gt_units.sbatch
#
# In order:
#   0. back up every GT file this replaces to <name>.xy0p3226<ext> next to it (cp -n: a rerun never overwrites them);
#   1. strict StarDist status (variants/sd_strict*) and NeRVE status (variants/nerve_only*) rebuilt with
#      gt_tracks_from_clicks.py and the options in their 2026-11-04 provenance; only the scale differs
#      (their 1 um coincidence rule is in um);
#   2. the click pipeline (run_pipeline.sh) into $OUT; cohorts first without the projection-mixture fit, then the
#      fit, then cohorts and rules against the new fit (both assert their counts against it);
#   3. the paper status (variants/sd_paper_status.npz) installed from $OUT/gt, and the GT projects _strictgt
#      (gt_sd_strict.h5) and _papergt (gt_sd_paper.h5, the benchmark label leifer_stardist_paper) rewritten in
#      place with tracks_to_project.py --into_project.
# Afterwards (by hand, in the repo): render the supplement page locally (run_pipeline.sh supplement, with OUT set to
# $OUT), copy the $OUT tables listed by `run_pipeline.sh check` into docs/paper, commit,
# pull here, then rescore (leifer_full_points etc.; separate script).

#SBATCH --job-name=leifer_gt_units
#SBATCH --time=1-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8

set -euo pipefail
pwd; hostname; date
cd /lisc/data/scratch/neurobiology/zimmer/wbfm/code/barlow_track
# The shared filesystem marks every file executable; without this, provenance stamps every script "(script modified)"
export GIT_CONFIG_PARAMETERS="'core.filemode=false'"
git log --oneline -1
git status --short -- barlow_track | head -5
python -c "import wbfm, barlow_track; print('wbfm', wbfm.__file__); print('barlow_track', barlow_track.__file__)"
python -c "from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_ZXY_UM; print('Leifer voxel um (z, x, y):', LEIFER_ZXY_UM)"

B=/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions
SD=$B/wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist
NV=$B/wbfm_tracker_baseline/leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2_nervegt
NWB=$B/leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb
SV=$SD/3-tracking/manual_annotation/variants
NVV=$NV/3-tracking/manual_annotation/variants
STRICTGT=${SD}_strictgt
PAPERGT=${SD}_papergt
G=barlow_track/scripts/project_reanalysis/leifer_gt
S=barlow_track/scripts/project_reanalysis/leifer_click_assignment

export R=$B
export SCRATCH=$B/leifer_local_scratch          # copies of the local ~/.cache inputs (2026-12-11), plus fdnc ->
export OUT=$B/leifer_click_assignment_025um
export PY=$(command -v python)
export WORKERS=${SLURM_CPUS_PER_TASK:-8}
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_$USER MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_$USER
mkdir -p $OUT
[ -e $SCRATCH/fdnc ] || ln -s $B/fdnc_local_runs $SCRATCH/fdnc   # fDNC tracks at $SCRATCH/fdnc/leifer/

# 0. backups. If the job fails or is cancelled before the end, every backed-up file is restored, so the GT on disk
# is never a mix of the two voxel sizes (leifer_full_points.check_fates_match_strict also refuses mixed pairs).
BACKED=()
backup() {
  for f in "$@"; do
    b="${f%.*}.xy0p3226.${f##*.}"
    if [ ! -e "$f" ]; then echo "no file to back up: $f"; continue; fi
    if [ -e "$b" ]; then echo "backup exists: $b"; else cp -p "$f" "$b"; echo "backup $b"; fi
    BACKED+=("$f")
  done
}
restore() {
  echo "!! job failed or was cancelled: restoring the 0.3226 um GT files"
  for f in "${BACKED[@]}"; do cp -p "${f%.*}.xy0p3226.${f##*.}" "$f" && echo "restored $f"; done
}
DONE=0
trap '[ "$DONE" = 1 ] || restore' EXIT   # any exit before the end: errexit anywhere (incl. inside functions), scancel, timeout
backup $SV/sd_strict.h5 $SV/sd_strict_status.npz $SV/sd_strict_provenance.json \
       $SV/sd_paper_status.npz $SV/sd_paper_provenance.json \
       $NVV/nerve_only.h5 $NVV/nerve_only_status.npz $NVV/nerve_only_provenance.json \
       $STRICTGT/3-tracking/manual_annotation/gt_sd_strict.h5 $STRICTGT/3-tracking/manual_annotation/gt_sd_strict_provenance.json \
       $STRICTGT/3-tracking/postprocessing/combined_3d_tracks.h5 \
       $PAPERGT/3-tracking/manual_annotation/gt_sd_paper.h5 $PAPERGT/3-tracking/manual_annotation/gt_sd_paper_provenance.json \
       $PAPERGT/3-tracking/postprocessing/combined_3d_tracks.h5 \
       $STRICTGT/3-tracking/tracking_config.yaml $PAPERGT/3-tracking/tracking_config.yaml

# 1. strict and NeRVE statuses (voxel size: gt_tracks_from_clicks.py's default, LEIFER_ZXY_UM)
echo "== strict status $(date +%T)"
python $G/gt_tracks_from_clicks.py --project $SD/project_config.yaml --gt_nwb $NWB --rule mask --edge_um 0 \
    --coincide_um 1.0 --attach edge --out_name 3-tracking/manual_annotation/variants/sd_strict.h5 --write
echo "== NeRVE status $(date +%T)"
python $G/gt_tracks_from_clicks.py --project $NV/project_config.yaml --gt_nwb $NWB --rule segmentation_id \
    --max_label 1000 --coincide_um 1.0 --out_name 3-tracking/manual_annotation/variants/nerve_only.h5 --write

# 1b. click annotation jitter (rules stage noise model; um), same project/GT pairs as its 2026-11 run
echo "== click jitter $(date +%T)"
RS=$B/wbfm_tracker_baseline/leifer_resegment
python barlow_track/scripts/project_reanalysis/leifer_click_diagnostics/click_jitter.py --gt_nwb $NWB --out $OUT/click_jitter \
    --projects stardist_mask=$SD/project_config.yaml:$RS/Leifer_NeRVE_Worm1_reexport_A2_stardist_maskgt/3-tracking/manual_annotation/gt_tracks_from_clicks_mask.h5 \
               nerve=$NV/project_config.yaml:$NV/3-tracking/manual_annotation/gt_tracks_from_nerve_segmentation_id.h5
export JITTER=$OUT/click_jitter/summary.json

# 2. click pipeline. pairwise (Yu et al. protocol) needs the local fDNC repo and no voxel size: reuse its table.
cp docs/paper/leifer_published_protocol_check.csv $OUT/
run() { for s in "$@"; do echo "== $s $(date +%T)"; bash $S/run_pipeline.sh $s 2>&1 | tee $OUT/$s.log; done; }
export MIXTURE=          # empty: cohorts without the old fit
run surface audit spacing cohorts
run mixture
export MIXTURE=$OUT/leifer_projection_mixture.csv
# not supplement: the page needs lxml and Inkscape, which the cluster lacks; render it locally from $OUT afterwards
run cohorts methods thresholds diagnostics midpoints rules merge gt
bash $S/run_pipeline.sh check || echo "(check: differences from the committed docs/paper tables are expected)"

# 3. install the paper status and rewrite the GT projects in place
cp $OUT/gt/sd_paper_status.npz $SV/sd_paper_status.npz
cp $OUT/gt/sd_paper_provenance.json $SV/sd_paper_provenance.json
echo "== GT projects $(date +%T)"
python $G/tracks_to_project.py --source_project $SD/project_config.yaml --suffix _strictgt --tracks GT \
    --status $SV/sd_strict_status.npz --into_project $STRICTGT/project_config.yaml \
    --out_name 3-tracking/manual_annotation/gt_sd_strict.h5 --write
python $G/tracks_to_project.py --source_project $SD/project_config.yaml --suffix _papergt --tracks GT \
    --status $SV/sd_paper_status.npz --into_project $PAPERGT/project_config.yaml \
    --out_name 3-tracking/manual_annotation/gt_sd_paper.h5 --write

python - "$OUT" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1] + '/gt/sd_paper_provenance.json'))
print(json.dumps(p['summary'], indent=1))
EOF
DONE=1
date; echo "all done"
