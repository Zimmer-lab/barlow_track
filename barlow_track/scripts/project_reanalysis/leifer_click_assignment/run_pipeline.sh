#!/usr/bin/env bash
# Rebuild the Leifer click-assignment supplement and its tables from the raw inputs, in order.
# Run from the barlow_track repo root with the wbfm Python; outputs go to $OUT, never into docs/paper.
#
#   S=barlow_track/scripts/project_reanalysis/leifer_click_assignment
#   bash $S/run_pipeline.sh all        # every stage below, in order
#   bash $S/run_pipeline.sh <stage>    # one stage (its inputs must exist)
#   bash $S/run_pipeline.sh check      # compare $OUT with the committed docs/paper copies
#
# Stages and what each feeds:
#   surface     click_surface_errors.py   per-click distances to mask surfaces (trial 59 first-replicate track) -> audit
#   audit       click_midpoint_audit.py   geometry.csv.gz (click-dependent rival), review candidates,
#                                         image-peak examples -> cohorts, supplement, thresholds
#   spacing     shared_mask_spacing.py    nearest other click, shared StarDist masks -> cohorts, rules
#   cohorts     leifer_click_cohorts.py   per-click cohort fates and tracker scores per cohort
#                                         (docs/paper/leifer_click_cohort_{counts,scores}.csv)
#   mixture     leifer_projection_mixture.py   GMM of the projection (docs/paper/leifer_projection_mixture.csv)
#   methods     score_leifer_methods.py   NeRVE / fDNC / BarlowTrack after cutoffs (leifer_method_thresholds.csv)
#   thresholds  score_midpoint_thresholds.py   trial 59 first replicate by cutoff (leifer_midpoint_threshold_scores.csv)
#   diagnostics leifer_cutoff_diagnostics.py, leifer_merge_evidence.py, leifer_nerve_volume.py
#   pairwise    leifer_pairwise_check.py  Yu et al. pairwise metric, five templates (leifer_published_protocol_check.csv)
#   midpoints   plot_click_midpoints.py   audit pages for the reviewed cases (leifer_midpoint_audit.pdf)
#   rules       leifer_ambiguity_rules.py tracker-blind mirror rule and noise model (2026-11-30)
#   merge       leifer_merge_signatures.py   image signatures of merged NeRVE detections (2026-11-30)
#   supplement  leifer_supplement.py      the one-page supplement (leifer_supplement_page.pdf); needs cohorts, merge
#   gt          leifer_click_rules.py     the paper GT rules applied to every click: per-click fate table
#                                         (docs/paper/leifer_click_fates.csv.gz) and sd_paper_status.npz, written
#                                         to $OUT/gt. Installing it as the benchmark GT is a manual step (the
#                                         variants/ copy and the _papergt project; see leifer_click_rules.py)
#
# cohorts scores BarlowTrack trial 59 (five replicates) on StarDist (round_shared_v1/tracks_v2) and on the
# NeRVE masks ($SCRATCH/train/leifer_reseg/t59_nervegt/, made by eval_accuracy --mode trained on the
# _nervegt project; see the run_queue.sh beside those tracks).
#
# Manual input: docs/paper/leifer_reviewed_exclusions.csv (four image-reviewed clicks, decision column).
set -euo pipefail
R=${R:-/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions}
SCRATCH=${SCRATCH:-$HOME/.cache/barlow_scratch}
OUT=${OUT:-$SCRATCH/leifer_click_assignment}
FDNC=${FDNC:-/home/charles/Current_work/repos/fDNC_Neuron_ID}
PY=${PY:-/home/charles/anaconda3/envs/wbfm/bin/python}
S=barlow_track/scripts/project_reanalysis/leifer_click_assignment
SD=$R/wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist
NWB=$R/leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb
STATUS=$SD/3-tracking/manual_annotation/variants/sd_strict_status.npz
# Trial 59, FIRST replicate (tag trial59 = replicate 0; trial59r1 is the second). The Nov 25-26 notes call this
# track "replicate 1"; the committed docs/paper tables were made from it (checked 2026-11-30).
T59=$R/config_files/round_shared_v1/tracks_v2/round_shared_v1_trial59_leifer_stardist_strict.h5
PAPER=docs/paper
# The projection-mixture fit that cohorts and rules check their counts against. Empty: cohorts runs without it
# and rules skips the check (needed when the click geometry changes, e.g. the voxel size: run cohorts with
# MIXTURE=, then mixture, then cohorts and rules with MIXTURE=$OUT/leifer_projection_mixture.csv).
MIXTURE=${MIXTURE-$PAPER/leifer_projection_mixture.csv}
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-/tmp/numba_cache_$USER} MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl_$USER}
mkdir -p $OUT

surface()     { $PY $S/click_surface_errors.py --nwb $NWB --masks $SD/1-segmentation/masks.zarr --status $STATUS \
                  --tracks $T59 --out $OUT/surface_clicks.csv; }
audit()       { $PY $S/click_midpoint_audit.py --clicks $OUT/surface_clicks.csv --project $SD --nwb $NWB \
                  --out $OUT/audit --review-table $OUT/leifer_midpoint_review.csv; }
spacing()     { $PY $S/shared_mask_spacing.py --root $R --out $OUT/spacing.csv; }
cohorts()     { $PY $S/leifer_click_cohorts.py --root $R --scratch $SCRATCH --spacing $OUT/spacing.csv \
                  --geometry $OUT/audit/geometry.csv.gz --reviewed $PAPER/leifer_reviewed_exclusions.csv \
                  ${MIXTURE:+--mixture $MIXTURE} --out $OUT/cohorts; }
mixture()     { $PY $S/leifer_projection_mixture.py --clicks $OUT/cohorts/clicks.csv.gz --out $OUT/leifer_projection_mixture.csv; }
methods()     { $PY $S/score_leifer_methods.py --root $R --scratch $SCRATCH --geometry $OUT/audit/geometry.csv.gz \
                  --out $OUT/leifer_method_thresholds.csv; }
thresholds()  { $PY $S/score_midpoint_thresholds.py --audit $OUT/audit --status $STATUS \
                  --out $OUT/leifer_midpoint_threshold_scores.csv; }
diagnostics() { $PY $S/leifer_cutoff_diagnostics.py --root $R --clicks $OUT/cohorts/clicks.csv.gz --out $OUT/leifer_cutoff_diagnostics.csv
                $PY $S/leifer_merge_evidence.py --root $R --clicks $OUT/cohorts/clicks.csv.gz --out $OUT/leifer_merge_evidence.csv
                $PY $S/leifer_nerve_volume.py --root $R --clicks $OUT/cohorts/clicks.csv.gz --out $OUT/leifer_nerve_volume; }
pairwise()    { $PY $S/leifer_pairwise_check.py --fdnc $FDNC --out $OUT/leifer_published_protocol_check.csv; }
midpoints()   { $PY $S/plot_click_midpoints.py --audit $OUT/audit --masks $SD/1-segmentation/masks.zarr --nwb $NWB \
                  --pdf $OUT/leifer_midpoint_audit.pdf; }
supplement()  { $PY $S/leifer_supplement.py --revision-root $R --audit $OUT/audit --cohorts $OUT/cohorts \
                  --pairwise $OUT/leifer_published_protocol_check.csv --merge $OUT/merge --out $OUT/leifer_supplement_page.pdf; }
rules()       { $PY $S/leifer_ambiguity_rules.py --root $R --spacing $OUT/spacing.csv \
                  --jitter ${JITTER:-$SCRATCH/train/leifer_reseg/click_jitter/summary.json} \
                  ${MIXTURE:+--reference_mixture $MIXTURE} --out $OUT/rules; }
gt()          { mkdir -p $OUT/gt; $PY $S/leifer_click_rules.py --clicks $OUT/cohorts/clicks.csv.gz --base $STATUS \
                  --fates $OUT/gt/leifer_click_fates.csv.gz --out $OUT/gt/sd_paper_status.npz; }
merge()       { $PY $S/leifer_merge_signatures.py --root $R --clicks $OUT/rules/ambiguity_clicks.csv.gz \
                  --out $OUT/merge --workers ${WORKERS:-6}; }

# Committed tables that this pipeline must reproduce (generated copy -> committed copy).
check() {
  $PY - "$OUT" "$PAPER" <<'EOF'
import sys
from pathlib import Path
import pandas as pd
out, paper = map(Path, sys.argv[1:])
pairs = {'cohorts/counts.csv': 'leifer_click_cohort_counts.csv', 'cohorts/scores.csv': 'leifer_click_cohort_scores.csv',
         'leifer_projection_mixture.csv': 'leifer_projection_mixture.csv',
         'leifer_method_thresholds.csv': 'leifer_method_thresholds.csv',
         'leifer_midpoint_threshold_scores.csv': 'leifer_midpoint_threshold_scores.csv',
         'leifer_cutoff_diagnostics.csv': 'leifer_cutoff_diagnostics.csv',
         'leifer_merge_evidence.csv': 'leifer_merge_evidence.csv',
         'leifer_published_protocol_check.csv': 'leifer_published_protocol_check.csv',
         'leifer_midpoint_review.csv': 'leifer_midpoint_review.csv',
         'leifer_nerve_volume.csv.gz': 'leifer_nerve_volume.csv.gz',
         'gt/leifer_click_fates.csv.gz': 'leifer_click_fates.csv.gz'}
bad = 0
for new, old in pairs.items():
    if not (out / new).exists():
        print(f'MISSING  {new}'); bad += 1; continue
    a, b = pd.read_csv(out / new), pd.read_csv(paper / old)
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-6, check_dtype=False)
        print(f'same     {old}')
    except AssertionError as e:
        bad += 1
        print(f'DIFFERS  {old}: {str(e).splitlines()[0]}')
sys.exit(bad > 0)
EOF
}

stage=${1:?stage: all | surface | audit | spacing | cohorts | mixture | methods | thresholds | diagnostics | pairwise | midpoints | rules | merge | supplement | gt | check}
if [ "$stage" = all ]; then
  for s in surface audit spacing cohorts mixture methods thresholds diagnostics pairwise midpoints rules merge supplement gt; do
    echo "== $s $(date +%T)"; $s 2>&1 | tee $OUT/$s.log
  done
  check
else
  $stage
fi
