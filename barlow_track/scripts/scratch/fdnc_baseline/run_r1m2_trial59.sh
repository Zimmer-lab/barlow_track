#!/bin/bash
# R1.M2: published fDNC on the 12 round_shared_v1 trial-59 benchmark recordings, CPU only, local.
# Protocol (unchanged from the Zimmer 1128 / Samuel 153 / Leifer runs): published model.bin, templates
# 10 + 4 evenly spread, one GT-free rescale to fDNC's reference-worm RMS, four axis conventions, the
# 5-template vote; the convention is picked afterwards by fDNC's mean match probability (fdnc_paired_table.py).
# Detections = the revision's: project source every segmented object; Flavell every NWB detection
# (--nwb_objects all, GT mapped to mask labels by centroid); Samuel the NWB GT objects (oracle).
# Outputs (this run wrote to ~/.cache on the analysis machine) were copied 2026-12-10 to
# /lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/fdnc_local_runs/ (whole ~/.cache/barlow_scratch/fdnc, incl. the reused leifer/ and top-level runs).
set -u
cd /home/charles/Current_work/repos/barlow_track
OUT=/home/charles/.cache/barlow_scratch/fdnc/r1m2_trial59
mkdir -p $OUT/logs
export CUDA_VISIBLE_DEVICES="" TQDM_DISABLE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export NUMBA_CACHE_DIR=/tmp/claude-1000/numba_fdnc MPLCONFIGDIR=/tmp/claude-1000/mpl_fdnc
export PYTHONPATH=/home/charles/Current_work/repos/fDNC_Neuron_ID:/home/charles/Current_work/repos/barlow_track
PY=/home/charles/anaconda3/envs/wbfm/bin/python
SC=barlow_track/scripts/scratch/fdnc_baseline/fdnc_track_and_score.py
COMMON="--orient default swap mirror swap_mirror --rescale ref --templates 10 --n_spread 4 --threads 4 --out_dir $OUT"
CACHE=/home/charles/.cache/barlow_scratch/fdnc

run() { local name=$1; shift; $PY -W ignore $SC --dataset $name "$@" $COMMON > $OUT/logs/$name.log 2>&1; echo "$name exit $?" >> $OUT/logs/exit_codes.txt; }

# rescored from cached tracks (checked against the loaded detections first)
run zimmer_1128 --source project --reuse_dir $CACHE &
run samuel --source nwb --nwb_objects gt --reuse_dir $CACHE &
run leifer_stardist_strict --source project --reuse_dir $CACHE/leifer --reuse_dataset leifer_stardist &
# new
for d in flavell flavell_2022031603 flavell_2022032402 flavell_2022033001 flavell_2022033002; do
  run $d --source nwb --nwb_objects all --nwb_gt_mapping centroid &
done
run zimmer_1123 --source project &
run zimmer_1210 --source project &
run samuel_137 --source nwb --nwb_objects gt &
# 184-004's NWB grid_spacing says 0.3 um xy; the revision uses 0.45 / 1.75 (make_per_recording_rounds._NWB_VOXEL_OVERRIDE_UM)
run samuel_184 --source nwb --nwb_objects gt --um_xy 0.45 --um_z 1.75 &
wait
echo all done

# --- rerun 2026-11-24 after adding the spread-template fallback (frame 1060 of Samuel 137 has no GT objects):
# run samuel_137 --source nwb --nwb_objects gt
