# Barlow tracklets on the wbfm benchmark

Run from the cluster's BarlowTrack checkout with the wbfm environment active. Deploy both reviewed changes
first. The launcher puts the sibling `wbfm` checkout on `PYTHONPATH`. Step 2a must support whole-frame
Barlow encoding (`dlc_for_wbfm@6b8d39c0` or later). The runner rejects the older crop-only API.

```bash
cd /lisc/data/scratch/neurobiology/zimmer/wbfm/code/barlow_track
D=barlow_track/scripts/scratch/wbfm_tracker_baseline
OUT=/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/barlow_tracklets
python "$D/run_wbfm_tracker.py" --barlow --dataset all --list
bash "$D/launch_barlow_tracklets.sh"
```

The last command submits the existing CPU dispatcher via `sbatch`. It submits one GPU job per unfinished
recording (13 on a clean run, 16 CPUs, 128 GB RAM and a 24 h limit each). Expect hours per recording.
The large UMAP fits, ten template passes and tracklet consolidation run on CPU, even with CUDA for 2a.
Queue time and full-video runtimes are unmeasured. Use `--minutes N` on the launcher to change the worker limit.
See `$OUT/dispatcher_<jobid>.log` and `$OUT/slurm/` for progress.

Repeat the launcher after a failure. The runner skips recorded labels, respects live jobs and resumes from
the first missing step marker. A completed 3b with no score gets the correction check and scoring only.
`--rerun` also rescores recorded labels, keeping completed steps. Use a fresh output root for changed
checkpoints or settings. Keep the two trackers in separate roots. The original SuperGlue mode remains the
default without `--barlow`.

## Fixed method

- Use the reference trial's final `resnet50.pth` and sibling `args.pickle`. Twelve labels use
  `round_shared_v1/trial_59/<label>` (replicate zero). For `leifer_stardist_paper`, the subdirectory is
  `leifer_stardist_strict` because both GT variants share detections and weights. Samuel 185 uses
  `round_sens_recipe_reps_samuel_185/trial_0`. No optimization or selection on the reference scores.
- Use the same project creation, centroid handling, template validity rule and 3b settings as SuperGlue.
  The copied training config comes from `alternative_project_defaults/barlow_tracklets` (minimum confidence
  0.01). Disable affine candidates as in `utils_multiproject_analysis` with `use_tracklets=True`.
  Use Sacred seed 42 for every tracking step and one Numba thread for UMAP.
- 2a uses metadata row order, truncated project crop centres, sliding windows and normalized floating-point
  keypoints. The saved crop depth is 16 for Flavell and 8 elsewhere, with 64 × 64 in-plane crops.
  Projection is off. The evaluator's `auto` stage uses the fused image and ViSNet descriptors here.
  The inputs come from wbfm detections. In particular NWB centroid handling can differ from direct NWB evaluation.
- Run 2b and `3a-track_time_independent` with wbfm's UMAP matching. The alternative Snakefile's
  `pipeline_alternate.3a-track_using_embedding` is a different tracker. After 3b, load the GUI's correction
  data with `ProjectData`, check assignments and follow a segmentation click back to an attached tracklet.
  The check opens no viewer and saves no edits.

## Table

After the jobs finish, run in the same shell

```bash
python "$D/run_wbfm_tracker.py" --barlow --dataset all --summary > "$OUT/summary.csv"
```

Each `tracks/barlow_tracklets_<label>.h5` contains `gt`, `pred_matched` and `pred_all` in mask-label
space. The summary uses the latest record per tag in `barlow_tracklets_results_v2.jsonl`, which also logs the
checkpoint, timings and correction check. It requires a record and track file for every requested label.
Use **paper_percent** in the comparison. It is 100 × accuracy for 12 labels and full points over kept
clicks for Leifer. The ordinary Leifer accuracy is a fraction over assigned clicks matched with `gt_valid`.
Other labels use `nandist`. Both methods use the reference HDF's exact GT table.

To get the same columns for SuperGlue, omit `--barlow` and request its available labels. The existing
SuperGlue v2 file lacked Samuel 185 at preflight. Leave that cell missing until its job completes.

## Comparison checks

The reference Leifer HDF in December 2026 matches the archived `sd_paper_status.xy0p3226.npz` exactly.
The runner pairs that matrix with `sd_strict_status.xy0p3226.npz` for full points. The live files were rebuilt
on December 14 at 0.25 µm. Use the same build for every method in a table. The code checks the full matrix,
axis labels and click-fate consistency and records the strict path. Rebuilding the table at 0.25 µm requires
updated reference tracks and matching click fates for both methods.

The wbfm changes also fix 2c dropping the last adjacent pair and 3b assigning empty intervals as tracklets.
Existing SuperGlue runs predate these fixes. For a comparison with identical 2c code, rerun SuperGlue in
a **fresh** root on the same pair of checkouts. The following is optional and submits another 13 jobs.

```bash
export PYTHONPATH="/lisc/data/scratch/neurobiology/zimmer/wbfm/code/wbfm:$PWD${PYTHONPATH:+:$PYTHONPATH}"
SG="${OUT%/*}/wbfm_tracker_final_pair"
mkdir -p "$SG"
BARLOW_DISPATCHER="$D/run_wbfm_tracker.py" sbatch --output="$SG/dispatcher_%j.log" \
    barlow_track/scripts/sbatch_dispatcher.sbatch --dataset all --out_root "$SG" --slurm
# After completion
python "$D/run_wbfm_tracker.py" --dataset all --out_root "$SG" --summary > "$SG/summary.csv"
```

For a read-only checkpoint and scoring check, set `CHECK_TRACKLET_WEIGHTS=1 BARLOW_STRICT_LOAD=1`
when running `barlow_track/tests/test_wbfm_tracklet_benchmark.py`. This adds two synthetic detections per
paper checkpoint and verifies the Leifer scorer against the existing SuperGlue track file.
