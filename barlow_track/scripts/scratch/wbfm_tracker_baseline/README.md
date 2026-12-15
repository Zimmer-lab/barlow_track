# Barlow tracklets on the wbfm benchmark

Run from the cluster's BarlowTrack checkout with the wbfm environment active. Deploy this benchmark
and **both wbfm branches together** in the sibling `wbfm` checkout on the cluster. The launcher puts
that checkout on `PYTHONPATH`.

- `barlow-tracklets-check` through `11da5e80` supplies whole-frame 2a encoding. It needs the public
  `barlow_track.utils.descriptors.trained_stage_embeddings` utility included here.
- `wbfm-tracklet-dfs-fixes` through `efb589f7` preserves the final adjacent pair in 2c and removes empty
  assigned intervals from 3b. The same chain builder also affects step 1 when stitching 2D masks along z.
  Keep the existing benchmark segmentations fixed. The benchmark starts tracking at 2a.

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
the first missing step marker. A completed 3b with no score gets scoring and the correction check only.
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
  `pipeline_alternate.3a-track_using_embedding` is a different tracker. After 3b, score first. Then load the
  GUI's correction data with `ProjectData`, check assignments and follow a segmentation click back to an
  attached tracklet. The check opens no viewer and saves no edits. A failure keeps the score and records
  the exception under `manual_correction.error`. Check `manual_correction.status` for `pass` or `failed`.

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
Other labels use `nandist` and the reference track HDF's exact `gt` table.

**Compare with replicate zero of BarlowTrack label propagation (`v2`) for each recording.**
Use the unsuffixed `round_shared_v1_trial59_<label>` results and `round_sens_recipe_reps_samuel_185_trial0_samuel_185`,
with the same GT build and Leifer full-points metric. For HDBSCAN use replicate zero of the same networks.
The paper averages five replicates for Zimmer 1128, Leifer, Flavell 03-31-01, 03-16-03 and 03-30-01,
and Samuel 153 and 185. Those means describe a different comparison. The other six recordings already
use a single network. The tracklet row always uses one checkpoint per recording.

To get the same columns for SuperGlue, omit `--barlow` and request its available labels. The existing
SuperGlue v2 file lacked Samuel 185 at preflight. Leave that cell missing until its job completes.

## Leifer scoring and resumption

Both methods read the current 0.25 µm GT rebuilt on 2026-12-14. The runner reads the `_papergt` project's
`gt_sd_paper.h5` and verifies it against `sd_paper_status.npz`. For full points it matches all predicted
columns against `sd_strict_status.npz` with `gt_valid` and counts correct unique paper masks over all
kept clicks, including shared-mask and off-mask misses. It ignores the embedded reference GT and the
committed fate CSV. Paths containing `.xy0p3226`, including symlink targets, are rejected.

The JSONL stores the same content fingerprint `gt_sha` as `run_trials_on_all_ground_truth` and a
`status_sha` for the two status files. Missing or changed fingerprints invalidate the Leifer record,
including in `--summary`. The next run automatically rematches the saved `pred_all` in the output root,
replaces the HDF atomically and appends a fresh score. No tracker job or `--rerun` is needed.
To update just the existing SuperGlue Leifer score on the cluster, run

```bash
python "$D/run_wbfm_tracker.py" --dataset leifer_stardist_paper --score_only
python "$D/run_wbfm_tracker.py" --dataset leifer_stardist_paper --summary
```

## Comparison checks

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

## Local verification

- The review run passed 60 selected BarlowTrack tests, four tests on the wbfm encoding branch and
  38 on the shared fixes branch. With the two wbfm branches combined, 12 focused tests passed,
  both Samuel projects reloaded and rescored successfully, and all 13 labels passed input preflight.
- All 13 paper checkpoints loaded strictly and produced finite descriptors for two synthetic detections.
  On Samuel 153 frame 0, the CPU 2a descriptors matched `eval_accuracy --mode trained` after aligning by
  raw detection index. Of 97 rows, 88 changed position during alignment. The maximum absolute difference
  across 512 features per row was 1.67 × 10⁻⁶ (test tolerances `rtol=atol=1e-5`).
- The five tracking steps ran on short Samuel 153 and 185 projects. After the shared fixes, replaying
  2c through 3b from the same 2a and 2b outputs produced 24 and 40 prediction rows respectively.
  The headless correction model loaded 101 assigned tracklets across 95 neurons on 153 and 87 across
  61 neurons on 185. All assigned tracklets had a mask lookup. Both example clicks resolved correctly.
- A copy of the saved SuperGlue Leifer predictions gave 32,861 correct out of 108,488 kept clicks
  (30.29%), equal to the supplement scorer on the December 14 cohorts. The paper GT had 104,548
  assigned clicks. Rescoring changed no prediction columns. These are checks on historical SuperGlue
  predictions. Full Barlow tracklet runs and GPU operation still require cluster validation.

To repeat the opt-in checks, set `SAMUEL_153_PROJECT` to a Samuel 153 project config with segmentation
metadata and run from the BarlowTrack checkout with both packages importable

```bash
CUDA_VISIBLE_DEVICES="" CHECK_TRACKLET_WEIGHTS=1 BARLOW_STRICT_LOAD=1 \
  nice -n 15 python -m pytest barlow_track/tests/{test_wbfm_tracklet_benchmark,test_tracklet_equivalence}.py -q -s
```
