# Paired wbfm benchmark for Barlow and SuperGlue tracklets

Run both methods on all 13 recordings in separate fresh output roots using one fixed wbfm checkout.
The historical SuperGlue baseline predates the shared fixes. Its projects still supply some inputs.
Keep those projects and their segmentations intact.

## Deploy once

After the reviews merge, run these commands on the cluster. Enter the wbfm commit that includes
both `barlow-tracklets-check` and `wbfm-tracklet-dfs-fixes`, and the BarlowTrack commit that includes
`barlow-tracklets-benchmark`. Use a fresh directory on shared storage. Save its printed path for
resuming or summarizing in another shell.

```bash
set -e
read -r -p 'Merged wbfm commit SHA ' WBFM_SHA
read -r -p 'Merged BarlowTrack commit SHA ' BARLOW_SHA
code=$(mktemp -d /lisc/data/scratch/neurobiology/zimmer/wbfm/code/tracklets.XXXXXXXX)
echo "$code"
nice -n 15 git clone -c core.filemode=false --no-checkout https://github.com/Zimmer-lab/wbfm.git "$code/wbfm"
git -C "$code/wbfm" checkout --detach "$WBFM_SHA"
nice -n 15 git clone -c core.filemode=false --no-checkout https://github.com/Zimmer-lab/barlow_track.git "$code/barlow_track"
git -C "$code/barlow_track" checkout --detach "$BARLOW_SHA"
git -C "$code/wbfm" status --short; git -C "$code/barlow_track" status --short   # both must print nothing
```

`core.filemode=false`: the shared filesystem marks every file executable, which would otherwise show every file as
modified and make the tracker refuse the checkout as dirty.

Keep these sibling clones clean and at the same commits until both runs finish, including retries.

The launcher puts its sibling `wbfm` and its own checkout first on `PYTHONPATH` and sets
`BARLOW_DISPATCHER_ROOT` so dispatcher and workers start in this BarlowTrack checkout.

The `barlow-tracklets-check` branch supplies whole-frame 2a encoding using the public BarlowTrack
descriptor API. The `wbfm-tracklet-dfs-fixes` branch preserves the final adjacent pair in 2c and
removes empty assigned intervals from 3b for both trackers. This also fixes final-plane stitching
for 2D segmentation. The paper's StarDist 3D segmentation bypasses that code.

## Check and launch on the cluster

```bash
conda activate wbfm
cd "$code/barlow_track"
export PYTHONPATH="$code/wbfm:$PWD${PYTHONPATH:+:$PYTHONPATH}"
D=barlow_track/scripts/scratch/wbfm_tracker_baseline
R=/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions
SG="$R/wbfm_tracker_rerun"
python -c 'from barlow_track.scripts.scratch.wbfm_tracker_baseline import run_wbfm_tracker as r; print(r.check_tracking_checkouts()); r.check_wbfm_features(True)'
python "$D/run_wbfm_tracker.py" --barlow --dataset all --list
python "$D/run_wbfm_tracker.py" --dataset all --out_root "$SG" --list
bash "$D/launch_tracklets.sh" --barlow
bash "$D/launch_tracklets.sh" --superglue --out_root "$SG"
```

The last two commands submit one CPU dispatcher each. Add `--dry-run` to print the submission command
without creating directories or submitting. Expect 13 ready rows per method before the first launch.
Investigate any BLOCKED row. A Leifer GT error affects only that recording. The SuperGlue dispatcher
retains its legacy exit status for blocked rows. The paired summary requires all 26 scores.

Each worker gets one GPU, 16 CPUs, 128 GB RAM and a 24 h limit. Expect hours per recording plus queue time.
Full-video timings are unmeasured. Use the same `--minutes N` or `--cpus N` overrides for both methods.
Both launch modes fix Numba, OpenBLAS, MKL, OpenMP and NumExpr at one thread per process.
Every tracking step uses Sacred seed 42. Check `dispatcher_<jobid>.log` and `slurm/` in each output root.

Repeat the launch commands after failures. Live jobs and current results are skipped. The runner resumes
at the first missing step and repeats every downstream step. The workers check the imported wbfm's
final-pair and gap-splitting behavior before tracking. Barlow workers also check the 2a encoding API.
Before project setup for tracking and before each step, the worker checks the Git status of both
imported packages. Staged, modified or untracked files stop tracking and appear in the error message.
Score-only jobs skip both the checkout and feature checks.

Each successful step saves its tracking-time `wbfm_path`, `wbfm_commit` and `wbfm_dirty` in its
`.done` marker. Scoring reads these markers, including for previously completed steps on resume.
Records retain `wbfm_step_commits` and flag mixed revisions with `wbfm_mixed`. Older timestamp-only
markers leave the revision unknown. Those runs can still be scored. Use fresh roots for changed
checkpoints or settings.

## Fixed method

- Use the reference trial's final `resnet50.pth` and sibling `args.pickle`. Twelve labels use
  `round_shared_v1/trial_59/<label>` (replicate zero). For `leifer_stardist_paper`, the subdirectory is
  `leifer_stardist_strict` because both GT variants share detections and weights. Samuel 185 uses
  `round_sens_recipe_reps_samuel_185/trial_0`. No optimization or selection on the reference scores.
- Use the same project creation, centroid handling, template validity rule and 3b settings as SuperGlue.
  The copied training config comes from `alternative_project_defaults/barlow_tracklets` (minimum confidence
  0.01). Disable affine candidates as in `utils_multiproject_analysis` with `use_tracklets=True`.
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

After both dispatchers finish, run in the same cluster shell

```bash
python "$D/run_wbfm_tracker.py" --barlow --dataset all --summary > "$R/barlow_tracklets/summary.csv"
python "$D/run_wbfm_tracker.py" --out_root "$SG" --dataset all --summary > "$SG/summary.csv"
python "$D/run_wbfm_tracker.py" --barlow --dataset all --summary --superglue_root "$SG" > "$R/tracklets_paired.csv"
```

The paired table reports one row per recording and two percentage columns. It checks matching GT
fingerprints, matching rules, frame and GT counts, denominators, seeds and tracking-time wbfm commits.
It refuses mixed or unknown tracking revisions, including older records that identified only the
scoring checkout. Each output root also contains
`tracks/<method>_<label>.h5` with `gt`, `pred_matched` and `pred_all` in mask-label space. The individual
summaries use the latest valid records from `barlow_tracklets_results_v2.jsonl` and
`wbfm_tracker_results_v2.jsonl`. Those files include timing and provenance fields.

Use **paper_percent** in the comparison. It is 100 × accuracy for 12 labels and full points over kept
clicks for Leifer. The ordinary Leifer accuracy is a fraction over assigned clicks matched with `gt_valid`.
Other labels use `nandist` and the reference track HDF's exact `gt` table.

**Compare with replicate zero of BarlowTrack label propagation (`v2`) for each recording.**
Use the unsuffixed `round_shared_v1_trial59_<label>` results and `round_sens_recipe_reps_samuel_185_trial0_samuel_185`,
with the same GT build and Leifer full-points metric. For HDBSCAN use replicate zero of the same networks.
The paper averages five replicates for Zimmer 1128, Leifer, Flavell 03-31-01, 03-16-03 and 03-30-01,
and Samuel 153 and 185. Those means describe a different comparison. The other six recordings already
use a single network. The tracklet row always uses one checkpoint per recording.

## Leifer scoring and resumption

Both methods read the current 0.25 µm GT rebuilt on 2026-12-14. The runner reads the `_papergt` project's
`gt_sd_paper.h5` and verifies it against `sd_paper_status.npz`. For full points it matches all predicted
columns against `sd_strict_status.npz` with `gt_valid` and counts correct unique paper masks over all
kept clicks, including shared-mask and off-mask misses. It ignores the embedded reference GT and the
committed fate CSV. Paths containing `.xy0p3226`, including symlink targets, are rejected.

The JSONL stores the same content fingerprint `gt_sha` as `run_trials_on_all_ground_truth` and a
`status_sha` for the two status files. Missing or changed fingerprints invalidate the Leifer record,
including in `--summary`. For a missing or stale score, the runner rematches the saved `pred_all`
only if all five completion markers exist and the export is at least as recent as 3b. It replaces the
HDF atomically and appends the new score. A missing marker takes precedence over any HDF or current
record. If 3b finished more recently than the export, scoring reads the new 3b output. Explicit
`--score_only` refuses an incomplete project. Use the normal launcher to resume it.

## Local verification

- The second review run passed 75 BarlowTrack tests with the two wbfm branches combined, including
  the CPU checks below. Each method listed 13 ready recordings. The encoding branch alone failed
  the final-pair guard as expected. The first review also passed four tests on the wbfm encoding
  branch, 38 on the shared fixes branch and 12 focused tests on their combination.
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
  predictions. Full reruns of both methods and GPU operation still require cluster validation.

The default synthetic equivalence test uses three detections in shuffled name order. All three rows
matched exactly after alignment. To repeat the opt-in checks, set `SAMUEL_153_PROJECT` to a Samuel 153
project config with segmentation metadata and run from the BarlowTrack checkout with both packages importable

```bash
CUDA_VISIBLE_DEVICES="" CHECK_TRACKLET_WEIGHTS=1 BARLOW_STRICT_LOAD=1 \
  nice -n 15 python -m pytest barlow_track/tests/{test_wbfm_tracklet_benchmark,test_tracklet_equivalence}.py -q -s
```
