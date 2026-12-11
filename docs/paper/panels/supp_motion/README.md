# Neuron motion in the benchmark recordings

[Assembled figure](assembled.pdf) · [Editable Inkscape SVG](assembled.svg) · [PNG preview](assembled.png) · [Per-recording numbers](numbers.csv)

## Panels and data

| Panel | Size (mm) | What is measured |
|---|---:|---|
| a | 112 × 80 | Displacement of each reference neuron present in two consecutive volumes. The box spans the IQR, the line marks the median, and whiskers end at the most extreme observations within 1.5 IQR of the box. The companion axis shows the median and the observed minimum and maximum. To include stationary neurons, the axis is linear from 0 to 1 xy voxel and logarithmic above 1. |
| b | 60 × 80 | The same observations and boxes in units of each recording’s median detection nearest-neighbour distance (NN). The dashed line marks one NN. |
| c | 174 × 76 | Median displacement before and after a similarity fit between paired configurations. Each line is a recording, labelled at 60 s. Axis limits are shared across laboratories within each row. T1 samples 300 distinct starting volumes per lag and recording (seed 0), keeps pairs with at least 10 common reference neurons, and pools the resulting neuron displacements to calculate each median. |
| d | 174 × 49 | Percentage of GT annotations assigned correctly in the remaining volumes minus the percentage in the most unusual 10% of volumes. Each point is a recording. The dashed line is the median across recordings. |

Labs are ordered by volume rate. Flavell’s reference comes from its published tracker. The other three labs have manual reference identities. Coordinates are in the acquisition frame. T1 multiplies z by the z / xy voxel-size ratio, 1.0 (Flavell), 4.615 (Zimmer), 6.0 (Leifer: 1.5 / 0.25 µm; the network itself still uses 4.65 = 1.5 / 0.3226) or 3.889 (Samuel), before computing Euclidean distances. An xy voxel is not the same physical length in every lab (Leifer 0.25 µm, Zimmer 0.325 µm). The NN unit is the pooled median within-volume nearest-neighbour distance of **all segmented detections**, sampled every tenth volume with `gt_positions.detection_nn`. This includes the unannotated detections in Zimmer and Leifer.

Panel c uses the nearest integer lag available at each rate, as in T1. The “1 s” points use 2, 4, 6 and 10 volumes for Flavell, Zimmer, Leifer and Samuel, respectively. A least-squares similarity fit removes the common translation, rotation and uniform scaling of the shared neurons in each pair. The residual measures changes in relative positions as well as any localisation error. Panels a–b use all consecutive observations. The first point in c uses T1’s sampled pairs.

For d, the unusualness score (`d_novel`) of a volume is its smallest median residual across 50 evenly spaced reference volumes, excluding references fewer than five volumes away. Deciles are calculated within a recording on volumes with both a finite score and accuracy. Within each group, accuracy is the number of correctly assigned GT annotations divided by the number of GT annotations, pooled over its volumes. All networks for a recording score the same annotations. We average their pooled accuracies. A positive drop means the most unusual volumes score lower. Six recordings used to select the recipe have one network each. Seven recordings not used to select the recipe have five networks each. Samuel 185 was the only recording never used during recipe development.

### Inputs and denominators

All cluster paths below are under `/lisc/data/scratch/neurobiology/zimmer/fieseler`. Eleven recordings reuse the original T1 geometry and decile assignments from `barlow_track_revisions/revision_analysis/t1_{dataset_table,deciles,decile_summary}.tsv` and coordinates and detection spacings from its `cache/`. Only paper-label Leifer and Samuel 185 have new T1 rows. Their frame, decile, segment, neuron and cache outputs are in the scratch `t1/` directory in the command below. The figure reads both sets by label. For panel d the plotting script combines the corresponding `t1_frames_<lab>.tsv` with integer counts from the same networks’ saved tracks. For every run except Leifer it checks the full-recording annotation total and accuracy against its exact tag in `exp_results_v2.jsonl`. For Leifer it checks the correct and kept click totals in `docs/paper/leifer_full_points.csv` instead (the JSONL record and the GT embedded in the track file belong to the evaluation run's GT and would agree with each other even when stale). It reproduces the T1 per-volume scores, decile sizes and equal-volume group means for all 13 recordings.

- **Leifer worm 1.** The `round_shared_v1/exp_results_v2.jsonl` record names the project `barlow_track_revisions/wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist/project_config.yaml` and GT directory with suffix `_papergt`. Geometry uses that GT’s `3-tracking/manual_annotation/gt_sd_paper.h5` (104,235 finite positions, 79 identities). These are positions of the detections assigned by the paper click rules. Both Leifer GT variants use the same StarDist segmentation, but the strict variant's all-detection NN cache was computed with z scale 4.65 and cannot be reused; `gt_positions` rebuilds any cache whose z scale or GT file differs. The counts and accuracies in this bullet and the Leifer table rows below predate the 2026-12-11 voxel-size fix (GT built at 0.3226 µm xy) and change when the figure is regenerated. Accuracy uses `barlow_track_revisions/config_files/round_shared_v1/tracks_v2/round_shared_v1_trial59{,r1,r2,r3,r4}_leifer_stardist_paper.h5`. For each run, the full-points scorer matches `pred_all` once with `gt_valid` on the strict pre-screen reference. It then scores the paper click fates in each volume. The denominator is all **108,392 kept clicks**, including 2,305 off-mask and 1,852 shared-mask misses. Per-frame numerators and denominators sum to the committed full-points totals on each of the five runs. The pooled-click five-network mean is 92.16%. The assigned-click benchmark score is 96.23% on 104,235 clicks.
- **Samuel 185.** The GT in `barlow_track_revisions/config_files/round_sens_recipe_reps_samuel_185/exp_results_v2.jsonl` is `barlow_track_paper/samuel_data/185-005.nwb`. Geometry reads the xyz spatial series in `processing/CalciumActivity/NeuronCentroids`. Detection NN uses the existing mask-centroid metadata in the corresponding training project, `barlow_track_revisions/wbfm_tracker_baseline/samuel_185/185-005/`. The five trained label-propagation v2 files are `barlow_track_revisions/config_files/round_sens_recipe_reps_samuel_185/tracks_v2/round_sens_recipe_reps_samuel_185_trial{0,1,2,3,4}_samuel_185.h5`. Per-frame accuracy divides correct matched identities by non-missing GT entries in that volume, including misses as errors. Each run scores 234,870 valid observations across 3,428 volumes. Of 88 identity columns, 87 have at least one annotated position. The pooled-observation five-network mean is 96.57%.

### Open issues for the manuscript

A common physical calibration remains unresolved. The following cross-check motivated the xy-voxel axis in a.

| Lab | Project or NWB metadata (xy, z in µm) | Paper Table 1 / Methods |
|---|---|---|
| Flavell | All five NWB grids are (0.30, 0.30) | Table 1 gives (0.33, 0.33). Both are isotropic. |
| Zimmer | All three project configs give (0.325, 1.5) | Table 1 gives (0.35, 1.5). |
| Leifer | StarDist project gives (0.3226, 1.5), copied from the Zimmer metadata | The acquisition publication gives 0.25 µm xy (4000 px/mm), used by the GT and this figure since 2026-12-11 (`leifer_units.py`). Table 1’s 0.32 predates the fix. |
| Samuel | 137, 153 and 185 NWBs give (0.45, 1.75). The 185 project agrees. The earlier 184 NWB and its project give (0.30, 1.75). | Table 1 and the Methods use (0.45, 1.75), including the explicit correction for 184. All four run at 10 Hz. |

The sentence citing the retiring S1 at `sn-article.tex` line 453 needs a narrower interpretation. Seven of thirteen inter-volume medians exceed one NN. Samuel 153 and 185 have medians of 0.23 and 0.30 NN, respectively. An inference about ROI-overlap accuracy would require an overlap measurement or a tracker comparison. The full-range axis preserves the observed tails, including a 485-voxel Zimmer step whose biological origin has not been verified.

## Numbers for the caption and reviewer replies

Across 13 recordings, panels a–b include 2,220,872 neuron steps in 23,067 adjacent volume pairs. Panel c includes 3,774, 3,735, 3,728 and 3,708 eligible volume pairs at the four successive lags. Panel d includes 41 trained networks and 23,084 eligible volumes, of which 2,314 are in the top decile. The two panel d groups contain 2,114,142 reference annotations in the rest and 225,922 in the top decile, counting each annotation once per recording. The CSV gives the integer annotation counts per network and correct counts summed over networks. Dividing the correct count by the annotation count times the number of networks gives the pooled fraction. The overall column also includes annotations in volumes without a finite deformation score. Drops use the unrounded group accuracies.

| Recording | Neuron steps | Median step (xy voxels) | Median step (NN) | Raw, 60 s (NN) | Residual, 60 s (NN) |
|---|---:|---:|---:|---:|---:|
| Flavell 03-16-03 | 246,142 | 9.77 | 1.536 | 2.4536 | 0.9432 |
| Flavell 03-24-02 | 190,703 | 15.67 | 2.350 | 3.6436 | 0.8229 |
| Flavell 03-30-01 | 217,589 | 13.87 | 2.054 | 3.4899 | 0.7811 |
| Flavell 03-30-02 | 173,190 | 13.08 | 2.065 | 4.6962 | 0.8018 |
| Flavell 03-31-01 | 214,676 | 18.16 | 2.815 | 3.8814 | 0.8907 |
| Zimmer 1123 | 97,867 | 9.49 | 0.828 | 6.5163 | 0.6897 |
| Zimmer 1128 | 203,718 | 14.20 | 1.163 | 7.3819 | 0.9554 |
| Zimmer 1210 | 159,686 | 8.20 | 0.683 | 6.0702 | 1.0090 |
| Leifer worm 1 | 95,162 | 13.78 | 1.182 | 3.6302 | 0.7045 |
| Samuel 137 | 75,426 | 6.32 | 0.849 | 2.1885 | 1.1087 |
| Samuel 153 | 119,131 | 1.59 | 0.234 | 2.1648 | 1.2133 |
| Samuel 184 | 200,051 | 3.07 | 0.453 | 2.0133 | 1.1295 |
| Samuel 185 | 227,531 | 1.92 | 0.301 | 1.6430 | 0.8852 |

| Recording | Pooled overall (%) | Pooled rest (%) | Pooled top 10% (%) | Pooled drop (pp) | Equal-volume rest (%) | Equal-volume top 10% (%) | Equal-volume drop (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flavell 03-16-03 | 98.68 | 98.93 | 96.34 | +2.59 | 98.90 | 96.19 | +2.71 |
| Flavell 03-24-02 | 97.67 | 97.90 | 95.32 | +2.58 | 97.69 | 94.79 | +2.89 |
| Flavell 03-30-01 | 97.99 | 98.13 | 96.73 | +1.40 | 98.07 | 96.61 | +1.46 |
| Flavell 03-30-02 | 97.33 | 97.63 | 94.55 | +3.08 | 97.48 | 94.37 | +3.12 |
| Flavell 03-31-01 | 97.20 | 97.52 | 94.20 | +3.31 | 97.28 | 93.87 | +3.41 |
| Zimmer 1123 | 98.02 | 98.37 | 94.75 | +3.61 | 98.36 | 94.67 | +3.69 |
| Zimmer 1128 | 98.68 | 99.03 | 95.34 | +3.69 | 99.00 | 93.35 | +5.65 |
| Zimmer 1210 | 95.07 | 95.21 | 93.67 | +1.54 | 95.21 | 93.32 | +1.89 |
| Leifer worm 1 | 92.16 | 93.00 | 84.58 | +8.42 | 93.01 | 84.58 | +8.43 |
| Samuel 137 | 93.78 | 95.01 | 83.41 | +11.60 | 93.00 | 81.09 | +11.91 |
| Samuel 153 | 99.15 | 99.31 | 97.75 | +1.56 | 99.14 | 97.07 | +2.07 |
| Samuel 184 | 97.72 | 98.05 | 95.18 | +2.87 | 96.97 | 94.16 | +2.80 |
| Samuel 185 | 96.57 | 96.77 | 95.21 | +1.55 | 86.31 | 92.40 | -6.09 |

1. **Samuel had the largest 60 s residuals.** The three original recordings still rank first through third. Samuel 185 ranks eighth of thirteen. Zimmer 1210 has the largest value outside Samuel (1.0090 NN).
2. **Samuel range of 1.11–1.21 NN.** This still describes 137, 184 and 153. Including 185 gives **0.89–1.21 NN**.
3. **Leifer among the smallest changes in relative positions.** This holds. Its 60 s residual is **0.7045 NN**, second-lowest after Zimmer 1123 (0.6897). Its mid-range standard deviation of log pair-distance ratios, a separate T1 measure of relative geometry, is also second-lowest (0.1067, after Zimmer 1128 at 0.1020).
4. **Lower accuracy in every recording, with a median decrease of 3.0 pp.** Pooling annotations gives lower accuracy in 13 of 13 recordings, with a median decrease of **2.87 pp**. Leifer decreases by 8.42 pp and Samuel 185 by 1.55 pp. With equal weight per volume, 12 of 13 decrease, the median decrease is 2.89 pp, and Samuel 185 increases by 6.09 pp.

Samuel 185 has 393 eligible volumes with 10–19 annotated neurons. Of these, 386 fall outside the top decile and average 2.93% tracking accuracy. Giving each annotation equal weight reduces the influence of those sparsely annotated volumes on the rest-group score.

## Draft caption

**Neuron motion in the benchmark recordings.** Thirteen recordings from four laboratories are ordered by acquisition rate (1.7–10 Hz). **a**, Displacement of reference neurons between consecutive volumes, in xy-voxel units after scaling the z coordinate. Boxes show the median and interquartile range. Whiskers extend to observations within 1.5 interquartile ranges of the box. The adjacent plot shows the median and full observed range, with a logarithmic scale above one voxel. **b**, The same steps divided by the recording’s median nearest-neighbour distance among all detections (NN). Recording medians span 0.23–2.81 NN. **c**, Median raw displacement and residual displacement after fitting translation, rotation and uniform scaling between volumes. Each line follows one recording from a lag of one volume to approximately 1, 10 and 60 s. At 60 s, the original three Samuel recordings have the largest residuals (1.11–1.21 NN). Samuel 185, which was not used to select the recipe, has a residual of 0.89 NN. **d**, Tracking accuracy in the remaining eligible volumes minus accuracy in the tenth with the most unusual configurations. Unusualness is the smallest median residual to any of 50 reference volumes at least five volumes away. Within each group, accuracy is the fraction of all reference annotations assigned the correct identity, averaged across the trained networks for that recording. Leifer includes all kept clicks, including segmentation misses. Accuracy is lower in the most unusual tenth in 13 of 13 recordings, with a median decrease of 2.87 percentage points (dashed line).

The assembled page is **174 × 209 mm**. The Inkscape check found no overlaps, clipping or letter collisions. The final PNG was visually inspected, including the endpoint labels in c.

## Regeneration

From the repository root, with the mounted inputs available, run the following sequentially. With the existing scratch T1 outputs, only the motion panel and assembly commands are needed after setting the environment.

```bash
s=/tmp/claude-1000/-home-charles-Current-work-repos-barlow-track/f77e58ab-88ea-478b-9d34-b7b58e53f60c/scratchpad/codex_motion
export TMPDIR="$s/tmp" MPLCONFIGDIR="$s/mpl" NUMBA_CACHE_DIR="$s/numba"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$s/tmp/cache" INKSCAPE_PROFILE_DIR="$s/tmp/inkscape"
export WBFM_NWB_LAZY_SEGMENTATION=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$s/t1/cache"
PY=/home/charles/anaconda3/envs/wbfm/bin/python
rev=barlow_track.scripts.paper_scripts.revision
"$PY" -m "$rev.t1_deformation_table" --out "$s/t1" --labs leifer_stardist_paper samuel_185
"$PY" -m "$rev.motion_panels" --t1 "$s/t1"
"$PY" -m "$rev.assemble_figures" supp_motion
```

For a redraw from the saved numerical data, use the same environment and the last two commands with `--numbers docs/paper/panels/supp_motion/numbers.csv` in place of `--t1 "$s/t1"`. Each panel has an editable SVG at final size and a PNG preview. Assembly adds panel letters and exports the editable and outlined SVGs, PDF and 300 dpi PNG.
