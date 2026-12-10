# Supplementary training-sensitivity panels (draft; replace preprint Fig. S1e-f)

Made by `barlow_track/scripts/paper_scripts/revision/sensitivity_panels.py` (run from the repo root, wbfm env;
reads the cluster mount, writes only here). Every panel is an editable-text SVG at final size (7 pt text,
`panel_style.py`), plus a PNG preview. `layout.svg` / `layout.png` is a rough 174 x 168 mm page for Inkscape.

## Data

- Rounds `round_sens_<round>_<label>` for the six recordings in `panel_style.TUNING`. They are the trial-59
  recipe retrained on each recording with one factor changed, scored on the full video.
- Rounds used: `oat`, `aug_none`, `only_affine`, `only_elastic`, `only_noise`, `loss_volume`, `matched_steps`,
  `attention2`, `crop_depth`, `posonly_reps`, `affine_reps`. Not used: `untrained`, `volume`, `recipe_reps`,
  `*_markedvoxels`.
- Tracker: label propagation v2 only. Scores come from `exp_results_v2.jsonl` (the rescore), taking the latest
  record per tag. The script asserts `labelprop == 'v2'` on every record it uses, so legacy scores cannot enter.
  582 scored trials.
- A trial's setting is how its `train_config.yaml` differs from the recipe (`sensitivity_report.variant_name`).
- Pairing: Δ = accuracy minus the control of the same recording and the same training seed.
  - At the recipe seed 769243397, the control is the mean of the `loss_volume` control and its `crop_depth`
    repeat. This is the same rule as `sensitivity_report.py`.
  - The `posonly_reps`, `affine_reps` and `loss_volume` replicates use replicate seeds 763277047 and 3712540559.
    Each pairs with the control at its own seed.
  - When a setting has several seeds, the marker is the mean Δ and the line spans the min to max over seeds.
- Noise reference ("Control, other seed" row and grey band in a, b, d, e): the control at each replicate seed
  minus the control at the recipe seed. That gives 12 values, from −1.89 to +0.49 pt. The −1.89 is Samuel 184;
  the others lie within ±0.5.
  - Same-seed reruns (`crop_depth` repeat vs `loss_volume`) differ by |Δ| 0.02–0.53 pt (mean 0.16; n = 6). This is
    in the table, not drawn.
- Δ axis (a, b, d, e): linear from −6 to +3.5 pt, then a compressed linear segment from −36 to −6 left of the break.
- Encoding: colour = lab (`LAB_COLORS`). Within a lab, the first recording is a circle and the second a triangle.
- Verified against the raw jsonl with an independent reader (plain json/yaml, no shared code) on: Flavell
  03-30-02 no-affine (3 seeds), keypoint-MLP, matched steps, and image-only / position-only means. All agree to
  4 decimals. The modality means match `revision_analysis/t2_modality_table.tsv` (v2 rows).

## Panels

| panel | file | size (mm) | content | n |
|---|---|---|---|---|
| a | `sens_augmentation.svg` | 86 x 68 | Δ per recording: drop one augmentation (`oat`; affine also `affine_reps`) and keep only one (`only_*`, `aug_none`); includes the fixed view pair (`reaugment_each_epoch false`) | 1 seed per cell; global affine 3 seeds |
| b | `sens_architecture.svg` | 86 x 68 | Δ per recording: fusion concat, keypoint-MLP position encoder, self-attention 1 / 2 layers (`oat`, `attention2`), ViSNet hidden / neighbours, image-encoder width, embedding dim, projector out, crop xy, crop depth (`crop_depth`: 16 on Zimmer/Samuel, 8 on Flavell) | 1 seed per cell |
| c | `sens_loss_volume.svg` | 174 x 56 | accuracy (%) vs training volumes {16, 64, 371} for λ_obj {0, 0.35, 1}; top row fused (recipe), bottom row image-only (`fusion visual_only`); mean and min–max over 3 seeds | 3 seeds per point, 324 networks |
| d | `sens_training.svg` | 86 x 35 | Δ per recording: lr ×0.3 / ×3, 10 / 60 epochs, 64 volumes × 30 epochs (`loss_volume`, 3 seeds), 64 volumes × 174 epochs (`matched_steps` = the recipe's optimizer steps, 371 × 30) | 1 seed; 64 × 30 has 3 |
| e | `sens_modality.svg` | 86 x 33 | Δ per recording: image-only (`loss_volume` visual_only at 371, λ 0.35) and position-only (`oat` + `posonly_reps`) | 3 seeds each, paired |

`sensitivity_table.tsv` has one row per round × setting × recording, with columns:

- accuracy: `n`, `n_seeds`, `acc_mean`, `acc_sd`, `acc_min`, `acc_max`;
- the paired control: `ctrl_mean_paired`;
- Δ in pt: `delta_pt_mean`, `delta_pt_sd`, `n_pairs`, `seeds`.

It also has a pooled row per round × setting (`recording = all`, Δ over all pairs). It includes the `oat`
settings not drawn here: `num_frames` 128 / 256 / 1000 (the volume curve, Fig. 3) and `epochs 0` (untrained, the
other agent). The control rows' Δ is the noise reference: replicate seed minus recipe seed. The `crop_depth`
repeat is the row "Control, same seed rerun".

## Numbers a caption would quote (Δ in pt, v2)

- **a, augmentation.**
  - Dropping any single augmentation other than global affine leaves all six recordings within −1.3 to +1.0.
  - Dropping global affine + flip collapses Flavell 03-30-02: −24.9 / −27.0 / −27.9 over 3 seeds, accuracy
    .726 / .704 / .695 vs a control of .973–.975. It helps Samuel 137 (+2.9, range 2.6–3.1) and Samuel 184 (+1.6, 0.6–2.5). The
    other three are within ±0.8. Pooled: −3.7 ± 10.6, n = 18.
  - Keeping only affine: all six within −0.1 to +0.7 (pooled +0.14 ± 0.28).
  - Keeping only elastic, only noise, or nothing: Flavell 03-30-02 falls by 32.5 / 32.8 / 31.8. Zimmer 1210 drops
    −1.6 / −4.1 / −1.9.
  - Fixed view pair per volume: +0.11 ± 0.31.
- **b, architecture.**
  - Keypoint-MLP instead of ViSNet: −10.1 ± 12.7. By recording: Flavell 03-30-02 −33.9, Samuel 137 −13.8,
    Samuel 184 −8.5, Zimmer 1210 −2.7, Flavell 03-24-02 −1.4, Zimmer 1123 −0.2.
  - Everything else has a pooled mean within ±1.0. Samuel 137 carries the losses: self-attention −2.8 / −3.0,
    image-encoder width 2 −4.1, ViSNet hidden 128 −2.3, concat −1.5.
  - Embedding dim 64–1024, projector out 128–2048 and crop xy 32–48 are all within ±1.1.
  - Other crop depth: −0.45 ± 0.68 (16 on Zimmer/Samuel, n = 4); −0.03 / −0.62 (8 on Flavell).
- **c, loss × volume** (pooled Δ vs control, n = 18 each).
  - Fused at 371 volumes: λ_obj 0 / 0.35 / 1 give −0.06 / (control) / −0.31. On Samuel 137: .934 / .933 / .922.
  - Fused at 16 volumes: −4.0 / −3.4 / −3.8. At 64 volumes: −1.1 / −1.2 / −1.6.
  - Image-only at 371 volumes: −2.9 / −3.6 / −8.6. The object term alone hurts on Samuel: Samuel 137 .884 / .845
    / .752, Samuel 184 .926 / .892 / .751. On Zimmer and Flavell it is neutral.
  - Image-only at low data, where λ 0.35 tends to be best (seed SD up to 6.9 pt):
    - Zimmer 1123 at 16 volumes: .882 / .901 / .893;
    - Zimmer 1210 at 64: .868 / .900 / .877;
    - Flavell 03-30-02 at 64: .651 / .799 / .698.
- **d, training.**
  - lr ×0.3: −1.0 ± 1.4 (Samuel 137 −3.7). lr ×3: +0.02 ± 0.51.
  - 10 epochs: −0.74 ± 0.38, negative on all six. 60 epochs: +0.23 ± 0.80.
  - 64 volumes × 30 epochs: −1.2 ± 1.0 (n = 18). At matched optimizer steps (64 × 174): +0.20 ± 0.50.
- **e, modality** (3 seeds, paired).
  - Image-only: −3.6 ± 3.6. By recording: Samuel 137 −8.9, Samuel 184 −7.6, the rest −0.3 to −2.1.
  - Position-only: −1.4 ± 1.4. Samuel 137 −4.4, the rest −0.6 to −1.4.
  - Fused is best on every recording.

## Open issues / decisions

- `oat` on zimmer_1123 has 32 trial directories. `trial_3` (p_global_affine 0) has no record, while `trial_4` is
  the same setting and was scored. It is a duplicate staging, not a missing cell; the script lists it as unscored.
  Every other cell is present.
- On Zimmer 1123, many single-seed variants score about .986, while the recipe-seed control is .981 (.980, and
  .982 for the rerun; the other seeds are .986 / .980). Those Δ therefore cluster near +0.5, inside the noise band.
  Read it as seed luck, not as a gain.
- The Δ axis is broken. An alternative is to clip at −6 and print the collapse values as text; decide in Inkscape.
- Panel c draws absolute accuracy, not Δ, so that the volume interaction is visible. Its y range is shared within a
  recording (fused vs image-only) but differs across recordings.
- The noise band is the control's other-seed spread, which is asymmetric (Samuel 184 −1.9). The brief's figure of
  "≈2 pt between seeds" holds only for Samuel 184. Here the per-recording SD over the 3 control seeds averages 0.3 pt; only Samuel 184
  reaches ~1.9.
- The untrained network (`oat` epochs 0) and the training-volume curve (`oat` num_frames) are left out of the panels
  (other agents' figures) but are in the table.

## Assembled draft (`assemble_figures.py`)

`assembled.svg` places the panel SVGs above on a 174 x 164 mm page, one Inkscape layer per panel (labelled
"<letter> <file>", holding the panel and its letter: Arial bold 8 pt, real text). Panels are not rescaled, so text
stays 7 pt. `assembled_outlined.svg` has the text converted to paths; `assembled.pdf` and `assembled.png` (300 dpi)
are previews. None of these files are committed. The layout lives in the per-figure spec in
`barlow_track/scripts/paper_scripts/revision/assemble_figures.py` (`_supp_sensitivity()`): edit x / y there and rerun.
The run also reports overlapping panels, content clipped by the page, and panel content under a letter.

```bash
/home/charles/anaconda3/envs/wbfm/bin/python -m barlow_track.scripts.paper_scripts.revision.assemble_figures supp_sensitivity
```

e is bottom-aligned with d so the x axes line up; its letter stays on the row top.
