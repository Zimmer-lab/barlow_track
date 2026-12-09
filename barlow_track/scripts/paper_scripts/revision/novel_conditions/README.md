# Novel-condition figures (Fig. 4 / Fig. S2), re-tracked with the revision network

TEST_PLAN T8 / TODO 0b.6 in the paper repository. The preprint panels came from
`barlow_track/notebooks/paper/fig_more_datasets.ipynb`, which tracked five Zimmer-lab recordings in unusual
conditions with the preprint networks. This folder re-tracks the same recordings with the frozen revision recipe and
remakes both figures as SVG from one script.

| Key | Figure | Condition | Original project (owner) |
|---|---|---|---|
| `fast` | 4 a-c | 1% agarose, fast worms | ItamarLev `mutant_screen/2025-03-10_14-57_control_1per_vulvaR_worm1_again` |
| `high_mag` | 4 d-f | 63x oil objective | ItamarLev `63x_test/2025-07-23_15-24_control_1per_63x_oil_test_worm1` |
| `larval` | 4 g-i | L3 larvae | fieseler `barlow_track_paper/jalaja/.../2025-07-05_16-52_FM7bL3_worm3` |
| `neuropal` | S2 a-c | NeuroPAL background | ItamarLev `feedback_story/WBFM/2023-05-19_15-40_ZIM2165_NP_control_3per_worm1` |
| `marker` | S2 d-f | AVB HisCl + histamine | zihaozhai `AVBhiscl_all/histamin/2025-06-06_17-10_..._worm5` |
| `baseline` | S2 g-i | Zimmer GT 2022-11-28 (GT tracks, not re-tracked) | `wbfm_projects/manually_annotated/paper_data/` |

Exact paths, the network and the tracking settings are in `conditions.yaml`, the single source for everything below.

**Network.** `round_shared_v1/trial_59/zimmer_1128` (trial 59 recipe trained on Zimmer 2022-11-28, the recording the
preprint's Zimmer baseline was trained on), label propagation v2, seed 0. In the preprint, `fast`, `high_mag` and
`larval` used the Zimmer baseline (`..._2022_11_28_from_search/trial_13`); `neuropal` and `marker` used networks
trained on their own recording.

## Steps

From the barlow_track repo root, wbfm env:

```bash
M=barlow_track.scripts.paper_scripts.revision.novel_conditions
python -m $M.make_projects            # 1. new wbfm projects (configs + behavior copy), segmentation linked
bash barlow_track/scripts/paper_scripts/revision/novel_conditions/run_local.sh   # 2. track -> ids -> traces
python -m $M.figure_data              # 3. cache panel data (also --source original for the preprint projects)
python -m $M.make_figures             # 4. SVGs (+ PNG previews, panel_numbers.csv); per-panel SVGs in docs/paper/panels/{fig4,supp_s2}
python -m $M.proxy_panel              # optional: GT-free cross-network panel (after cross_network.py)
```

1. `make_projects.py`: `wbfm make_project_like` with `preprocessing`, `segmentation`, `training_data` linked to the
   original by absolute path, so no re-segmentation. The tracking config gets label propagation; the snakemake config
   records the network (`use_barlow_tracker: true`, `barlow_model_path`), so the project can also be re-run with the
   normal pipeline. `behavior/` is copied whole: wbfm masks tracking failures using the kymograph in it.
   `provenance.yaml` in each project says where it came from.
2. `retrack.py` (via `run_local.sh`, a systemd user unit on the workstation GPU, conditions one after another,
   resumable): embedding + label propagation (`track_using_barlow_from_config`), then `transfer_ids.py`, then wbfm
   step 4 traces. `status.jsonl` in the output folder records each finished step.
3. `transfer_ids.py`: retracking renames every track, so the manual IDs (RID, BAG, RMEV/D, AVA in the trace panels)
   are moved by mask overlap. Both projects share the segmentation, so a track is a set of
   (volume, raw_segmentation_id); IDs go one-to-one (Hungarian) to the new track sharing the most masks. IDs whose
   new track agrees on < 50% of the original track's volumes are not written. `id_transfer_report.csv` lists every
   ID with its agreement; **check low-agreement IDs in the GUI** before trusting a trace panel.
4. `figure_data.py` / `make_figures.py`: same computations as the notebook (paper traces dR/R20 for heatmaps,
   correlation-clustered rows; default traces with manual IDs; wbfm's own reversal shading; coverage from
   `calculate_track_metrics_no_gt`; displacement / NN distance from `utils_paper`). Drawn in matplotlib, text kept as
   text in the SVG.

Outputs (not in the repo): projects in `barlow_track_revisions/novel_conditions/<key>/`, cache, logs and figures in
`barlow_track_revisions/revision_analysis/novel_conditions/`.

## Where to run

Locally (the workstation's TITAN V): embedding is I/O-bound over the /lisc mount, about 20-25 min per recording;
label propagation on the GPU takes minutes. The cluster login node has no GPU and is shared, so it is the worse place;
the Slurm route works too (each new project's snakemake config is set up for the barlow tracker) but is not needed.

## Paper traces and the PPCA outlier mask

wbfm's paper traces (heatmaps) NaN positions flagged by PPCA on pairwise neuron distances. That PPCA used to raise
whenever two tracks never co-occur (the `ppca` package drops such columns), and wbfm then cached an empty mask, i.e.
silently no outlier removal. Fixed in dlc_for_wbfm `wbfm/utils/tracklets/postprocess_tracking.py`
(`calc_outlier_indices_using_ppca`: fit on the kept columns, NaN the rest; unchanged where it worked before).
`refresh_paper_traces.py` recomputes the paper traces of any project that cached an empty mask; `retrack.py` runs it
after the traces step. The fast-worm recording needed it (the run had started before the fix).

## Caveats

- `high_mag`: the project's `physical_units` still say 0.325 um/px (the 40x value). The boxplots are in voxels as in
  the preprint, so this only matters for anything quoted in microns.
- Coverage histogram: like the preprint, the percentages are of tracks with >= 90% coverage; the panel states how
  many tracks that is.
- No ground truth for these recordings: coverage, heatmaps and traces are the only evidence, as before.
