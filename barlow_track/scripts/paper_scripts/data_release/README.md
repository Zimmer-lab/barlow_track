# Data release: the paper's NWB files

The BarlowTrack results were computed on NWB files from four labs. What is released, and how each file is made, depends on whether those exact files carry results.

## Two routes: patch or re-export

**Patch (Samuel, Flavell, Leifer).** These are the files the paper's numbers come from. Re-exporting them with the fixed converters would rewrite the data arrays too (new chunking, new compression, sometimes another dtype), and the released file would then no longer be the one that was scored. So the released files are copies of the scored files with corrected **metadata only**, and the script proves that the data are untouched. The one exception is the second Leifer file (below), which replaces the segmentation and ground truth of the same raw source with the paper's; everything else in it is still proven untouched.

`finalize_nwb_release.py` copies each source to `--out_dir` and patches the copy with h5py, following `release_spec.yaml`. The spec lists every patched field with its value and its source, which is a citation or a file. Values defined in code are imported from that code and checked against the spec: the Samuel voxel size and rate, the Flavell rate and the segmentation unit come from the fixed wbfm converters (PR #1184), and the Leifer voxel size comes from `project_reanalysis/leifer_units.py`. Each copy is then verified:

- **Byte identity.** Every dataset, attribute and link outside the allowlist of patched paths is identical to the source: same dtype, shape and filters, and the same sha256 of the stored chunks. The changed paths are printed as old → new.
- **Planned values.** Every allowlisted path holds exactly what the plan says: set values, deleted paths and attributes, moves, links and the rate-form series. A plan that would leave a soft link pointing into a deleted or moved path is refused before anything is copied.
- **pynwb.** The copy reads with pynwb and passes its validator with no errors the source does not have. nwbinspector also runs, but only to report.
- **wbfm loader.** The copy loads with wbfm's NWB loader, and its volume index, GT centroids and segmentation IDs equal the source's (for the second Leifer file: the IDs equal the paper's ground truth instead).
- **Both volume-index readers.** For every converted series, the wbfm reader and the barlow_track reader return the same volume indices as before.
- **Per-lab checks.** The rates are checked for every lab. For Flavell, the NRRD voxel size and the missing volumes are checked, and the volumes listed as missing must be all zero. For Samuel, Flavell and the 2025 Leifer export, the centroids must fall within the voxel grid (also checked on the source in the dry run). Identifiers must be unique.

Results go to `<release>.manifest.json` and `release_manifest.json`, which hold the source and release sha256s, the patched fields with their sources, the converted series, and the git revisions of barlow_track and wbfm.

**Re-export (Zimmer).** No result used the Zimmer NWB files, because the Zimmer numbers come from the wbfm projects. Patching them would preserve nothing worth preserving, so they are exported afresh from the projects once wbfm PR #1184 is merged. That PR fixes the metadata at the source: units, rates, centroid time axis, identity and optics.

## Running the patch route

Use a wbfm checkout with PR #1184, placed first on `PYTHONPATH`. The script refuses to run without the corrected reader.

```bash
PY=/home/charles/anaconda3/envs/wbfm/bin/python
export PYTHONPATH=/path/to/wbfm_with_PR1184
$PY barlow_track/scripts/paper_scripts/data_release/finalize_nwb_release.py --out_dir REL --dry_run      # plan; writes nothing
$PY barlow_track/scripts/paper_scripts/data_release/finalize_nwb_release.py --out_dir REL --only samuel_153
OUT_DIR=REL sbatch barlow_track/scripts/paper_scripts/data_release/finalize_nwb_release.sbatch           # cluster, all files
```

`--out_dir` is required and may never be a source directory. The script imports everything the verification needs (pynwb, wbfm's `ProjectData` and NWB reader, barlow_track's `centroid_volume_index`) before it copies anything, so a stale checkout fails at once.

**Reruns resume.** A finished release file is never overwritten. When a job dies part way, run the same command again: a file whose release copy and `<release>.manifest.json` both exist is skipped if it was made under the same spec entry and its sha256 still matches the manifest (this rehashes the file). Any other existing release file stops the run with a message naming the file: one without a manifest (the job died between the two), one made under another spec entry, or one whose sha256 differs. Delete that file and its manifest to rebuild it. An interrupted copy is left as `<release>.partial` and is copied again; `--skip_copy_if_identical` reuses it instead if it is still byte-identical to its source. Several jobs with disjoint `--only` lists can share one `--out_dir`.

## The Zimmer re-export

Both commands write to `/lisc/data/scratch/neurobiology/zimmer/fieseler/paper/nwb/{no_images,with_images}/exported_data_<suffix>/`. Run them with the cluster env and the merged wbfm:

```bash
cd /lisc/data/scratch/neurobiology/zimmer/wbfm/code/wbfm/wbfm/scripts/hardcoded_protocols/trace_exporting
# Traces, behavior, centroids and segmentation IDs, without the image volumes
python export_paper_data_as_nwb.py --delete_existing
# Also with the red/green image volumes and the segmentation (large); 2-4 worker processes, or a job array
python export_paper_data_as_nwb.py --include_image_data --delete_existing --backend processes --num_workers 4
python submit_export_array.py --include_image_data --max_concurrent 4     # one SLURM task per dataset
```

Without `--delete_existing`, files that already exist are skipped, and the stale pre-#1184 exports would stay in place. Another option is to move the old folders aside first; `submit_export_array.py` has no `--delete_existing` and only exports what is missing. To export a single project, such as one of the three GT recordings (`run_trials_on_all_ground_truth.DATASETS`: zimmer_1128 / 1123 / 1210):

```bash
python "wbfm/scripts/postprocessing/4+export_as_nwb.py" with project_path=/path/to/project_config.yaml \
    output_folder=/path/to/out include_image_data=True
```

## What is released, per lab

| Lab | Files (release name) | Source | Route |
|---|---|---|---|
| Samuel (Susoy et al. 2021) | `samuel_137`, `samuel_153`, `samuel_184-004`, `samuel_185-005` | `barlow_track_paper/samuel_data/*.nwb` (the main exports, not `thresholded_segmentation/`) | patch |
| Flavell (Atanas et al. 2023) | `flavell_2022-03-31-01` (benchmark `flavell`), `flavell_2022-03-16-03`, `-03-24-02`, `-03-30-01`, `-03-30-02` | `flavell_data/images_for_charlie/` and `forCharlie_2/<rec>/flavell_data.nwb` | patch |
| Leifer (Nguyen et al. 2016, 2017) | `leifer_NeRVE_Worm1_reexport_A2` (the raw conversion, benchmark `leifer_reexport`); `leifer_NeRVE_Worm1_reexport_A2_stardist_papergt` (the paper's version, benchmark `leifer_stardist_paper`) | both from `barlow_track_revisions/leifer_reexport/..._A2.nwb` | patch; the second also replaces segmentation and GT |
| Zimmer | the three GT recordings, plus the companion paper's exports | wbfm projects | re-export after PR #1184 |

What the patch changes, per lab (the dry run prints the exact old → new values):

- **All Samuel and Flavell files**: the `scan_line_rate` attribute (2995.0) of the image and segmentation series is removed. It was a constant copied between the exporters, not a value from the data; the fixed converters no longer write it.
- **Samuel**
  - Identity: `samuel_lab_<name>`, the Samuel lab and Harvard University, and the paper with its DOI.
  - Start time: the 2021-09-16 publication date, stated as such in the session description.
  - Experimenters: Vladislav Susoy and Vivek Venkatachalam ("V.S. and V.V. performed the experiments", author contributions of Susoy et al. 2021).
  - Other placeholders (e.g. the subject description) become `unknown`.
  - Centroid unit: `voxels`, with the conversion to µm described.
  - Segmentation unit: `label ID`.
  - Optics: the Zimmer optics become red/green channels with NaN wavelengths.
  - Centroids are converted to rate form at 10 Hz. The voxel size 0.45 × 0.45 × 1.75 µm is already correct in these files and is checked.
- **Flavell**
  - Experimenters: Adam A. Atanas and Jungsoo Kim, the co-first authors of Atanas et al. 2023 (both under Investigation; the paper does not say who recorded which animal).
  - Identity and start time come from the recording name, at 00:00 America/New_York; the time of day is unknown.
  - Voxel size: 0.54 µm isotropic, read from the NRRD headers.
  - Rate: 1.7 Hz.
  - The Zimmer device and the placeholder imaging plane are removed, the series now link the FlavellMicroscope device, and the optics are neutral.
  - Missing volumes are listed in the series comments, as the converter writes them; the zero-filled data and the dtype are unchanged.
  - Segmentation unit: `label ID`.
  - Centroids: unit `voxels`, reference frame the voxel grid of CalciumImageSeries, and a description of the conversion to µm (they were `pixels`, `unknown` and `no description`).
  - Centroids are converted to rate form.
- **Leifer**: two files from the same raw source, each self-contained (the images are duplicated, byte for byte).
  - **A2, the raw conversion** made by the Zimmer lab: red and green read from the raw `.dat`, Leifer's NeRVE masks of every detection (labels < 1000), and every manual click, unfiltered. The one addition is 12,019 small pseudo masks (labels >= 1000, listed in `processing/NeRVEExport/PseudoMasks`) for clicks with no NeRVE mask; the mask data are released unchanged, like every other array.
  - **`_stardist_papergt`, the version the paper's Leifer numbers come from:** A2's images and metadata, with
    - the segmentation replaced by the StarDist masks of the project the paper tracked (`replace_segmentation`; checked volume by volume against `masks.zarr`, and every assigned click must lie inside its own mask);
    - `NeuronCentroids` unchanged (all clicks);
    - a new table `NeuronClickStatus`: each click's status under the paper's rules (assigned, shared mask, off mask, or excluded as coincident, by the position screen, or in a corrupted volume), codes in its description;
    - `NeuronSegmentationID` holding the StarDist label of each assigned click, NaN otherwise. These IDs must equal both the status file and the `_papergt` GT project the benchmark scores against (`filter_gt`);
    - a new table `NeuronSegmentationIDStrict`: the strict assignment before the paper's exclusions (`sd_strict_status.npz`), on which the paper matches tracker identities to GT neurons;
    - `PseudoMasks` deleted (they belong to the NeRVE segmentation); `VolumeInfo` kept, its description saying that its NeRVE columns describe A2.
    - **It needs the GT rebuilt at 0.25 µm** (`rebuild_leifer_gt_units.sbatch`). `filter_gt` refuses status and GT files written before commit 6965af9 (from their provenance's `barlow_track_git`), or whose data file or provenance equals its `.xy0p3226` backup. Until then, run the release with `--exclude leifer_NeRVE_Worm1_reexport_A2_stardist_papergt`.
    - A rerun reuses a finished copy only while its inputs (masks.zarr, status files, GT h5, provenances) have the sha256 recorded in its manifest; after another GT rebuild it refuses, and the copy must be deleted and rebuilt.
    - The paper's Leifer accuracy (`leifer_full_points.py`): match each tracker identity to a GT neuron on `NeuronSegmentationIDStrict` (gt_valid); a kept click (status 0 and 2 to 5) is correct if its status is 0 and its matched identity holds the label in `NeuronSegmentationID`; divide by the number of kept clicks. Clicks with status 2 to 5 therefore count as errors.
    - Text from A2 that is wrong here is overridden: the segmentation description (3D StarDist, of which only the 180-object cap applies), the segmentation `comments` (StarDist objects can extend into padding planes) and `/general/notes` (names this script as the source of the added data).
  - **Not released:** the 2025 export `Leifer_NeRVE_Worm1.nwb` (Haejun Han, Lu lab, Georgia Tech, from the IEEE DataPort release). It holds only the red channel and the clicks, no segmentation (user decision 2026-12-11).
  - Voxel size: 0.25 × 0.25 × 1.5 µm.
  - Descriptions that stated 0.3226 µm, or µm thresholds derived from it, are corrected.
  - Segmentation unit: `label ID`.
  - **Which file the paper used:** `_stardist_papergt`. A2's session description points to it and says that A2's NeuronCentroids are all clicks, before filtering.
  - **Credit:** lab `Leifer lab`, institution `Princeton University`, related publications Nguyen et al. 2016 (PNAS) and 2017 (PLoS Comput Biol), experimenters Jeffrey P. Nguyen and Ashley N. Linder ("Investigation: JPN ANL" in the author contributions of Nguyen et al. 2017, whose dataset this recording is from). The session description says that the Zimmer lab, University of Vienna, re-exported it for the BarlowTrack paper.
  - Credit, start time, voxel size and descriptions: the same in both files; identifiers `NeRVE_Worm1_reexport_A2` and `NeRVE_Worm1_reexport_A2_stardist_papergt`.
  - Start time: the experiment time in the recording's log, 2015-06-16 10:02:15 EDT (the file held 10:02:00 from the recording name).
  - Centroids are converted to rate form at 6 Hz.
