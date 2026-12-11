# Data release: the paper's NWB files

The BarlowTrack results were computed on NWB files from four labs. What is released, and how each file is made, depends on whether those exact files carry results.

## Two routes: patch or re-export

**Patch (Samuel, Flavell, Leifer).** These are the files the paper's numbers come from. Re-exporting them with the fixed converters would rewrite the data arrays too (new chunking, new compression, sometimes another dtype), and the released file would then no longer be the one that was scored. So the released files are copies of the scored files with corrected **metadata only**, and the script proves that the data are untouched.

`finalize_nwb_release.py` copies each source to `--out_dir` and patches the copy with h5py, following `release_spec.yaml`. The spec lists every patched field with its value and its source, which is a citation or a file. Values defined in code are imported from that code and checked against the spec: the Samuel voxel size and rate, the Flavell rate and the segmentation unit come from the fixed wbfm converters (PR #1184), and the Leifer voxel size comes from `project_reanalysis/leifer_units.py`. Each copy is then verified:

- **Byte identity.** Every dataset, attribute and link outside the allowlist of patched paths is identical to the source: same dtype, shape and filters, and the same sha256 of the stored chunks. The changed paths are printed as old → new.
- **pynwb.** The copy reads with pynwb and passes its validator with no errors the source does not have. nwbinspector also runs, but only to report.
- **wbfm loader.** The copy loads with wbfm's NWB loader, and its volume index, GT centroids and segmentation IDs equal the source's.
- **Both volume-index readers.** For every converted series, the wbfm reader and the barlow_track reader return the same volume indices as before.
- **Per-lab checks.** The rates are checked for every lab. For Flavell, the NRRD voxel size and the missing volumes are checked, and the volumes listed as missing must be all zero. For Samuel, the centroids must fall within the voxel grid. Identifiers must be unique.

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

`--out_dir` is required and may never be a source directory. A finished release file is never overwritten; delete it to rebuild. `--skip_copy_if_identical` reuses a copy in `--out_dir` that is still byte-identical to its source, such as one left by an interrupted run. Several jobs with disjoint `--only` lists can share one `--out_dir`.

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
| Leifer (Nguyen et al. 2016, 2017) | `leifer_NeRVE_Worm1` (benchmark `leifer`, the 2025 export), `leifer_NeRVE_Worm1_reexport_A2` (benchmark `leifer_reexport`) | `leifer_data/Leifer_NeRVE_Worm1.nwb`, `barlow_track_revisions/leifer_reexport/..._A2.nwb` | patch |
| Zimmer | the three GT recordings, plus the companion paper's exports | wbfm projects | re-export after PR #1184 |

What the patch changes, per lab (the dry run prints the exact old → new values):

- **Samuel**
  - Identity: `samuel_lab_<name>`, the Samuel lab and Harvard University, and the paper with its DOI.
  - Start time: the 2021-09-16 publication date, stated as such in the session description.
  - Placeholders become `unknown`.
  - Centroid unit: `voxels`, with the conversion to µm described.
  - Segmentation unit: `label ID`.
  - Optics: the Zimmer optics become red/green channels with NaN wavelengths.
  - Centroids are converted to rate form at 10 Hz. The voxel size 0.45 × 0.45 × 1.75 µm is already correct in these files and is checked.
- **Flavell**
  - Identity and start time come from the recording name, at 00:00 America/New_York; the time of day is unknown.
  - Voxel size: 0.54 µm isotropic, read from the NRRD headers.
  - Rate: 1.7 Hz.
  - The Zimmer device and the placeholder imaging plane are removed, the series now link the FlavellMicroscope device, and the optics are neutral.
  - Missing volumes are listed in the series comments, as the converter writes them; the zero-filled data and the dtype are unchanged.
  - Segmentation unit: `label ID`.
  - Centroids are converted to rate form.
- **Leifer**
  - Voxel size: 0.25 × 0.25 × 1.5 µm.
  - Descriptions that stated 0.3226 µm, or µm thresholds derived from it, are corrected.
  - Segmentation unit: `label ID` (A2 only).
  - Start time of the 2025 export: it held the conversion time and becomes the recording time, 2015-06-16 10:02.
  - The A2 centroids are converted to rate form at 6 Hz. The 2025 export's centroids are a single tall series whose timestamps repeat within each volume, so they keep their explicit volume-index timestamps, and the series description now says so.
