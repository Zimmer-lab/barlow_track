# project_reanalysis

Re-analyses of finished wbfm projects, mostly the Leifer NeRVE worm 1 recording and its manual
click ground truth (GT). Every script is a standalone argparse entry point; its docstring states the
question it answers and an example call. Results are recorded in `research/tree` (NOTEBOOK.md and the
EVD / source nodes), which cite each run as `barlow_track@<commit>:<path>`. The folders below were
introduced on 2026-11-30; nodes written before then cite the old flat paths at their own commits.

## leifer_click_assignment/ — the Leifer click-assignment supplement and the midpoint cutoff

`run_pipeline.sh` rebuilds everything in order and `run_pipeline.sh check` compares the results with
the committed copies in `docs/paper/`. Stage order and data flow:

```
click_surface_errors ─► click_midpoint_audit ─► geometry.csv.gz ─┬─► leifer_click_cohorts ─► clicks / counts / scores
(trial 59 first replicate)   (+ review candidates)                    │     ▲      │
shared_mask_spacing ─────────────────────────────────────────────┼─────┘      ├─► leifer_projection_mixture
                                                                  │            ├─► leifer_cutoff_diagnostics
docs/paper/leifer_reviewed_exclusions.csv (manual) ──────────────►┘            ├─► leifer_merge_evidence
                                                                               └─► leifer_nerve_volume
geometry ─► score_leifer_methods, score_midpoint_thresholds, plot_click_midpoints
leifer_pairwise_check (Yu et al. metric, fDNC repo)
cohorts + geometry + pairwise ─► leifer_supplement ─► leifer_supplement_page.pdf
spacing ─► leifer_ambiguity_rules ─► ambiguity_clicks ─► leifer_merge_signatures
```

| Script | Role |
|---|---|
| `click_surface_errors.py` | Per-click distance to the StarDist mask surface and to the nearest other mask |
| `click_midpoint_audit.py` | Click geometry against two StarDist centroids (`geometry.csv.gz`), review candidates, image-peak examples |
| `plot_click_midpoints.py` | Audit pages for reviewed cases; also provides `centroid_line_percent` to other scripts |
| `shared_mask_spacing.py` | Nearest other click and shared StarDist masks per click |
| `leifer_click_cohorts.py` | Cohorts (coincidence, review, cutoffs) and tracker scores on identical denominators |
| `score_leifer_methods.py` | NeRVE, fDNC and BarlowTrack after the same exclusions; provides the track matching helpers |
| `score_midpoint_thresholds.py` | Trial 59 first-replicate (tag `trial59`) accuracy by cutoff (sensitivity only) |
| `leifer_projection_mixture.py` | Gaussian mixtures of the projection (panel D; not a justification for a cutoff, see NOTEBOOK 2026-11-30) |
| `leifer_cutoff_diagnostics.py`, `leifer_merge_evidence.py`, `leifer_nerve_volume.py` | Checks of the cutoffs, shared masks and original NeRVE volumes |
| `leifer_pairwise_check.py` | Yu et al.'s pairwise metric on the local release |
| `leifer_supplement.py` | Renders the supplement page |
| `leifer_ambiguity_rules.py` | Tracker-blind mirror rule and Gaussian noise model on a click-independent axis (2026-11-30) |
| `leifer_merge_signatures.py` | Image test: are displaced clicks on NeRVE detections spanning two StarDist objects? (2026-11-30) |

## leifer_gt/ — building GT and project variants from the clicks (2026-11-04/05)

`gt_tracks_from_clicks.py` turns the NWB clicks into GT tracks and the per-click status files
(`variants/<name>_status.npz`, e.g. `sd_strict`) that every Leifer benchmark uses.
`gt_click_rules.py`, `gt_click_exclusions.py`, `gt_click_coincidence.py`, `gt_click_misses_vs_cap.py`
and `gt_merge_persistence.py` justify and audit the exclusion rules. `add_click_masks.py`,
`drop_mask_labels.py` and `tracks_to_project.py` make project copies; `nerve_tracks.py` exports NeRVE's
own tracks; `score_gt_variants.py` scores saved tracks against several GT variants;
`stardist_rescale_test.py` tests StarDist after resampling.

## leifer_click_diagnostics/ — earlier click studies (2026-11-04/05)

Click jitter (`click_jitter.py`, input to the noise model in `leifer_ambiguity_rules.py`), size-scaled
distances (`click_mahalanobis.py`, `click_distance_gmm.py`), image crops for manual checks
(`click_snapshots.py`), NeRVE-vs-StarDist error analysis (`nerve_vs_stardist_clicks.py`,
`tracking_error_patterns.py`) and suspect-neuron removal (`neuron_removal_scores.py`).

## traces/

`compare_traces.py` (imported by `paper_scripts/revision/trace_fidelity.py`), `inspect_trace_neurons.py`
and `trace_cliff_check.py`: trace agreement between projects of one recording.

## Other

`copy_and_retrack.py` (2025): copy a project and re-track it with a Barlow model.
