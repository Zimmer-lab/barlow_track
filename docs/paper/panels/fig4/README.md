# Fig. 4 panels (fig_more_datasets): novel imaging conditions

Each panel is one SVG at its final physical size with editable text (7 pt, `panel_style.py`). Each has a PNG preview at 300 dpi.
`layout.svg` / `layout.png` is a rough starting layout at 174 x 156 mm that reproduces the current combined figure
(three condition columns: heatmap, traces, coverage). Assemble the final figure in Inkscape.

Regenerate (from the repo root; `--out` keeps the combined figures off the cluster mount):

```bash
export NUMBA_CACHE_DIR=/tmp/claude-1000/nb MPLCONFIGDIR=/tmp/claude-1000/mpl
python -m barlow_track.scripts.paper_scripts.revision.novel_conditions.make_figures --panels_only
```

Without `--panels_only`, the script also writes the unchanged combined `fig_more_datasets.svg` / `supp_more_datasets.svg`
to `--out` (default `revision_analysis/novel_conditions/figures/new/`). This was checked against the existing ones:
the PNGs are pixel-identical and `panel_numbers.csv` is byte-identical.

## Panels

All sizes are width x height in mm. Data comes from `revision_analysis/novel_conditions/cache/new/<condition>/` (written by `figure_data.py`).
Each condition was re-tracked with trial 59 (`round_shared_v1/trial_59/zimmer_1128`), label propagation v2,
on its original segmentation.

| Panel | File | Size | Content | Source | n |
|---|---|---|---|---|---|
| a | `a_heatmap_fast.svg` | 54 x 50 | dR/R20 heatmap, rows clustered by correlation | `heatmap.h5` | 133 rows, 1719 volumes (495 s) |
| b | `b_traces_fast.svg` | 54 x 66 | RID, BAGL/R, RMEV/D, AVAL/R traces, 0-300 s, with reversals shaded | `stacked.h5`, `behavior_spans.csv` | 7 of 7 neurons |
| c | `c_coverage_fast.svg` | 54 x 36 | track coverage histogram, 90-100 % (log bins) | `coverage.csv` | 121 of 168 tracks |
| d | `d_heatmap_high_mag.svg` | 54 x 50 | same as a, 63x objective | | 149 rows, 1718 volumes (494 s) |
| e | `e_traces_high_mag.svg` | 54 x 66 | same as b | | 5 of 7 (BAGL, AVAR not identified) |
| f | `f_coverage_high_mag.svg` | 54 x 36 | same as c | | 120 of 189 tracks |
| g | `g_heatmap_larval.svg` | 54 x 50 | same as a, L3 larvae | | 126 rows, 1666 volumes (480 s) |
| h | `h_traces_larval.svg` | 54 x 66 | same as b, with the "Backward crawling" legend | | 6 of 7 (BAGR not identified) |
| i | `i_coverage_larval.svg` | 54 x 36 | same as c | | 107 of 172 tracks |
| (colorbar) | `colorbar.svg` | 12 x 50 | dR/R20 scale 0-0.6, shared by a, d, g | | |

`panel_numbers.csv` holds the numbers per panel. These are the same values as the combined figure's
`panel_numbers.csv`, rechecked against `meta.json`.

## Numbers a caption would quote

The coverage histograms show only the tracks with at least 90 % coverage. Each panel's percentages are of those
tracks, and the panel states how many of all tracks that is:

| Condition | Tracks with coverage of at least 90 % | Share of all tracks | Median coverage (all tracks) | Preprint (at least 90 %) |
|---|---|---|---|---|
| Fast (1 % agarose), c | 121 of 168 | 72 % | 98.7 % | 112 of 144 |
| High magnification (63x), f | 120 of 189 | 63 % | 91.4 % | 52 of 165 |
| Larval (L3), i | 107 of 172 | 62 % | 96.2 % | 63 of 128 |

Tracks with at least 95 % coverage: 109 (fast), 27 (63x) and 92 (L3).

## Open issues

- **Low-agreement manual IDs.** Larval **RID** (panel h, top row) moved to its new track with only 75 % mask
  agreement. Check it in the GUI before trusting the trace (`id_transfer_report.csv`). The next lowest is larval AVAL
  at 94.6 %; all other IDs in Fig. 4 agree at 96.6 % or more.
- 63x (e) is missing BAGL and AVAR, and L3 (h) is missing BAGR. These neurons were not identified, so each of those
  rows shows one neuron of the pair.
- 63x has the weakest coverage. Its median is 91.4 %, and only 27 of 189 tracks reach 95 %. The histogram (f) peaks
  at 93-95 %, unlike the others.
- Style differs slightly from the combined figure. The panels use `panel_style`: 7 pt titles instead of 8 pt, ink-grey
  axes, and a 174 mm width instead of 180. Text is editable, so outline it in Inkscape before `\includesvg`. The ≥ and
  Δ characters otherwise go to LaTeX.
- The heatmap x ticks stop at 480 s, while the recordings run 480-495 s, as in the combined figure.
- No ground truth: coverage, heatmaps and traces remain the only evidence in the figure. For a GT-free accuracy
  estimate, see the optional `../supp_s2/extra_cross_network_proxy.svg`.

## Assembled draft (`assemble_figures.py`)

`assembled.svg` places the panel SVGs above on a 174 x 156 mm page, one Inkscape layer per panel (labelled
"<letter> <file>", holding the panel and its letter: Arial bold 8 pt, real text). Panels are not rescaled, so text
stays 7 pt. `assembled_outlined.svg` has the text converted to paths; `assembled.pdf` and `assembled.png` (300 dpi)
are previews. None of these files are committed. The layout lives in the per-figure spec in
`barlow_track/scripts/paper_scripts/revision/assemble_figures.py` (`_fig4()`): edit x / y there and rerun.
The run also reports overlapping panels, content clipped by the page, and panel content under a letter.

```bash
/home/charles/anaconda3/envs/wbfm/bin/python -m barlow_track.scripts.paper_scripts.revision.assemble_figures fig4
```

The colorbar has no letter.
