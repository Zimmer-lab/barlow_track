# Fig. S2 panels (supp_more_datasets): additional novel conditions

Each panel is one SVG at its final physical size with editable text (7 pt, `panel_style.py`). Each has a PNG preview at 300 dpi.
`layout.svg` / `layout.png` is a rough starting layout at 174 x 169 mm that reproduces the current combined figure.
It has two condition columns (a-c NeuroPAL, d-f marker) and a column of boxplots (g-i).
Regenerate with `make_figures.py` (see `../fig4/README.md`).

## Panels

All sizes are width x height in mm. Data comes from `revision_analysis/novel_conditions/cache/new/<condition>/`.

| Panel | File | Size | Content | Source | n |
|---|---|---|---|---|---|
| a | `a_heatmap_neuropal.svg` | 54 x 50 | dR/R20 heatmap, rows clustered by correlation | `heatmap.h5` | 141 rows, 1666 volumes (480 s) |
| b | `b_traces_neuropal.svg` | 54 x 66 | RID, BAGL/R, RMEV/D, AVAL/R, 0-300 s, with reversals shaded | `stacked.h5`, `behavior_spans.csv` | 7 of 7 neurons |
| c | `c_coverage_neuropal.svg` | 54 x 36 | track coverage histogram, 90-100 % | `coverage.csv` | 125 of 176 tracks |
| d | `d_heatmap_marker.svg` | 54 x 50 | same as a, AVB HisCl + histamine | | 166 rows, 1667 volumes (480 s) |
| e | `e_traces_marker.svg` | 54 x 66 | same as b, with the "Backward crawling" legend | | 7 of 7 |
| f | `f_coverage_marker.svg` | 54 x 36 | same as c | | 128 of 190 tracks |
| g | `g_box_displacement.svg` | 52 x 55 | inter-volume displacement (voxels), 6 conditions | `distances.npz` | 222k-278k track-volume values per condition |
| h | `h_box_displacement_nn.svg` | 52 x 55 | displacement / the track's median NN distance | `distances.npz` | same |
| i | `i_box_nn.svg` | 52 x 55 | nearest-neighbour distance (voxels) | `distances.npz` | 227k-288k |
| (colorbar) | `colorbar.svg` | 12 x 50 | dR/R20 scale, shared by a, d | | |

The boxplots show the median, the IQR and whiskers at 1.5 IQR, with no fliers. Within each panel, conditions are
sorted by median, so the order in i differs from g and h. Each condition has a fixed colour. Baseline is the Zimmer
GT recording 2022-11-28 on its GT tracks (158 tracks), not re-tracked.

`panel_numbers.csv` holds the numbers per panel. It matches the combined figure's `panel_numbers.csv` and `meta.json`.

## Numbers a caption would quote

| Condition | Tracks with coverage of at least 90 % | Share of all tracks | Median coverage | Preprint (at least 90 %) |
|---|---|---|---|---|
| NeuroPAL, c | 125 of 176 | 71 % | 97.8 % | 119 of 151 |
| Marker (AVB HisCl), f | 128 of 190 | 67 % | 96.6 % | 107 of 179 |

Medians of the boxplots, as median [IQR]:

| Condition | g: displacement (vox) | h: displacement (NN units) | i: NN distance (vox) |
|---|---|---|---|
| Marker | 6.9 [3.2-13.6] | 0.77 [0.35-1.54] | 8.9 [7.1-10.5] |
| NeuroPAL | 13.3 [7.4-23.6] | 1.41 [0.77-2.51] | 9.1 [7.4-10.9] |
| Baseline (Zimmer GT) | 13.9 [7.6-24.2] | 1.47 [0.80-2.56] | 9.3 [7.8-11.0] |
| Larval | 15.5 [9.0-27.7] | 1.89 [1.09-3.21] | 7.9 [6.4-9.6] |
| Fast | 27.3 [14.6-48.3] | 3.16 [1.69-5.47] | 8.7 [6.8-10.3] |
| High magnification | 38.6 [21.3-65.9] | 3.83 [2.03-6.53] | 10.4 [7.8-13.1] |

## j: GT-free cross-network check (TEST_PLAN T8; in the layout since 2026-12-09)

`j_cross_network_proxy.svg` (84 x 50 mm, single column) is drawn by
`novel_conditions/proxy_panel.py`. Its numbers are cached in `j_cross_network_proxy.csv`; use `--refresh` to
recompute them from `revision_analysis/novel_conditions/cross_network/tracks/`.

Each condition was tracked by five trial-59 networks: the figure network and replicates r1-r4, which use the same
recipe and recording with other seeds. For each condition the panel shows:

- grey dots: the 10 pairwise agreements between networks, on objects of tracks covering at least 50 % of volumes.
  They range from 93.9 % to 97.8 %.
- black dot: the figure network's rank-one accuracy estimate. Open circles: the same estimate for r1-r4.
- grey bar: the figure network's estimate minus the benchmark overestimate. A tick marks the mean bias; the bar runs
  down to the largest per-recording bias.

| Condition | Figure network estimate | Five networks |
|---|---|---|
| Fast | 98.7 % | 97.9-98.8 |
| High magnification | 97.6 % | 96.9-97.9 |
| Larval | 98.0 % | 96.8-98.1 |
| NeuroPAL | 98.5 % | 97.3-98.5 |
| Marker | 97.8 % | 97.7-98.0 |

These estimates are upper bounds, because errors that all networks share are invisible to the proxy. Over the 12
benchmark recordings (round_shared_v1 `cross_network_proxy_v2.jsonl`, all networks), the proxy overestimates by
**+0.99 pt** on average (0.25 µm Leifer GT, 2026-12-16; was +1.00 / +6.4 before). That figure is the mean of the per-recording mean biases, which range from -1.1 to +6.2 pt;
the largest is Leifer (Samuel 137 +4.1, Zimmer 1210 +3.6).
- Leifer is in full points (all kept clicks, the paper's Leifer number; `leifer_full_points.py`): the proxy jsonl
  stores strict-GT accuracies, so `benchmark_bias()` pairs each Leifer network's (label-free) estimate with that
  network's full-points accuracy from its saved paper-label tracks.
- Basis decided by the user (2026-12-09): every Leifer comparison uses full points, i.e. all kept clicks including
  those with no StarDist mask (conservative). For reference only: against the label's assigned-click accuracy, Leifer
  would be +2.3 and the mean +0.66; on the strict GT, +4.7 and +0.86.
- The bias rows are recomputed on every run; the cached CSV only spares re-reading the condition tracks.

Placed as **S2 j**, single column under the S2 columns (`make_figures.py` adds it to the layout when
`j_cross_network_proxy.svg` exists, so run `proxy_panel.py` before `make_figures.py --panels_only`).

## Open issues

- **Proxy numbers versus TODO.md.** The five-network estimates span 96.8-98.8 % (larval r2 is 96.83), not 96.9. The
  mean benchmark bias is +0.99 pt, max +6.2 (Leifer, full points, 0.25 µm GT).
- **Bias reference set.** The bias uses every round_shared_v1 network, not only trial 59. Trial-59 networks alone
  overestimate Leifer by +6.5 to +6.9 pt in full points (before the 0.25 µm rescore, which lowers full-points bias by 0.1-0.25 pt) (+2.4 to +2.9 against the label's assigned-click accuracy).
- **Low-agreement manual ID.** Marker **BAGL** (panel e) moved to its new track with only 80 % mask agreement. Check
  it in the GUI. All other S2 IDs agree at 97 % or more.
- The boxplots pool track x volume values, which are not independent, so do not quote p-values. Distances are in
  voxels. The 63x project's `physical_units` still say 0.325 µm/px, the 40x value, so do not convert 63x distances
  to µm.
- The current caption (sn-article.tex) does not say that these conditions were re-tracked with the revision recipe,
  nor that the histograms show only tracks with at least 90 % coverage (TODO §6).
- Style and text outlining: see `../fig4/README.md`.

## Assembled draft (`assemble_figures.py`)

`assembled.svg` places the panel SVGs above on a 174 x 208 mm page, one Inkscape layer per panel (labelled
"<letter> <file>", holding the panel and its letter: Arial bold 8 pt, real text). Panels are not rescaled, so text
stays 7 pt. `assembled_outlined.svg` has the text converted to paths; `assembled.pdf` and `assembled.png` (300 dpi)
are previews. None of these files are committed. The layout lives in the per-figure spec in
`barlow_track/scripts/paper_scripts/revision/assemble_figures.py` (`_supp_s2()`): edit x / y there and rerun.
The run also reports overlapping panels, content clipped by the page, and panel content under a letter.

```bash
/home/charles/anaconda3/envs/wbfm/bin/python -m barlow_track.scripts.paper_scripts.revision.assemble_figures supp_s2
```

j (`j_cross_network_proxy.svg`) sits directly under the a-f columns (left-aligned, y = 158 mm), which leaves the area right of it empty;
the colorbar has no letter.
