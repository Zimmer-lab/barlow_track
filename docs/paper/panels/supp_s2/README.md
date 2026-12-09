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

## Optional panel, not in the layout: GT-free cross-network check (TEST_PLAN T8)

`extra_cross_network_proxy.svg` (84 x 50 mm, single column) is drawn by
`novel_conditions/proxy_panel.py`. Its numbers are cached in `extra_cross_network_proxy.csv`; use `--refresh` to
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
**+0.86 pt** on average. That figure is the mean of the per-recording mean biases, which range from -1.1 to +4.7 pt;
the largest is Leifer.

Suggested placement: **S2 j**, as a full-width strip under the current S2, or at the bottom of the right column with
the boxplots shortened. This is the only figure where all five conditions appear together, and it pairs with the
all-condition boxplots. If the main text quotes accuracy estimates for Fig. 4, it could instead be **Fig. 4 j**,
single column, beside a shortened coverage row.

## Open issues

- **Proxy numbers versus TODO.md.** TODO §6 says "96.9-98.8 %" and "+0.8 pt". The cached tracks give 96.8-98.8 %:
  larval r2 is 96.83, while high_mag r2 is 96.89. The current v2 jsonl gives a mean bias of +0.86 pt, which rounds to
  +0.9. The maximum of +4.7 matches.
- **Leifer label.** The +4.7 pt maximum is from `leifer_stardist_strict`, while the final paper label is
  `leifer_stardist_paper`. If Leifer is rescored under the paper GT, this bias could change.
- **Bias reference set.** The bias uses every round_shared_v1 network, not only trial 59. Trial-59 networks alone
  overestimate Leifer by +4.8 to +5.9 pt.
- **Low-agreement manual ID.** Marker **BAGL** (panel e) moved to its new track with only 80 % mask agreement. Check
  it in the GUI. All other S2 IDs agree at 97 % or more.
- The boxplots pool track x volume values, which are not independent, so do not quote p-values. Distances are in
  voxels. The 63x project's `physical_units` still say 0.325 µm/px, the 40x value, so do not convert 63x distances
  to µm.
- The current caption (sn-article.tex) does not say that these conditions were re-tracked with the revision recipe,
  nor that the histograms show only tracks with at least 90 % coverage (TODO §6).
- Style and text outlining: see `../fig4/README.md`.
