# Supplementary tracker panels (untrained vs trained × tracker; exclusivity / HDBSCAN ablation, R1.M5 / R2.3)

Generated 2026-12-09. Each panel is one SVG with editable text, drawn at its final size, plus a 300 dpi PNG preview
(`panel_style.py`). `layout.svg` / `layout.png` is a rough 174 mm page layout for the Inkscape assembly. Panel
letters a–d are placeholders.

Regenerate (repo root, wbfm env, read-only on the cluster mount). Run in this order, because the second script reads
the first one's outputs:

```bash
export NUMBA_CACHE_DIR=/tmp/claude-1000/nb MPLCONFIGDIR=/tmp/claude-1000/mpl
PY=/home/charles/anaconda3/envs/wbfm/bin/python
$PY -m barlow_track.scripts.paper_scripts.revision.untrained_tracker_figure   # a, b (+ docs/paper/untrained_tracker/*)
$PY -m barlow_track.scripts.paper_scripts.revision.supp_tracker_figure        # c, d, numbers.csv, layout.svg
inkscape layout.svg --export-type=png --export-filename=layout.png --export-dpi=200 --export-background=white
```

## Panels

| Panel | File | Size (w × h, mm) | Data | n |
|---|---|---|---|---|
| a | `supp_untrained_boxes.svg` | 125 × 53 | untrained: `round_sens_untrained_<label>/exp_results.jsonl` (label prop. v2) and `exp_results_global_mcs0.5_ms0.02.jsonl`; trained: `round_shared_v1/exp_results_v2.jsonl`, `exp_results_global_mcs0.5_ms0.02.jsonl` (trial 59) | 12 recordings; 5 untrained initialisations each; trained 5 networks on the 6 recordings not used to select the recipe, 1 on the 6 used |
| b | `supp_untrained_means.svg` | 39 × 44 | as a, recording means | 12 recordings |
| c | `supp_t3_labelprop.svg` | 46 × 54 | `round_shared_v1/exp_results_{v2,v2_noE2,v2_noE3,v2_noexcl}.jsonl` | 12 recordings, 36 paired networks (5 seeds on six recordings, 1 on the other six; corrected 2026-12-10, was 41) |
| d | `supp_t3_hdbscan.svg` | 70 × 51 | `round_shared_v1/exp_results_{global,global_soft,global_excl_hard,global_excl}_mcs<a>_ms<b>.jsonl` vs `exp_results_v2.jsonl` | default: 12 recordings, 41 paired networks (the GT-free tuned setting is no longer drawn; its numbers stay in `numbers.csv`) |

Leifer is always the paper GT label (`leifer_stardist_paper`, "Leifer worm 1"). The strict-label cells are not used.
Panel a annotates the Zimmer 1123 case on purpose. The best untrained network (label prop.) scores **97.8**, against
**98.0** for the single trained network.

Panels c–d plot, per recording, the paired difference to full label propagation (v2): the mean over the networks
present in both variants. Dots are coloured by lab. The black bar and the number above each column are the
equal-weight mean over the 12 recordings. Column names:
- c: "Per-run step off" = `v2_noE2` (E2: each propagation run made one-label-per-volume before the sync);
  "Consensus step off" = `v2_noE3` (E3: the final consensus assignment); "Both steps off" = `v2_noexcl`.
- d: Hard = `global` (HDBSCAN hard labels, noise unlabelled, no exclusivity); Soft = `global_soft`;
  Hard + one-to-one = `global_excl_hard`; Soft + one-to-one = `global_excl`. Default = `mcs0.5_ms0.02`. Tuned = each
  recording's GT-free setting (`t3_report.gt_free_choice`, fixed before the results).

Other files: `numbers.csv` (every quotable number, with its exact comparison, median, range, and the recordings
below zero); `t3_per_recording.csv` (recording × variant: accuracy, n, paired Δ vs v2, HDBSCAN setting).

## Numbers a caption would quote (equal-weight over 12 recordings)

Panels a–b (identical to `docs/paper/untrained_tracker/caption.md`):
- Mean accuracy (untrained LP / untrained HDBSCAN / trained LP / trained HDBSCAN):
  - all 12: 87.9 / 75.4 / 97.3 / 92.9;
  - not used to select the recipe: 87.2 / 76.2 / 98.0 / 95.1;
  - used to select the recipe: 88.5 / 74.6 / 96.6 / 90.7.
- Training gain, all 12: +9.4 pt with label propagation, +17.5 pt with HDBSCAN. Not used to select the recipe:
  +10.8 / +18.9.
- Label propagation minus HDBSCAN, all 12: 12.4 pt untrained, 4.4 pt trained.
- Zimmer 1123: best untrained 97.8 vs trained 98.0 (one trained network; inside rerun noise).

Panel c (Δ vs full label propagation, mean; median; range):
- per-run step off: −0.17; −0.08; −1.9 to +0.5;
- consensus step off: −0.13; −0.11; −0.55 to +0.03;
- both off: **−1.67**; −0.82; −8.9 (Samuel 137) to +0.5 (Zimmer 1123).
- Either step alone recovers almost all of the benefit. The two steps are redundant with each other.

Panel d (Δ vs full label propagation, mean):

| | Hard | Soft | Hard + one-to-one | Soft + one-to-one |
|---|---|---|---|---|
| Default | −4.4 | −4.2 | −4.9 | −3.8 |
| GT-free tuned (1 network) | −4.9 | −4.6 | −5.3 | −4.2 |

- Label propagation with both steps off: −1.7.
- Label propagation beats every HDBSCAN cell on all 12 recordings (min +0.56 pt, Zimmer 1123 vs soft + one-to-one).
- Adding one-to-one to HDBSCAN, default (hard → hard + one-to-one): −0.49 pt, or +0.12 pt without Zimmer 1210. Not the one-to-one effect: this step also switches from HDBSCAN labels to soft memberships (2% floor).
- The one-to-one effect alone (soft → soft + one-to-one): +0.33 pt over 12 recordings, +0.36 without Zimmer 1210 (1210 itself +0.01). Quote this one.
- Zimmer 1210 is not an artefact (checked 2026-12-10: one record per variant, same embeddings, reproduced from the saved tracks). Every soft-membership variant leaves ~20k objects unlabelled, 86% of them in volumes 189–442, where memberships fall below the 2% floor (~34% there vs 74% hard HDBSCAN, 87% label propagation); outside that block 95.0–95.2 vs 96.1.
- Soft + one-to-one vs hard: +0.59 pt, or +1.28 without Zimmer 1210.

## R2.3 check (TODO §6): both numbers hold

Method: per recording, the mean over paired networks (same tag in both files) of the difference; then the mean over
the 12 recordings, equally weighted. Leifer on the paper GT.

| Reply says | Exact comparison | Recomputed | Holds? |
|---|---|---|---|
| +1.7 pt for enforcing one-to-one assignment | `v2` − `v2_noexcl` (label propagation, both assignment steps E2 + E3 on vs both off) | **+1.671** (median +0.82, range −0.53 to +8.91) | Yes, rounds to 1.7 |
| +2.7 pt for label propagation with both steps off vs default HDBSCAN | `v2_noexcl` − `global_mcs0.5_ms0.02` (hard labels, no exclusivity) | **+2.748** (median +2.00, range +0.79 to +9.92; positive on all 12) | Yes, rounds to 2.7 |

Caveats for the user to weigh (not paper text):
- The +1.7 is a skewed mean: the median is +0.8, and Samuel 137 alone contributes 0.74 pt (without it, +1.0 over 11).
  Two recordings show no benefit: Zimmer 1123 (−0.53, 1 network) and Leifer (−0.00).
- "Enforcing the constraint" means at least one of the two steps. Turning off only one costs 0.1–0.2 pt.
- Against the strongest HDBSCAN cell (soft + one-to-one), label propagation with both steps off is ahead by
  +2.2 pt at the default setting (computed from the per-recording table) and +2.46 pt at the tuned setting (rep 0; below zero on
  Flavell 03-16-03 and 03-24-02). So "+2.7 vs default HDBSCAN" is the plain-HDBSCAN comparison only.
- The reply cites "Supplementary Fig. S1d". In this draft the comparison spans panels c (the +1.7) and d (the +2.7:
  the "Label prop., both steps off" column vs the default "Hard" column, −1.7 vs −4.4). Fix the label after assembly.

## Open issues / decisions

1. **Zimmer 1210 HDBSCAN cells look like an artefact.** All three non-plain cells (soft, hard + one-to-one,
   soft + one-to-one) score about 7 pt below plain hard HDBSCAN, at both the default and the tuned setting. GT misses
   go from 5.6k to about 19k (default) and from 11k to about 27k (tuned). Even "hard + one-to-one", which should only
   remove duplicates, loses 7.3 pt. No other recording does this. The cells share the same (non-slide) embedding
   cache. The suspect is the soft-membership / 2% floor path on this recording, not the exclusivity itself. This
   single recording flips the sign of the "HDBSCAN + one-to-one" effect (−0.49 → +0.12). Check it before quoting any
   HDBSCAN-exclusivity number. It does not affect either R2.3 number.
2. The HDBSCAN cells of some networks read the non-slide embedding cache, while v2 reads `_slide`. This mismatch is
   already noted in `t3_launch.sh` (mean relative difference 2e-4). The v2 − HDBSCAN pairs are therefore same
   network, near-identical embeddings.
3. **Decided 2026-12-09: the tuned half of panel d is removed.** Tuned cells were rep 0 only (1 network per
   recording) and the GT-free rule did not help on average (tuned hard 92.4 vs default 92.9). Its numbers stay in
   `numbers.csv` and the tables below, e.g. for a caption sentence.
4. Panel d's y-axis runs to −20 for Samuel 137 (−18.8). The other recordings sit within −10. A broken axis is
   possible but not done.
5. Panel heights differ (a 53, b 44, c 54, d 51 mm) because of tight bounding boxes. Align them in Inkscape.
6. `docs/paper/untrained_tracker/caption.md` still lists only its own files. The per-panel outputs are documented
   here.

## Assembled draft (`assemble_figures.py`)

`assembled.svg` places the panel SVGs above on a 174 x 110 mm page, one Inkscape layer per panel (labelled
"<letter> <file>", holding the panel and its letter: Arial bold 8 pt, real text). Panels are not rescaled, so text
stays 7 pt. `assembled_outlined.svg` has the text converted to paths; `assembled.pdf` and `assembled.png` (300 dpi)
are previews. None of these files are committed. The layout lives in the per-figure spec in
`barlow_track/scripts/paper_scripts/revision/assemble_figures.py` (`_supp_tracker()`): edit x / y there and rerun.
The run also reports overlapping panels, content clipped by the page, and panel content under a letter.

```bash
/home/charles/anaconda3/envs/wbfm/bin/python -m barlow_track.scripts.paper_scripts.revision.assemble_figures supp_tracker
```

b is right-aligned; d is bottom-aligned with c (axes line up), its letter on the row top. Row 2 leaves ~54 mm free on the right.
