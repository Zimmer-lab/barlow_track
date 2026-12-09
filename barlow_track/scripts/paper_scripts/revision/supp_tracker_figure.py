"""Supplementary tracker panels: per-volume exclusivity ablation and HDBSCAN on the same embeddings (T3, R2.3).

Reads round_shared_v1's trial-59 rescore files, as t3_report.py does (all replicates: 5 networks on the six
recordings not used to select the recipe, 1 on the six that were). Leifer is the paper GT label
(leifer_stardist_paper), so there are 12 recordings.

Every difference is paired: per recording, the mean over the networks present in both variants of
(variant - reference), then the 12 recordings weighted equally. The GT-free tuned HDBSCAN setting is the one
t3_report.gt_free_choice picks from the rep-0 grid, so tuned cells are rep 0 only (1 network per recording) and
are paired with rep 0 of the reference.

Writes to docs/paper/panels/supp_tracker/ (panel_style: one SVG + PNG per panel at final size):
    supp_t3_labelprop.svg   label propagation with each or both one-to-one assignment steps off, minus full v2
    supp_t3_hdbscan.svg     label propagation (both steps off) and the HDBSCAN 2 x 2 at the default setting, minus v2
    t3_per_recording.csv    per recording x variant: accuracy (mean over networks), n, paired delta vs v2
    numbers.csv             every number a caption or the R2.3 reply would quote, with the exact comparison
                            (panels a-b rows from docs/paper/untrained_tracker/per_network.csv)
    layout.svg              rough page layout of all four supplementary tracker panels (with
                            untrained_tracker_figure.py's two panels, which must exist)

    python -m barlow_track.scripts.paper_scripts.revision.supp_tracker_figure [--out docs/paper/panels/supp_tracker]
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from barlow_track.scripts.paper_scripts.revision import panel_style as ps
from barlow_track.scripts.paper_scripts.revision.leifer_full_points import full_points
from barlow_track.scripts.paper_scripts.revision.t3_report import (DEFAULT, ROUND, gt_free_choice, latest,
                                                                     trial59)

ORDER = ps.NOT_SELECTED + ps.TUNING  # 12 recordings, Leifer on the paper GT
LP = {'v2_noE2': 'Per-run\nstep off', 'v2_noE3': 'Consensus\nstep off', 'v2_noexcl': 'Both\nsteps off'}
HD = {'global': 'Hard', 'global_soft': 'Soft', 'global_excl_hard': 'Hard +\none-to-one',
      'global_excl': 'Soft +\none-to-one'}
GRID = [f'_mcs{a}_ms{b}' for a in (0.25, 0.5, 0.75) for b in (0.005, 0.02, 0.05)]


def records(name):
    """{(recording, rep): accuracy in %} for trial 59 in exp_results_<name>.jsonl."""
    out = {}
    for tag, r in trial59(latest(os.path.join(ROUND, f'exp_results_{name}.jsonl')), False).items():
        rep = re.search(r'_trial59(r\d+)?_', tag).group(1) or 'r0'
        if r['lab'] == 'leifer_stardist_paper':  # full points (all kept clicks) from the saved tracks
            out[(r['lab'], rep)] = full_points(tag, f'tracks_{name}')
        else:
            out[(r['lab'], rep)] = 100 * r['accuracy']
    return out


def collect():
    """{variant: {(recording, rep): acc}}; tuned variants hold rep 0 at each recording's GT-free setting."""
    v = {'v2': records('v2'), **{k: records(k) for k in LP}, **{k: records(k + DEFAULT) for k in HD}}
    grid = {s: records('global' + s) for s in GRID}
    raw = {s: trial59(latest(os.path.join(ROUND, f'exp_results_global{s}.jsonl')), True) for s in GRID}
    tuned = {}
    for label in ORDER:
        cands = {s: r for s in GRID for r in raw[s].values() if r['lab'] == label}
        tuned[label] = gt_free_choice(cands)
    for k in HD:
        v[f'tuned_{k}'] = {}
        for label, s in tuned.items():
            src = grid[s] if k == 'global' else records(k + s)
            if (label, 'r0') in src:
                v[f'tuned_{k}'][(label, 'r0')] = src[(label, 'r0')]
    return v, tuned


def paired(v, x, y, labels=ORDER):
    """Per recording: (mean over shared networks of x - y, n)."""
    out = {}
    for label in labels:
        keys = [k for k in v[x] if k[0] == label and k in v[y]]
        out[label] = (np.mean([v[x][k] - v[y][k] for k in keys]) if keys else np.nan, len(keys))
    return out


def per_recording_table(v, tuned):
    rows = []
    for name in v:
        d = paired(v, name, 'v2')
        for label in ORDER:
            acc = [a for (l, _), a in v[name].items() if l == label]
            rows.append(dict(variant=name, recording=label, name=ps.NAMES[label], lab=ps.lab_of(label),
                             split='not_selected' if label in ps.NOT_SELECTED else 'tuning',
                             hdbscan_setting=tuned[label] if name.startswith('tuned_') else
                             (DEFAULT if name in HD else ''),
                             accuracy=np.mean(acc) if acc else np.nan, n=len(acc),
                             delta_vs_v2=d[label][0], n_paired=d[label][1]))
    return pd.DataFrame(rows)


def numbers(v, t):
    """Quotable numbers: (id, comparison, value, detail)."""
    out = []

    def add(qid, x, y, text, labels=ORDER):
        d = paired(v, x, y, labels)
        vals = np.array([d[l][0] for l in labels])
        worse = [ps.NAMES[l] for l in labels if d[l][0] < 0]
        out.append(dict(id=qid, comparison=f'{x} - {y}', recordings=len(labels),
                        value_pt=round(float(vals.mean()), 3), median_pt=round(float(np.median(vals)), 3),
                        min_pt=round(float(vals.min()), 2), max_pt=round(float(vals.max()), 2),
                        n_recordings_below_zero=int((vals < 0).sum()), below_zero='; '.join(worse),
                        description=text))
    add('R2.3_one_to_one', 'v2', 'v2_noexcl', 'label propagation, both one-to-one assignment steps on vs both off '
        '(reply: +1.7)')
    add('R2.3_lp_noexcl_vs_hdbscan', 'v2_noexcl', 'global', 'label propagation with both steps off vs default '
        'HDBSCAN (hard labels, mcs0.5_ms0.02, no exclusivity) (reply: +2.7)')
    add('lp_vs_hdbscan_default', 'v2', 'global', 'full label propagation vs default HDBSCAN')
    add('lp_step_E2', 'v2', 'v2_noE2', 'cost of turning off only the per-run step (E2)')
    add('lp_step_E3', 'v2', 'v2_noE3', 'cost of turning off only the consensus step (E3)')
    add('hdbscan_excl_alone', 'global_excl_hard', 'global', 'HDBSCAN default: adding one-to-one to hard labels')
    add('hdbscan_soft_alone', 'global_soft', 'global', 'HDBSCAN default: soft membership for every object')
    add('hdbscan_soft_excl', 'global_excl', 'global', 'HDBSCAN default: soft membership + one-to-one')
    add('lp_vs_best_hdbscan_default', 'v2', 'global_excl', 'full label propagation vs the best default HDBSCAN cell')
    add('lp_vs_hdbscan_tuned', 'v2', 'tuned_global', 'full label propagation vs GT-free tuned HDBSCAN (rep 0)')
    add('lp_vs_hdbscan_tuned_excl', 'v2', 'tuned_global_excl', 'vs tuned HDBSCAN, soft + one-to-one (rep 0)')
    add('lp_noexcl_vs_hdbscan_tuned_excl', 'v2_noexcl', 'tuned_global_excl',
        'label propagation, both steps off, vs tuned HDBSCAN soft + one-to-one (rep 0)')
    no1210 = [l for l in ORDER if l != 'zimmer_1210']
    add('hdbscan_excl_alone_without_zimmer1210', 'global_excl_hard', 'global',
        'as hdbscan_excl_alone, without Zimmer 1210 (see README open issue)', no1210)
    add('hdbscan_soft_excl_without_zimmer1210', 'global_excl', 'global',
        'as hdbscan_soft_excl, without Zimmer 1210', no1210)
    add('R2.3_one_to_one_without_samuel137', 'v2', 'v2_noexcl', 'as R2.3_one_to_one, without Samuel 137 '
        '(its largest contributor)', [l for l in ORDER if l != 'samuel_137'])
    for name in ['v2', *LP, *HD, *(f'tuned_{k}' for k in HD)]:
        m = t[t.variant == name].accuracy.mean()
        out.append(dict(id=f'mean_accuracy_{name}', comparison=name, recordings=12, value_pt=round(float(m), 3),
                        description='equal-weight mean accuracy (%) over the 12 recordings'))
    return pd.DataFrame(out)


def untrained_numbers(d):
    """Quotable numbers for panels a-b from untrained_tracker_figure.py's per_network.csv (equal-weight means)."""
    f = d / 'per_network.csv'
    if not f.exists():
        print(f'{f} missing: run untrained_tracker_figure.py first; panels a-b numbers left out')
        return pd.DataFrame()
    df = pd.read_csv(f)
    m = df.groupby(['recording', 'network', 'tracker'])['accuracy'].mean().reset_index()
    out = []
    for split, labels in (('not_selected', ps.NOT_SELECTED), ('tuning', ps.TUNING), ('all', ORDER)):
        mm = m[m.recording.isin(labels)].groupby(['network', 'tracker'])['accuracy'].mean()
        for (net, tr), val in mm.items():
            out.append(dict(id=f'untrained_tracker_mean_{split}_{net}_{tr}', comparison=f'{net} network, {tr}',
                            recordings=len(labels), value_pt=round(float(val), 3),
                            description=f'equal-weight mean accuracy (%), recordings: {split}'))
        for tr in ('labelprop', 'hdbscan'):
            gain = mm[('trained', tr)] - mm[('untrained', tr)]
            out.append(dict(id=f'training_gain_{split}_{tr}', comparison=f'trained - untrained, {tr}',
                            recordings=len(labels), value_pt=round(float(gain), 3),
                            description='equal-weight mean of recording means'))
        for net in ('untrained', 'trained'):
            gap = mm[(net, 'labelprop')] - mm[(net, 'hdbscan')]
            out.append(dict(id=f'lp_minus_hdbscan_{split}_{net}', comparison=f'labelprop - hdbscan, {net}',
                            recordings=len(labels), value_pt=round(float(gap), 3),
                            description='equal-weight mean of recording means'))
    z = df[(df.recording == 'zimmer_1123') & (df.tracker == 'labelprop')].groupby('network')['accuracy']
    out.append(dict(id='zimmer_1123_best_untrained_labelprop', comparison='max over 5 untrained networks',
                    recordings=1, value_pt=round(float(z.max()['untrained']), 3),
                    description=f"vs the single trained network {z.max()['trained']:.3f}; inside rerun noise"))
    return pd.DataFrame(out)


def _lab_legend(ax, **kw):
    h = [Line2D([], [], marker='o', linestyle='', markersize=3, markerfacecolor=c, markeredgecolor='white',
                markeredgewidth=0.3, label=lab) for lab, c in ps.LAB_COLORS.items()]
    ax.legend(handles=h, frameon=False, handletextpad=0.1, borderaxespad=0.2, columnspacing=0.6, **kw)


def _strip(ax, t, cols, ylim, label_points=()):
    """One column per variant: per-recording paired deltas vs v2 (lab colour), equal-weight mean bar and value."""
    rng = np.random.default_rng(0)
    jit = dict(zip(ORDER, rng.uniform(-0.17, 0.17, len(ORDER))))
    for x, name in enumerate(cols):
        d = t[t.variant == name].set_index('recording')['delta_vs_v2']
        for label, y in d.items():
            ax.scatter(x + jit[label], max(y, ylim[0]), s=8, color=ps.LAB_COLORS[ps.lab_of(label)], zorder=3,
                       linewidths=0.3, edgecolors='white')
        m = d.mean()
        ax.plot([x - 0.3, x + 0.3], [m, m], color=ps.INK, linewidth=1.0, zorder=4, solid_capstyle='butt')
        ax.text(x, ylim[1], f'{m:+.1f}'.replace('-', '−'), ha='center', va='bottom', fontsize=ps.FONT - 1,
                color=ps.INK)
        for label, name_pt in label_points:
            if name_pt == name:
                y = d[label]
                ax.annotate(ps.NAMES[label], xy=(x + jit[label], y), xytext=(x + jit[label] - 0.15, y),
                            va='center', ha='right', fontsize=ps.FONT - 1, color=ps.INK2)
    ax.axhline(0, color=ps.INK2, linewidth=0.6, zorder=1)
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(len(cols)))
    ax.yaxis.grid(True, color=ps.GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def panel_labelprop(t, out_dir, w_mm=50, h_mm=58):
    fig = ps.panel_figure(w_mm, h_mm)
    ax = fig.add_axes([0.25, 0.2, 0.72, 0.68])
    cols = list(LP)
    _strip(ax, t, cols, (-10, 1.5), label_points=[('samuel_137', 'v2_noexcl')])
    ax.set_xticklabels([LP[c] for c in cols])
    ax.set_ylabel('Δ accuracy vs full label propagation (pt)')
    ax.text(1, 2.6, 'Label propagation, one-to-one\nassignment steps turned off', ha='center', va='bottom',
            color=ps.INK2, fontsize=ps.FONT - 1, linespacing=1.0)
    _lab_legend(ax, loc='center left', bbox_to_anchor=(0.0, 0.47), ncol=1)
    return ps.save_panel(fig, out_dir, 'supp_t3_labelprop')


def panel_hdbscan(t, out_dir, w_mm=72, h_mm=58):
    """Label propagation with both steps off and the HDBSCAN 2 x 2 at the default setting, minus v2. The GT-free tuned
    setting was dropped from the panel (2026-12-09: it does not beat the default); its numbers stay in numbers.csv."""
    fig = ps.panel_figure(w_mm, h_mm)
    ax = fig.add_axes([10 / w_mm, 0.2, (w_mm - 11.5) / w_mm, 0.68])
    cols = ['v2_noexcl', *HD]
    ylim = (-20, 1.5)
    _strip(ax, t, cols, ylim, label_points=[('samuel_137', 'global'), ('zimmer_1210', 'global_soft')])
    ax.set_yticks(range(-20, 1, 5))
    ax.set_xticklabels(['Label prop.,\nboth steps off'] + list(HD.values()))
    ax.set_ylabel('Δ accuracy vs full label propagation (pt)')
    ax.axvline(0.5, color=ps.INK2, linewidth=0.6, linestyle=(0, (3, 3)))
    ax.text(2.5, 2.9, 'HDBSCAN, default setting', ha='center', va='bottom', color=ps.INK2, fontsize=ps.FONT - 1)
    return ps.save_panel(fig, out_dir, 'supp_t3_hdbscan')


def _size_mm(svg):
    import xml.etree.ElementTree as ET
    r = ET.parse(svg).getroot()
    return ps._mm(r.get('width')), ps._mm(r.get('height'))


def layout(out_dir, svgs):
    """Row 1: untrained boxes | means; row 2: label propagation ablation | HDBSCAN."""
    (a, b), (c, d) = svgs
    gap = 4
    wa, ha_ = _size_mm(a)
    wc, hc = _size_mm(c)
    y2 = max(ha_, _size_mm(b)[1]) + gap + 2
    place = [(a, 0, 2, 'a'), (b, wa + gap, 2, 'b'), (c, 0, y2, 'c'), (d, wc + gap, y2, 'd')]
    h = y2 + max(hc, _size_mm(d)[1]) + 1
    return ps.compose_layout(place, out_dir / 'layout.svg', width_mm=ps.WIDTH_MM['full'], height_mm=round(h, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parents[4] / 'docs/paper/panels/supp_tracker'))
    ap.add_argument('--untrained_dir', default=str(Path(__file__).resolve().parents[4] /
                                                   'docs/paper/untrained_tracker'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v, tuned = collect()
    t = per_recording_table(v, tuned)
    bad = t[(t.n == 0) | t.delta_vs_v2.isna()]
    if len(bad):
        raise SystemExit(f'missing cells:\n{bad}')
    t.to_csv(out / 't3_per_recording.csv', index=False, float_format='%.3f')
    nums = pd.concat([numbers(v, t), untrained_numbers(Path(a.untrained_dir))], ignore_index=True)
    nums.to_csv(out / 'numbers.csv', index=False)
    c = panel_labelprop(t, out)
    d = panel_hdbscan(t, out)
    ab = [out / 'supp_untrained_boxes.svg', out / 'supp_untrained_means.svg']
    if all(p.exists() for p in ab):
        print('layout ->', layout(out, [ab, [c, d]]))
    else:
        print('run untrained_tracker_figure.py first for the layout')
    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 60):
        print(t.pivot_table(index='recording', columns='variant', values='delta_vs_v2').loc[ORDER].round(2))
        print(nums[['id', 'comparison', 'value_pt', 'median_pt', 'n_recordings_below_zero']])
        print('tuned settings:', tuned)


if __name__ == '__main__':
    main()
