"""Draft supplementary table and boxplot: untrained vs trained network x label propagation vs HDBSCAN (R1.M5).

Reads the rounds that untrained_clustering_report.py reads (untrained: round_sens_untrained_<label>, the trial 59
recipe at epochs 0, 5 initialisations; trained: trial 59 and its replicates in round_shared_v1, 5 seeds on the
held-out recordings and 1 network on the tuning ones). Label propagation is v2; HDBSCAN is the default setting
(min_cluster_size 0.5, min_samples 0.02) without per-volume exclusivity, as in Methods and R2.3.

Writes to docs/paper/untrained_tracker/:
    per_network.csv        one row per network x tracker (accuracy %)
    summary.csv            per recording: mean, SD, n of each cell
    table_untrained.tex    supplementary table body (paste into the paper repo)
    figure_untrained.svg / .png   draft boxplot

    python -m barlow_track.scripts.paper_scripts.revision.untrained_tracker_figure [--out docs/paper/untrained_tracker]
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from barlow_track.scripts.scratch.round_sens_src.untrained_clustering_report import (
    B, HELDOUT, TUNING, trained_accuracies, untrained_accuracies)

NAMES = {
    'zimmer_1128': 'Zimmer 1128', 'zimmer_1123': 'Zimmer 1123', 'zimmer_1210': 'Zimmer 1210',
    'leifer_stardist_paper': 'Leifer worm 1',
    'flavell': 'Flavell 03-31-01', 'flavell_2022031603': 'Flavell 03-16-03', 'flavell_2022033001': 'Flavell 03-30-01',
    'flavell_2022032402': 'Flavell 03-24-02', 'flavell_2022033002': 'Flavell 03-30-02',
    'samuel': 'Samuel 153', 'samuel_137': 'Samuel 137', 'samuel_184': 'Samuel 184',
}
# recordings not used to select trial 59 first (5 trained seeds; still GT-tuned in wk2-wk3, see caption), then the
# six it was selected on (1 trained network); within each, by lab
ORDER = ['zimmer_1128', 'leifer_stardist_paper', 'flavell', 'flavell_2022031603', 'flavell_2022033001', 'samuel',
         'zimmer_1123', 'zimmer_1210', 'flavell_2022032402', 'flavell_2022033002', 'samuel_137', 'samuel_184']
assert sorted(ORDER) == sorted(HELDOUT + TUNING)
TRACKERS = {'labelprop': ('exp_results.jsonl', 'v2', 'Label propagation'),
            'hdbscan': ('exp_results_global_mcs0.5_ms0.02.jsonl', 'global_mcs0.5_ms0.02', 'HDBSCAN')}
CELLS = [(net, tr) for net in ('untrained', 'trained') for tr in TRACKERS]
COLORS = {'labelprop': '#257de0', 'hdbscan': '#f47230'}  # validated default palette, categorical slots 1-2
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'


def collect(base):
    rows = []
    for label in ORDER:
        for tracker, (ufile, tname, _) in TRACKERS.items():
            for net, vals in (('untrained', untrained_accuracies(os.path.join(base, f'round_sens_untrained_{label}'),
                                                                 ufile, label)),
                              ('trained', trained_accuracies(os.path.join(base, 'round_shared_v1'), tname, label))):
                for i, v in enumerate(vals):
                    rows.append(dict(recording=label, name=NAMES[label], split='held-out' if label in HELDOUT
                                     else 'tuning', network=net, tracker=tracker, network_index=i, accuracy=100 * v))
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby(['recording', 'network', 'tracker'])['accuracy']
    s = pd.DataFrame({'mean': g.mean(), 'sd': g.std(ddof=1), 'n': g.size()}).reset_index()
    return s


def cell_text(s, label, net, tracker):
    r = s[(s.recording == label) & (s.network == net) & (s.tracker == tracker)]
    if r.empty:
        return '--'
    r = r.iloc[0]
    return f"{r['mean']:.1f}" + (f" $\\pm$ {r['sd']:.1f}" if r['n'] > 1 else '$^{\\dagger}$')


def latex_table(s):
    """Table body: recording rows, the 2 x 2 columns, equal-weight means per split."""
    lines = [r'\begin{tabular}{l|cc|cc}',
             r'    \hline',
             r'     & \multicolumn{2}{c|}{\textbf{Untrained network}} & \multicolumn{2}{c}{\textbf{Trained network}} \\',
             r'    \textbf{Recording} & Label prop. & HDBSCAN & Label prop. & HDBSCAN \\',
             r'    \hline']
    for split, labels, title in (('held-out', ORDER[:6], 'Not used to select the recipe'),
                                 ('tuning', ORDER[6:], 'Used to select the recipe')):
        lines.append(f'    \\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\')
        for label in labels:
            cells = ' & '.join(cell_text(s, label, n, t) for n, t in CELLS)
            lines.append(f'    {NAMES[label]} & {cells} \\\\')
        m = s[s.recording.isin(labels)].groupby(['network', 'tracker'])['mean'].mean()
        lines.append(f'    \\textit{{Mean}} & ' + ' & '.join(f'\\textit{{{m[(n, t)]:.1f}}}' for n, t in CELLS) + r' \\')
        lines.append(r'    \hline')
    m = s.groupby(['network', 'tracker'])['mean'].mean()
    lines.append(r'    \textbf{Mean, all 12} & ' + ' & '.join(f'\\textbf{{{m[(n, t)]:.1f}}}' for n, t in CELLS) + r' \\')
    lines += [r'    \hline', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def figure(df, s, out):
    plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'svg.fonttype': 'none',
                         'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                         'text.color': INK})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[4.2, 1]))
    offsets = dict(zip(CELLS, (-0.3, -0.1, 0.1, 0.3)))
    rng = np.random.default_rng(0)
    for x, label in enumerate(ORDER):
        for (net, tr), dx in offsets.items():
            v = df[(df.recording == label) & (df.network == net) & (df.tracker == tr)]['accuracy'].to_numpy()
            if not len(v):
                continue
            c = COLORS[tr]
            if len(v) >= 3:
                ax.boxplot(v, positions=[x + dx], widths=0.15, showfliers=False, patch_artist=True, whis=1.5,
                           boxprops=dict(facecolor=c if net == 'trained' else 'white', edgecolor=c, linewidth=1),
                           medianprops=dict(color='white' if net == 'trained' else c, linewidth=1.2),
                           whiskerprops=dict(color=c, linewidth=1), capprops=dict(color=c, linewidth=1))
            ax.scatter(x + dx + rng.uniform(-0.03, 0.03, len(v)), v, s=7, zorder=3, linewidths=0.6,
                       facecolors=c if net == 'trained' else 'white', edgecolors=c)
    ax.axvline(5.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(2.5, 101.5, 'Not used to select the recipe\n(5 trained seeds)', ha='center', va='bottom', color=INK2, fontsize=7, linespacing=1.1)
    ax.text(8.5, 101.5, 'Used to select the recipe\n(1 trained network)', ha='center', va='bottom', color=INK2, fontsize=7, linespacing=1.1)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([NAMES[l] for l in ORDER], rotation=45, ha='right')
    ax.set_ylabel('Tracking accuracy (%)')
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_ylim(30, 101)

    # (b) recording means, untrained -> trained, one line per recording and tracker
    for tr, dx in (('labelprop', -0.06), ('hdbscan', 0.06)):
        for label in ORDER:
            r = s[(s.recording == label) & (s.tracker == tr)].set_index('network')['mean']
            bx.plot([0 + dx, 1 + dx], [r['untrained'], r['trained']], color=COLORS[tr], alpha=0.35, linewidth=1)
        m = s[s.tracker == tr].groupby('network')['mean'].mean()
        bx.plot([0 + dx, 1 + dx], [m['untrained'], m['trained']], color=COLORS[tr], linewidth=2, marker='o',
                markersize=4.5, markerfacecolor='white', zorder=3)
        bx.scatter([1 + dx], [m['trained']], s=20, color=COLORS[tr], zorder=4)
    bx.set_xticks([0, 1])
    bx.set_xticklabels(['Untrained', 'Trained'])
    bx.set_xlim(-0.35, 1.35)
    bx.set_ylim(30, 101)
    bx.set_title('Recording means', color=INK2, fontsize=8)
    for a in (ax, bx):
        a.spines[['top', 'right']].set_visible(False)
        a.yaxis.grid(True, color=GRID, linewidth=0.6)
        a.set_axisbelow(True)
    handles = [Patch(facecolor=COLORS['labelprop'], edgecolor=COLORS['labelprop'], label='Label propagation'),
               Patch(facecolor=COLORS['hdbscan'], edgecolor=COLORS['hdbscan'], label='HDBSCAN'),
               Line2D([], [], marker='o', linestyle='', markerfacecolor=INK2, markeredgecolor=INK2, markersize=4,
                      label='Trained (filled)'),
               Line2D([], [], marker='o', linestyle='', markerfacecolor='white', markeredgecolor=INK2, markersize=4,
                      label='Untrained (open)')]
    ax.legend(handles=handles, loc='lower left', ncol=2, frameon=False, fontsize=7)
    for tag, a in (('a', ax), ('b', bx)):
        a.text(-0.08 if tag == 'a' else -0.3, 1.04, tag, transform=a.transAxes, fontweight='bold', fontsize=10)
    fig.tight_layout()
    for ext in ('svg', 'png'):
        fig.savefig(out / f'figure_untrained.{ext}', dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default=B)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parents[4] / 'docs/paper/untrained_tracker'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = collect(a.base)
    missing = [(l, n, t) for l in ORDER for n, t in CELLS
               if df[(df.recording == l) & (df.network == n) & (df.tracker == t)].empty]
    if missing:
        raise SystemExit(f'missing cells: {missing}')
    s = summarize(df)
    df.to_csv(out / 'per_network.csv', index=False, float_format='%.3f')
    s.to_csv(out / 'summary.csv', index=False, float_format='%.3f')
    (out / 'table_untrained.tex').write_text(latex_table(s))
    figure(df, s, out)
    print(s.pivot_table(index='recording', columns=['network', 'tracker'], values='mean').loc[ORDER].round(1))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
