"""Optional panel (not in the Fig. 4 / S2 layouts): GT-free cross-network accuracy estimate per novel condition.

cross_network.py tracked each condition with five trial-59 networks (the figure's network and replicates r1-r4: same
recipe and recording, other training seeds). Here, per condition: the 10 pairwise agreements a_ij between them
(objects on tracks covering >= 50% of the volumes, 'long' population of cross_network_proxy.py) and each network's
rank-one estimate p_i (a_ij ~ p_i p_j). The estimate is an UPPER BOUND: errors every network shares are invisible.
On the 12 benchmark recordings (round_shared_v1, cross_network_proxy_v2.jsonl) it exceeds the measured accuracy by
the per-recording mean bias drawn as a grey bar below the figure network's estimate (largest recording mean).

Reads the tracks from the cluster mount once and caches the numbers next to the panel (--refresh to recompute):

    python -m barlow_track.scripts.paper_scripts.revision.novel_conditions.proxy_panel [--out DIR] [--refresh]

Writes <out>/j_cross_network_proxy.{svg,png,csv}; default out docs/paper/panels/supp_s2/.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from barlow_track.scripts.paper_scripts.revision.novel_conditions.common import MAIN, SUPP, load_conditions
from barlow_track.scripts.paper_scripts.revision.novel_conditions.cross_network import tag

PANELS_DIR = Path(__file__).resolve().parents[5] / 'docs' / 'paper' / 'panels' / 'supp_s2'
BENCHMARK = ('/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/config_files/round_shared_v1/'
             'cross_network_proxy_v2.jsonl')
STRICT, PAPER = 'leifer_stardist_strict', 'leifer_stardist_paper'
NAME = 'j_cross_network_proxy'
REPS = [0, 1, 2, 3, 4]
SIZE_MM = (84, 50)
SHORT = dict(fast='Fast', high_mag='High mag.', larval='Larval', neuropal='Neuropal', marker='Marker')


def compute(cfg, min_cover=0.5):
    """Rows: kind 'pair' (a_ij, %), 'estimate' (p_i, %) per condition, plus kind 'bias' (benchmark, pt)."""
    from barlow_track.scripts.scratch.gt_free_proxy.cross_network_proxy import (object_labels, pair_agreement,
                                                                                 rank_one_accuracy)
    tracks = Path(cfg['output_dir']) / 'cross_network' / 'tracks'
    rows = []
    for key in MAIN + SUPP:
        objs = [object_labels(pd.read_hdf(tracks / f'{tag(key, k)}.h5', 'pred_all').values, min_cover)
                for k in REPS]
        n = len(REPS)
        agree = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(i + 1, n):
                agree[i, j] = agree[j, i] = pair_agreement(objs[i], objs[j])['long']
                rows.append(dict(kind='pair', condition=key, i=REPS[i], j=REPS[j], value=100 * agree[i, j]))
        for k, p in zip(REPS, rank_one_accuracy(agree)):
            rows.append(dict(kind='estimate', condition=key, i=k, value=100 * p))
    return pd.concat([pd.DataFrame(rows), benchmark_bias()], ignore_index=True)


def benchmark_bias():
    """kind 'bias' rows: est_long - accuracy (pt) on the 12 benchmark recordings, averaged per recording.

    The proxy jsonl stores Leifer on the strict GT; the estimate is label-free, so each Leifer network's estimate is
    paired with its paper accuracy in full points (all kept clicks; leifer_full_points.py, from its saved tracks).
    """
    from barlow_track.scripts.paper_scripts.revision.leifer_full_points import lookup
    full = lookup('tracks_v2')
    rows = []
    for line in open(BENCHMARK):
        r = json.loads(line)
        if r.get('accuracy') is None:
            continue
        lab, a = r['lab'], r['accuracy']
        if lab in (STRICT, PAPER):  # Leifer: always full points of the paper-label record's own tracks
            tag = r['tag'][:-len(lab)] + PAPER
            lab, a = PAPER, full[tag] / 100  # KeyError if a network lacks saved tracks
        rows.append(dict(lab=lab, bias=100 * (r['est_long'] - a)))
    per_rec = pd.DataFrame(rows).groupby('lab')['bias'].mean()
    return pd.DataFrame([dict(kind='bias', condition=lab, value=b) for lab, b in per_rec.items()])


def draw(df, cfg, out):
    import matplotlib
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from barlow_track.scripts.paper_scripts.revision import panel_style as ps

    bias = df[df.kind == 'bias'].set_index('condition')['value']
    mean_bias, max_bias = bias.mean(), bias.max()
    fig = ps.panel_figure(*SIZE_MM)
    w, h = SIZE_MM
    ax = fig.add_axes([12 / w, 16 / h, (w - 12 - 1) / w, (h - 16 - 2) / h])
    keys = MAIN + SUPP
    for x, key in enumerate(keys):
        pairs = df[(df.kind == 'pair') & (df.condition == key)]['value'].to_numpy()
        est = df[(df.kind == 'estimate') & (df.condition == key)].set_index('i')['value']
        ax.bar(x + 0.15, max_bias, bottom=est[0] - max_bias, width=0.12, color=ps.GRID, lw=0, zorder=0)
        ax.plot([x + 0.09, x + 0.21], [est[0] - mean_bias] * 2, color=ps.INK2, lw=0.8, zorder=1)
        jitter = np.linspace(-0.07, 0.07, len(pairs))
        ax.scatter(x - 0.2 + jitter, pairs, s=5, color='#9a9a9a', lw=0, zorder=2)
        reps = est.drop(0)
        ax.scatter(np.full(len(reps), x + 0.15), reps, s=11, facecolor='white', edgecolor=ps.INK, lw=0.6, zorder=3)
        ax.scatter([x + 0.15], [est[0]], s=11, color=ps.INK, lw=0, zorder=4)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([SHORT[k] for k in keys])
    ax.set_xlim(-0.6, len(keys) - 0.4)
    est0 = df[(df.kind == 'estimate') & (df.i == 0)]['value']
    low = min(est0.min() - max_bias, df[df.kind == 'pair']['value'].min())
    ax.set_ylim(np.floor(low) - 0.5, 100)  # the bias bars are never clipped
    ax.set_ylabel('Agreement or estimated\naccuracy (%)')
    ax.yaxis.grid(True, color=ps.GRID, lw=0.4)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], ls='', marker='o', ms=2.2, color='#9a9a9a', label='Agreement of a network pair'),
               Line2D([], [], ls='', marker='o', ms=3.2, color=ps.INK, label='Estimate, figure network'),
               Line2D([], [], ls='', marker='o', ms=3.2, mfc='white', mec=ps.INK, mew=0.6,
                      label='Estimate, replicates r1-r4'),
               Line2D([], [], color=ps.INK2, lw=0.8, label=f'Minus mean benchmark bias ({mean_bias:+.1f} pt)'),
               Patch(color=ps.GRID, label=f'Minus up to the largest ({max_bias:+.1f} pt)')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(1 / w, 0.5 / h), ncol=2, frameon=False,
               handlelength=1.2, handletextpad=0.5, labelspacing=0.4, columnspacing=1.0, borderaxespad=0)
    return ps.save_panel(fig, out, NAME, tight=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(PANELS_DIR))
    ap.add_argument('--refresh', action='store_true', help='recompute from the tracks on the cluster mount')
    a = ap.parse_args()
    cfg = load_conditions()
    csv = Path(a.out) / f'{NAME}.csv'
    if csv.exists() and not a.refresh:
        df = pd.read_csv(csv)
        df = pd.concat([df[df.kind != 'bias'], benchmark_bias()], ignore_index=True)  # bias: cheap, always fresh
        df.to_csv(csv, index=False)
    else:
        df = compute(cfg)
        os.makedirs(a.out, exist_ok=True)
        df.to_csv(csv, index=False)
    print(df[df.kind == 'estimate'].pivot(index='condition', columns='i', values='value').round(2))
    print(df[df.kind == 'pair'].groupby('condition')['value'].agg(['min', 'median', 'max']).round(2))
    b = df[df.kind == 'bias']['value']
    print(f'benchmark bias per recording: mean {b.mean():+.2f} pt, range {b.min():+.2f} to {b.max():+.2f}')
    print(f'wrote {draw(df, cfg, a.out)}')


if __name__ == '__main__':
    main()
