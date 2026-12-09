"""Draw Fig. 4 (fig_more_datasets) and Fig. S2 (supp_more_datasets) as single SVGs from figure_data.py's cache.

Layout as in the preprint: per condition a heatmap (rows clustered by correlation, as seaborn.clustermap did), stacked
traces of manually ID'd neurons with reversals shaded, and a histogram of track coverage; S2 adds the displacement and
nearest-neighbour boxplots over all conditions. Heatmaps are embedded rasters so the files stay small.

Text is written as vector outlines by default: the paper's \\includesvg (svg package, inkscapelatex) would otherwise hand
every label to LaTeX, which re-sets it in the document font and stops on non-ASCII characters (the ≥ and Δ here).
--editable_text keeps text as text, for touching a figure up in Inkscape.

    python -m barlow_track.scripts.paper_scripts.revision.novel_conditions.make_figures [--source original] [--out DIR]

Writes <out>/fig_more_datasets.svg, supp_more_datasets.svg (+ .png previews) and panel_numbers.csv. With --source new
it also writes every panel as its own SVG at its final size (editable text, panel_style.py) plus a starting layout to
docs/paper/panels/fig4/ and docs/paper/panels/supp_s2/ (--panels_dir to change, --no_panels / --panels_only).
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import cbook  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402

from barlow_track.scripts.paper_scripts.revision.novel_conditions.common import (  # noqa: E402
    BOXPLOT, MAIN, SUPP, load_conditions)

MM = 1 / 25.4
FONT = 7
D3 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
# Stacked-trace rows: (label, neurons drawn on it); a neuron's colour is its position in NEURONS (as in the preprint)
NEURONS = ['RID', 'BAGR', 'BAGL', 'RMEV', 'RMED', 'AVAR', 'AVAL']
ROWS = [('RID', ['RID']), ('BAGL/R', ['BAGR', 'BAGL']), ('RMEV/D', ['RMEV', 'RMED']), ('AVAL/R', ['AVAR', 'AVAL'])]
# Fixed per condition (Dark2, in the preprint's order), so a condition keeps its colour in every boxplot
BOX_COLORS = dict(marker='#1b9e77', neuropal='#d95f02', baseline='#7570b3', larval='#e7298a', fast='#66a61e',
                  high_mag='#e6ab02')
REVERSAL_GRAY = '#d9d9d9'
TRACE_WINDOW = (0, 300)       # seconds, as in the preprint
HEATMAP_TICKS = [120, 240, 360, 480]
HEAT_VMAX = 0.6


def style(editable_text=False):
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': FONT, 'axes.titlesize': FONT + 1, 'axes.labelsize': FONT, 'xtick.labelsize': FONT - 1,
        'ytick.labelsize': FONT - 1, 'legend.fontsize': FONT - 1, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none' if editable_text else 'path', 'savefig.dpi': 300,
    })


def load(cache, key):
    d = Path(cache) / key
    out = dict(meta=json.loads((d / 'meta.json').read_text()))
    if (d / 'heatmap.h5').exists():
        out['heat'] = pd.read_hdf(d / 'heatmap.h5')
        out['stacked'] = pd.read_hdf(d / 'stacked.h5')
        out['spans'] = pd.read_csv(d / 'behavior_spans.csv')
        out['coverage'] = pd.read_csv(d / 'coverage.csv', index_col=0)
    out['dist'] = dict(np.load(d / 'distances.npz'))
    return out


def cluster_order(df):
    """Row order of seaborn.clustermap(df.T, metric='correlation') (average linkage)."""
    x = df.T.to_numpy(dtype=float)
    x = np.where(np.isnan(x), np.nanmean(x, axis=1, keepdims=True), x)
    dist = np.nan_to_num(pdist(x, metric='correlation'), nan=1.0)
    return leaves_list(linkage(dist, method='average'))


def panel_letter(fig, ax, letter, dx=-0.045, dy=0.0):
    pos = ax.get_position()
    fig.text(pos.x0 + dx, pos.y1 + dy, letter, fontsize=FONT + 3, fontweight='bold', va='bottom', ha='left')


def draw_heatmap(ax, heat, ylabel=True):
    order = cluster_order(heat)
    data = heat.to_numpy(dtype=float).T[order]
    t = heat.index.to_numpy(dtype=float)
    im = ax.imshow(data, aspect='auto', cmap='jet', vmin=0, vmax=HEAT_VMAX, interpolation='nearest',
                   extent=[t[0], t[-1], data.shape[0], 0], rasterized=True)
    ax.set_xticks([x for x in HEATMAP_TICKS if t[0] <= x <= t[-1]])
    ax.set_yticks([])
    ax.set_xlabel('Time (s)')
    if ylabel:
        ax.set_ylabel('Neurons')
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def draw_stacked(fig, spec, stacked, spans, show_xlabel=True):
    gs = GridSpecFromSubplotSpec(len(ROWS), 1, subplot_spec=spec, hspace=0.0)
    axes = []
    for i, (label, names) in enumerate(ROWS):
        ax = fig.add_subplot(gs[i], sharex=axes[0] if axes else None)
        for s in spans.itertuples():
            if s.end >= TRACE_WINDOW[0] and s.start <= TRACE_WINDOW[1]:
                ax.axvspan(s.start, s.end, color=REVERSAL_GRAY, lw=0, zorder=0)
        drawn = False
        for n in names:
            if n in stacked.columns and stacked[n].notna().any():
                y = stacked[n]
                ax.plot(y.index, y.values, color=D3[NEURONS.index(n)], lw=0.8, zorder=2)
                drawn = True
        if not drawn:
            ax.text(0.5, 0.5, 'not identified', transform=ax.transAxes, ha='center', va='center',
                    color='0.5', style='italic', fontsize=FONT - 1)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=90, labelpad=2)
        ax.spines['left'].set_visible(True)
        if i < len(ROWS) - 1:
            ax.spines['bottom'].set_visible(False)
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
        axes.append(ax)
    axes[0].set_xlim(*TRACE_WINDOW)
    if show_xlabel:
        axes[-1].set_xlabel('Time (s)')
    return axes


def coverage_hist(ax, coverage, max_bin=100):
    """As utils_paper.plot_hist_and_accuracy: 9 log-spaced bins on [90, 100]; % of the tracks inside them."""
    pct = coverage['Percent tracked']
    bins = np.logspace(np.log10(90), np.log10(max_bin), 10)
    bins[-1] += 1e-6
    counts, edges = np.histogram(pct, bins=bins)
    ax.bar(edges[:-1], 100 * counts / max(counts.sum(), 1), width=np.diff(edges), align='edge', color='0.8',
           edgecolor='white', linewidth=0.4)
    ax.set_xscale('log')
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xticks([90, 92, 94, 96, 98, 100])
    ax.set_xticklabels(['90', '92', '94', '96', '98', '100'])
    ax.minorticks_off()
    ax.set_xlabel('Track coverage (%)')
    ax.set_ylabel('Tracks (%)')
    ax.text(1.0, 1.03, f'{counts.sum()} of {len(pct)} tracks ≥ 90%', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=FONT - 1, color='0.35')
    return dict(tracks=len(pct), tracks_ge_90=int(counts.sum()), coverage_median=float(np.median(pct)))


def condition_columns(fig, gs, keys, data, cfg, letters, colorbar=True):
    numbers, heat_axes = [], []
    for j, key in enumerate(keys):
        d, c = data[key], cfg['conditions'][key]
        ax_h = fig.add_subplot(gs[0, j])
        im = draw_heatmap(ax_h, d['heat'], ylabel=(j == 0))
        ax_h.set_title(c['label'], fontweight='bold', pad=6)
        heat_axes.append(ax_h)
        axes_t = draw_stacked(fig, gs[1, j], d['stacked'], d['spans'])
        ax_c = fig.add_subplot(gs[2, j])
        stats = coverage_hist(ax_c, d['coverage'])
        for ax, k in zip([ax_h, axes_t[0], ax_c], range(3)):
            panel_letter(fig, ax, letters[3 * j + k])
        numbers.append(dict(condition=key, label=c['label'], **stats,
                            neurons_missing=','.join(d['meta'].get('missing_neurons', []))))
    if colorbar:
        pos = heat_axes[-1].get_position()
        cax = fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.15 * pos.height, 0.012, 0.7 * pos.height])
        draw_colorbar(fig, cax, im)
    return numbers, axes_t[0]


def draw_colorbar(fig, cax, mappable, labelpad=10):
    cb = fig.colorbar(mappable, cax=cax)
    cb.set_label(r'$\Delta R/R_{20}$', rotation=270, labelpad=labelpad)
    cb.outline.set_linewidth(0.4)
    cb.set_ticks([0, 0.2, 0.4, 0.6])
    return cb


def reversal_legend(fig, ax):
    ax.legend(handles=[Patch(color=REVERSAL_GRAY, label='Backward crawling')], loc='lower right',
              bbox_to_anchor=(1.0, 1.02), frameon=False, handlelength=1.2, borderaxespad=0)


def box_panel(ax, values_by_key, cfg, ylabel, ylim):
    stats, order = {}, []
    for key, v in values_by_key.items():
        v = v[np.isfinite(v)]
        stats[key] = cbook.boxplot_stats(v, whis=1.5)[0]
        stats[key]['label'] = cfg['conditions'][key]['short']
    order = sorted(stats, key=lambda k: stats[k]['med'])
    bp = ax.bxp([stats[k] for k in order], showfliers=False, patch_artist=True, widths=0.6)
    for k, box, med in zip(order, bp['boxes'], bp['medians']):
        box.set(facecolor=BOX_COLORS[k] + '66', edgecolor=BOX_COLORS[k], linewidth=0.8)
        med.set(color=BOX_COLORS[k], linewidth=1.0)
    for i, k in enumerate(order):
        for part in ('whiskers', 'caps'):
            for line in bp[part][2 * i:2 * i + 2]:
                line.set(color=BOX_COLORS[k], linewidth=0.8)
    ax.set_xticklabels([stats[k]['label'] for k in order], rotation=90)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    return {k: dict(median=float(s['med']), q1=float(s['q1']), q3=float(s['q3'])) for k, s in stats.items()}


def fig_main(cfg, data, out):
    fig = plt.figure(figsize=(180 * MM, 175 * MM))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.15, 1.25, 0.6], hspace=0.42, wspace=0.28,
                  left=0.07, right=0.91, top=0.95, bottom=0.07)
    numbers, top_trace_ax = condition_columns(fig, gs, MAIN, data, cfg, 'abcdefghi')
    reversal_legend(fig, top_trace_ax)
    save(fig, out / 'fig_more_datasets')
    return numbers


def fig_supp(cfg, data, out):
    fig = plt.figure(figsize=(180 * MM, 200 * MM))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[2.0, 0.95], wspace=0.5, left=0.07, right=0.97, top=0.95,
                     bottom=0.12)
    gs = GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[0], height_ratios=[1.15, 1.25, 0.6], hspace=0.42,
                                 wspace=0.3)
    numbers, top_trace_ax = condition_columns(fig, gs, SUPP, data, cfg, 'abcdef')
    reversal_legend(fig, top_trace_ax)

    gb = GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.75)
    box = {}
    for i, (field, ylabel, ylim, letter) in enumerate(BOX_PANELS):
        ax = fig.add_subplot(gb[i])
        box[letter] = box_panel(ax, box_values(data, field), cfg, ylabel, ylim)
        panel_letter(fig, ax, letter, dx=-0.085)
    save(fig, out / 'supp_more_datasets')
    return numbers, box


# S2 g-i: (distances.npz field, y label, y limits, letter)
BOX_PANELS = [('displacement', 'Inter-volume displacement\n(voxels)', (0, 100), 'g'),
              ('displacement_nn', 'Inter-volume displacement\n(nearest-neighbour units)', (0, 10), 'h'),
              ('nn', 'Nearest-neighbour\ndistance (voxels)', (0, 15), 'i')]


def box_values(data, field):
    return {k: data[k]['dist'][field].ravel() for k in BOXPLOT if k in data}


# ---------------------------------------------------------------------------------------------------------------------
# Individual panels (one SVG each, final physical size, editable text) for assembly in Inkscape; see
# docs/paper/panels/{fig4,supp_s2}/README.md. Same drawing functions as the combined figures above.
# Sizes in mm: (width, height, left, right, bottom, top) = panel size and the axes' margins inside it, fixed so that
# axes line up across panels (save_panel(tight=False) keeps the size exact).
PANELS_DIR = Path(__file__).resolve().parents[5] / 'docs' / 'paper' / 'panels'
GEOM = dict(heat=(54, 50, 7, 2.5, 9, 6), traces=(54, 66, 7, 2.5, 9, 5), coverage=(54, 36, 9, 2.5, 9, 5),
            colorbar=(12, 50, 1.5, 6.5, 9 + 0.15 * 35, 6 + 0.15 * 35), box=(52, 55, 12, 1.5, 22, 4))
COL_PITCH = 54   # mm between condition columns in the layouts
ROW_Y = dict(heat=0, traces=52, coverage=120)


def _rect(kind):
    w, h, l, r, b, t = GEOM[kind]
    return [l / w, b / h, (w - l - r) / w, (h - b - t) / h]


def _panel(kind):
    from barlow_track.scripts.paper_scripts.revision import panel_style
    w, h = GEOM[kind][:2]
    return panel_style.panel_figure(w, h)


def _save_panel(fig, out_dir, name):
    from barlow_track.scripts.paper_scripts.revision import panel_style
    return panel_style.save_panel(fig, out_dir, name, tight=False)


def condition_panels(keys, data, cfg, letters, out_dir, legend_on=None):
    """Heatmap, traces and coverage panels per condition; returns ({letter: svg}, numbers)."""
    files, numbers = {}, []
    for j, key in enumerate(keys):
        d, c = data[key], cfg['conditions'][key]
        la, lb, lc = letters[3 * j:3 * j + 3]
        fig = _panel('heat')
        ax = fig.add_axes(_rect('heat'))
        draw_heatmap(ax, d['heat'], ylabel=(j == 0))
        ax.set_title(c['label'], fontweight='bold', pad=4)
        files[la] = _save_panel(fig, out_dir, f'{la}_heatmap_{key}')

        fig = _panel('traces')
        w, h, l, r, b, t = GEOM['traces']
        spec = GridSpec(1, 1, figure=fig, left=l / w, right=1 - r / w, bottom=b / h, top=1 - t / h)[0]
        axes_t = draw_stacked(fig, spec, d['stacked'], d['spans'])
        if key == legend_on:
            reversal_legend(fig, axes_t[0])
        files[lb] = _save_panel(fig, out_dir, f'{lb}_traces_{key}')

        fig = _panel('coverage')
        stats = coverage_hist(fig.add_axes(_rect('coverage')), d['coverage'])
        files[lc] = _save_panel(fig, out_dir, f'{lc}_coverage_{key}')
        numbers.append(dict(condition=key, label=c['label'], panels=f'{la}-{lc}', **stats,
                            neurons_missing=','.join(d['meta'].get('missing_neurons', []))))
    fig = _panel('colorbar')
    sm = plt.cm.ScalarMappable(cmap='jet', norm=matplotlib.colors.Normalize(0, HEAT_VMAX))
    w, h, l, r, b, t = GEOM['colorbar']
    draw_colorbar(fig, fig.add_axes([l / w, b / h, 2 / w, (h - b - t) / h]), sm, labelpad=8)
    files['colorbar'] = _save_panel(fig, out_dir, 'colorbar')
    return files, numbers


def column_placements(files, keys, letters, x0=0):
    out = []
    for j in range(len(keys)):
        for k, row in enumerate(['heat', 'traces', 'coverage']):
            letter = letters[3 * j + k]
            out.append((files[letter], x0 + j * COL_PITCH, ROW_Y[row], letter))
    return out


def render_png(svg):
    """layout.svg -> layout.png with Inkscape, if installed (the layout is for looking at, not for the paper)."""
    import subprocess
    if shutil.which('inkscape'):
        png = Path(svg).with_suffix('.png')
        subprocess.run(['inkscape', str(svg), '--export-type=png', f'--export-filename={png}', '--export-dpi=150',
                        '--export-background=white', '--export-background-opacity=1'],
                       check=False, capture_output=True)


def panels_main(cfg, data, panels_dir):
    """Fig. 4 and S2 as individual panels plus a starting layout each; returns the panel numbers."""
    from barlow_track.scripts.paper_scripts.revision.panel_style import compose_layout
    rows = []
    with plt.rc_context():
        if all(k in data for k in MAIN):
            out = Path(panels_dir) / 'fig4'
            files, n = condition_panels(MAIN, data, cfg, 'abcdefghi', out, legend_on=MAIN[-1])
            rows += [dict(figure='Fig. 4', **r) for r in n]
            place = column_placements(files, MAIN, 'abcdefghi')
            place.append((files['colorbar'], 3 * COL_PITCH, ROW_Y['heat'], None))
            compose_layout(place, out / 'layout.svg', width_mm=174, height_mm=ROW_Y['coverage'] + GEOM['coverage'][1])
            render_png(out / 'layout.svg')
            print(f'wrote {out}')
        if all(k in data for k in SUPP):
            out = Path(panels_dir) / 'supp_s2'
            files, n = condition_panels(SUPP, data, cfg, 'abcdef', out, legend_on=SUPP[-1])
            rows += [dict(figure='Fig. S2', **r) for r in n]
            place = column_placements(files, SUPP, 'abcdef')
            place.append((files['colorbar'], 2 * COL_PITCH, ROW_Y['heat'], None))
            for i, (field, ylabel, ylim, letter) in enumerate(BOX_PANELS):
                fig = _panel('box')
                ax = fig.add_axes(_rect('box'))
                stats = box_panel(ax, box_values(data, field), cfg, ylabel, ylim)
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
                svg = _save_panel(fig, out, f'{letter}_box_{field}')
                place.append((svg, 174 - GEOM['box'][0], i * (GEOM['box'][1] + 2), letter))
                rows += [dict(figure='Fig. S2', condition=k, panels=letter, **s) for k, s in stats.items()]
            height = max(ROW_Y['coverage'] + GEOM['coverage'][1], 3 * GEOM['box'][1] + 4)
            proxy = out / 'j_cross_network_proxy.svg'  # proxy_panel.py (GT-free cross-network check), if drawn
            if proxy.exists():
                place.append((proxy, 0, height + 3, 'j'))
                height += 3 + 50
            compose_layout(place, out / 'layout.svg', width_mm=174, height_mm=height)
            render_png(out / 'layout.svg')
            print(f'wrote {out}')
    if rows:
        df = pd.DataFrame(rows)
        for fig_name, sub in [('Fig. 4', 'fig4'), ('Fig. S2', 'supp_s2')]:
            part = df[df['figure'] == fig_name].dropna(axis=1, how='all')
            if len(part):
                part.to_csv(Path(panels_dir) / sub / 'panel_numbers.csv', index=False)
    return rows


def fig_compare(cfg, orig, new, out):
    """Not for the paper: preprint tracking (dashed / outline) vs re-tracked (solid / filled), per condition."""
    keys = [k for k in MAIN + SUPP if k in orig and k in new]
    height = 22 + 55 * len(keys)  # mm
    fig = plt.figure(figsize=(180 * MM, height * MM))
    gs = GridSpec(len(keys), 2, figure=fig, width_ratios=[1, 3.2], wspace=0.25, hspace=0.55, left=0.08, right=0.98,
                  top=1 - 8 / height, bottom=14 / height)
    bins = np.logspace(np.log10(90), 2, 10)
    bins[-1] += 1e-6
    for i, k in enumerate(keys):
        ax = fig.add_subplot(gs[i, 0])
        txt = []
        for src, d, kw in [('preprint', orig[k], dict(histtype='step', color='k', lw=0.8)),
                           ('revision', new[k], dict(histtype='stepfilled', color='0.75'))]:
            pct = d['coverage']['Percent tracked']
            inside = pct[(pct >= 90)]
            ax.hist(inside, bins=bins, weights=np.full(len(inside), 100 / max(len(inside), 1)), label=src, **kw)
            txt.append(f'{src}: {len(inside)}/{len(pct)}')
        ax.set_xscale('log')
        ax.set_xticks([90, 95, 100])
        ax.set_xticklabels(['90', '95', '100'])
        ax.minorticks_off()
        ax.set_xlabel('Track coverage (%)')
        ax.set_ylabel('Tracks (%)')
        ax.set_title(cfg['conditions'][k]['label'], loc='left', fontweight='bold')
        ax.text(0.02, 0.98, '\n'.join(txt), transform=ax.transAxes, va='top', fontsize=FONT - 2, color='0.3')
        if i == 0:
            fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='upper right', bbox_to_anchor=(0.98, 1.0),
                       ncol=2, fontsize=FONT - 1, title='coverage:', title_fontsize=FONT - 1)
        axes = draw_stacked(fig, gs[i, 1], new[k]['stacked'], new[k]['spans'], show_xlabel=(i == len(keys) - 1))
        for ax_t, (_, names) in zip(axes, ROWS):
            for n in names:
                if n in orig[k]['stacked'].columns:
                    y = orig[k]['stacked'][n]
                    ax_t.plot(y.index, y.values, color=D3[NEURONS.index(n)], lw=0.6, ls=(0, (2, 1.5)), alpha=0.7,
                              zorder=1)
        ids = new[k]['meta'].get('example_ids', {})
        if ids:
            axes[0].set_title('ID agreement: ' + ', '.join(f"{n} {v['agreement']:.0%}" for n, v in ids.items()),
                              loc='right', fontsize=FONT - 2, color='0.3')
    save(fig, out / 'comparison_preprint_vs_revision')


def save(fig, stem):
    """Render to local disk, then copy: many small writes to the soft-mounted /lisc share can fail mid-file."""
    with tempfile.TemporaryDirectory() as tmp:
        for suffix, kw in [('.svg', {}), ('.png', dict(dpi=200))]:
            local = Path(tmp) / (stem.name + suffix)
            fig.savefig(local, **kw)
            shutil.copyfile(local, stem.with_suffix(suffix))
    plt.close(fig)
    print(f'wrote {stem}.svg')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', choices=['new', 'original'], default='new')
    ap.add_argument('--out', help='output folder (default <output_dir>/figures/<source>)')
    ap.add_argument('--editable_text', action='store_true', help='keep SVG text as text (not for \\includesvg)')
    ap.add_argument('--panels_dir', default=None,
                    help=f'also write every panel as its own SVG (editable text, final size) to <dir>/fig4 and '
                         f'<dir>/supp_s2 (default {PANELS_DIR} for --source new; none for --source original)')
    ap.add_argument('--no_panels', action='store_true', help='only the combined figures')
    ap.add_argument('--panels_only', action='store_true', help='only the individual panels')
    a = ap.parse_args()
    cfg = load_conditions()
    cache = Path(cfg['output_dir']) / 'cache' / a.source
    out = Path(a.out or Path(cfg['output_dir']) / 'figures' / a.source)
    out.mkdir(parents=True, exist_ok=True)
    style(a.editable_text)
    data = {k: load(cache, k) for k in MAIN + SUPP + ['baseline'] if (cache / k / 'meta.json').exists()}
    missing = [k for k in MAIN + SUPP + ['baseline'] if k not in data]
    if missing:
        print(f'not cached yet: {missing}')
    panels_dir = a.panels_dir or (PANELS_DIR if a.source == 'new' else None)
    if panels_dir and not a.no_panels:
        panels_main(cfg, data, panels_dir)
        if a.panels_only:
            return
    rows = []
    if all(k in data for k in MAIN):
        rows += fig_main(cfg, data, out)
    if all(k in data for k in SUPP):
        n, box = fig_supp(cfg, data, out)
        rows += n
        for letter, per in box.items():
            for k, s in per.items():
                rows.append(dict(condition=k, panel=f'S2{letter}', **s))
    if rows:
        pd.DataFrame(rows).to_csv(out / 'panel_numbers.csv', index=False)
        print(f'wrote {out / "panel_numbers.csv"}')
    if a.source == 'new':
        orig_cache = Path(cfg['output_dir']) / 'cache' / 'original'
        orig = {k: load(orig_cache, k) for k in MAIN + SUPP if (orig_cache / k / 'meta.json').exists()}
        if any(k in data and 'stacked' in data[k] for k in orig):
            fig_compare(cfg, orig, {k: v for k, v in data.items() if 'stacked' in v}, out)


if __name__ == '__main__':
    main()
