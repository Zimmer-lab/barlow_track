"""Supplementary figure on benchmark neuron motion from T1, cached coordinates and saved tracks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.cbook import boxplot_stats
from matplotlib.ticker import MaxNLocator

from barlow_track.scripts.paper_scripts.revision.gt_positions import ROUNDS, VPS, cache_is_current
from barlow_track.scripts.paper_scripts.revision.panel_style import (
    GRID, INK2, LAB_COLORS, MM, NAMES, lab_of, panel_figure, save_panel)
from barlow_track.scripts.paper_scripts.revision.t1_deformation_table import LAGS_S, MIN_POINTS, trial59_frame_counts

BASELINE = Path(ROUNDS).parent / 'revision_analysis'
OUT = Path(__file__).resolve().parents[4] / 'docs/paper/panels/supp_motion'
RECORDINGS = ['flavell_2022031603', 'flavell_2022032402', 'flavell_2022033001', 'flavell_2022033002', 'flavell',
              'zimmer_1123', 'zimmer_1128', 'zimmer_1210', 'leifer_stardist_paper',
              'samuel_137', 'samuel', 'samuel_184', 'samuel_185']
NEW = {'leifer_stardist_paper', 'samuel_185'}
LABS = ['Flavell', 'Zimmer', 'Leifer', 'Samuel']
MARKERS = {'Flavell': 's', 'Zimmer': 'o', 'Leifer': 'D', 'Samuel': '^'}  # fig3_panels.MARKERS
LAGS = ['1vol', '1s', '10s', '60s']
STYLES = ['-', '--', ':', '-.', (0, (4, 1, 1, 1, 1, 1))]


def recording_id(rec):
    return NAMES[rec].split(' ', 1)[1]


def pooled_accuracy(rec, frames, t1, records, rounds):
    """Pool correct/total within the original T1 volume split. Verify each network on the entire recording."""
    eligible = np.isfinite(frames.d_novel) & np.isfinite(frames.acc_t59)
    # T1 uses the upper bin at an edge, including ties at the 90th percentile.
    top = eligible & (frames.d_novel >= np.percentile(frames.d_novel[eligible], 90))
    rest = eligible & ~top
    if top.sum() != t1['n_top'] or eligible.sum() != t1['n_scored']:
        raise ValueError(f'{rec}: different volumes from the T1 split')

    hits = []
    totals = None
    record_scores = []
    for path, correct, total in trial59_frame_counts(rec, rounds):
        record = records[path.stem]
        # Leifer panel d uses the paper full-points reference, checked per run by trial59_frame_counts against
        # leifer_full_points.csv (rows keyed on the current fate table and strict GT). No JSONL check for Leifer:
        # the track file's embedded gt / pred_matched and the record both come from the evaluation run's GT, so
        # they agree with each other even after the GT is regenerated (2026-12-11) and would pass on stale data.
        if rec == 'leifer_stardist_paper':
            record_scores.append(np.nan)  # the record's assigned-click accuracy is on the evaluation run's GT
        else:
            n_correct, n_total = correct.sum(), total.sum()
            if n_total != record['total'] or not np.isclose(n_correct / n_total, record['accuracy'], rtol=0,
                                                            atol=1e-12):
                raise ValueError(f'{path}: counts disagree with the v2 record')
            record_scores.append(record['accuracy'])
        if not total.index.is_unique or not total[total > 0].index.isin(frames.index).all():
            raise ValueError(f'{path}: scored frames do not align with T1')
        total = total.reindex(frames.index, fill_value=0)
        if totals is not None and not total.equals(totals):
            raise ValueError(f'{path}: per-volume denominators differ across networks')
        totals = total
        hits.append(correct.reindex(frames.index, fill_value=0))
    if not hits or len(hits) != t1['n_replicates']:
        raise ValueError(f'{rec}: expected {t1["n_replicates"]} networks, got {len(hits)}')
    correct = pd.concat(hits, axis=1).sum(axis=1)
    np.testing.assert_allclose(correct / (len(hits) * totals.replace(0, np.nan)), frames.acc_t59,
                               rtol=0, atol=1e-12, err_msg=f'{rec}: per-volume scores differ from T1')
    out = {'acc_v2_record_mean': np.mean(record_scores)}
    for name, mask in [('rest', rest), ('top_decile', top)]:
        value = frames.loc[mask, 'acc_t59'].mean()
        if abs(value - t1[f'acc_{name}']) > .0000500001:
            raise ValueError(f'{rec}: equal-volume {name} differs from the original T1 result')
        out[f'equal_volume_acc_{name}'] = value
    out['equal_volume_drop_top_decile_pt'] = 100 * (out['equal_volume_acc_rest'] - out['equal_volume_acc_top_decile'])
    for name, mask in [('overall', slice(None)), ('rest', rest), ('top_decile', top)]:
        n = int(totals.loc[mask].sum())
        c = int(correct.loc[mask].sum())
        out[f'annotations_{name}'] = n
        out[f'correct_{name}_all_runs'] = c
        out[f'pooled_acc_{name}'] = c / (n * len(hits))
    out['pooled_drop_top_decile_pt'] = 100 * (out['pooled_acc_rest'] - out['pooled_acc_top_decile'])
    return out


def numbers(baseline, new, rounds=ROUNDS):
    from barlow_track.utils.utils_ground_truth import read_results_by_tag
    rows = []
    records = {}
    for rd in ['round_shared_v1', 'round_sens_recipe_reps_samuel_185']:
        records.update(read_results_by_tag(Path(rounds) / rd / 'exp_results_v2.jsonl'))
    for folder, labels in [(baseline, set(RECORDINGS) - NEW), (new, NEW)]:
        def table(name):
            t = pd.read_csv(folder / f't1_{name}.tsv', sep='\t')
            return t.loc[t.lab.isin(labels)]

        dataset = table('dataset_table').set_index('lab', verify_integrity=True)
        summary = table('decile_summary').query('score == "d_novel"').set_index('lab', verify_integrity=True)
        deciles = table('deciles').query('score == "d_novel"').set_index(['lab', 'decile'], verify_integrity=True)
        for rec in sorted(labels):
            row = dataset.loc[rec].to_dict()
            row.update(summary.loc[rec].drop('score').to_dict())
            row.update(recording=rec, n_scored=int(deciles.loc[rec].n_frames.sum()),
                       n_top=int(deciles.loc[(rec, 10), 'n_frames']))
            frames = pd.read_csv(folder / f't1_frames_{rec}.tsv', sep='\t').set_index('frame', verify_integrity=True)
            row.update(pooled_accuracy(rec, frames, row, records, rounds))
            for col in ('acc_rest', 'acc_top_decile', 'drop_top_decile_pt'):
                del row[col]  # The two accuracy definitions have explicit names in numbers.csv.
            cache = folder / 'cache'
            if not cache_is_current(rec, cache):  # e.g. Leifer caches from before the 2026-12-11 voxel-size fix
                raise ValueError(f'{rec}: T1 cache in {cache} predates the current z scale or GT; rerun T1')
            with (cache / f'detection_nn_{rec}.json').open() as f:
                nn = json.load(f)
            with np.load(cache / f'gt_positions_{rec}.npz') as f:
                pos, index = f['pos'], f['index']
            if not np.all(np.diff(index) == 1) or len(index) != row['n_frames']:
                raise ValueError(f'{rec}: T1 row and position time axis disagree')
            if nn['every'] != 10 or not np.isclose(nn['nn_det'], row['nn_det_voxels'], atol=0.00005):
                raise ValueError(f'{rec}: T1 table and detection NN cache disagree')
            row['nn_det_exact'] = nn['nn_det']
            step = np.linalg.norm(np.diff(pos, axis=0), axis=-1)
            values = step[np.isfinite(step)]
            stats = boxplot_stats(values, whis=1.5)[0]
            row.update({k: stats[k] for k in ('q1', 'med', 'q3', 'whislo', 'whishi')})
            row.update(step_min=values.min(), step_max=values.max(), n_steps=len(values),
                       n_adjacent=int(np.isfinite(step).any(1).sum()), n_zero=int((values == 0).sum()),
                       median_step_nn=stats['med'] / nn['nn_det'])

            # Count the pairs that qualified for each published median. Reproduce the first sampled
            # median as a check on the seed, coordinate order, denominator and sampling convention.
            rng = np.random.default_rng([0, sum(map(ord, rec))])
            valid = np.isfinite(pos).all(-1)
            for name, lag in zip(LAGS, [1] + [round(s * VPS[rec]) for s in LAGS_S]):
                ts = rng.choice(len(pos) - lag, size=300, replace=False)
                shared = valid[ts] & valid[ts + lag]
                keep = shared.sum(1) >= MIN_POINTS
                row[f'n_pairs_{name}'] = int(keep.sum())
                row[f'n_obs_{name}'] = int(shared[keep].sum())
                if name == '1vol':
                    med = np.nanmedian(step[ts[keep]]) / nn['nn_det']
                    if not np.isclose(med, row['raw_med_1vol'], atol=0.00005):
                        raise ValueError(f'{rec}: sampled displacement {med} differs from T1')
            rows.append(row)
    data = pd.DataFrame(rows).set_index('recording', verify_integrity=True).loc[RECORDINGS]
    return data.astype({'n_frames': int, 'n_neurons': int, 'n_replicates': int})


def axes_mm(fig, left, bottom, width, height):
    w, h = fig.get_size_inches() / MM
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def recording_rows(ax, show_names):
    """Align the three boxplot axes, reserving one row for each lab and its volume rate."""
    ax.spines['left'].set_visible(False)
    ax.set_yticks([])
    offset = 0
    positions = {}
    for lab in LABS:
        group = [r for r in RECORDINGS if lab_of(r) == lab]
        if show_names:
            # Text sits in the left margin, measured in points from the axis.
            ax.annotate(f'{lab}  {VPS[group[0]]:g} Hz', (0, offset), xycoords=('axes fraction', 'data'),
                        xytext=(-3, 0), textcoords='offset points', ha='right', va='center',
                        fontsize=6.5, fontweight='bold', color=LAB_COLORS[lab])
        for rec in group:
            offset += 1
            positions[rec] = offset
            if show_names:
                ax.annotate(recording_id(rec), (0, offset), xycoords=('axes fraction', 'data'),
                            xytext=(-3, 0), textcoords='offset points', ha='right', va='center', fontsize=6)
        offset += 1.4
    ax.set_ylim(offset - .8, -.6)
    return positions


def boxes(ax, data, unit, full=False, names=False):
    positions = recording_rows(ax, names)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, linewidth=.45)
    if full:
        # Keep exact zeros visible and compress the long right tail.
        ax.set_xscale('symlog', linthresh=1, linscale=.65)
        ax.set_xticks([0, 1, 10, 100, 500])
        ax.set_xticklabels(['0', '1', '10', '100', '500'])
    for rec, row in data.iterrows():
        scale = row.nn_det_exact if unit == 'NN' else 1
        color = LAB_COLORS[lab_of(rec)]
        y = positions[rec]
        if full:
            ax.hlines(y, row.step_min, row.step_max, color=color, lw=.8)
            ax.plot([row.step_min, row.step_max], [y, y], '|', color=color, markersize=3)
            ax.plot(row.med, y, marker=MARKERS[lab_of(rec)], color=color, markersize=3)
            continue
        stats = {k: row[k] / scale for k in ('q1', 'med', 'q3', 'whislo', 'whishi')}
        ax.bxp([stats], positions=[y], vert=False, manage_ticks=False, widths=.62,
               patch_artist=True, showfliers=False, boxprops=dict(facecolor=color + '55', edgecolor=color, lw=.8),
               whiskerprops=dict(color=color, lw=.8), capprops=dict(color=color, lw=.8),
               medianprops=dict(color=color, lw=1.2))
    if not full:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    if unit == 'NN':
        ax.axvline(1, ls='--', color=INK2, lw=.7, zorder=0)
    ax.set_xlim(left=-.04 if full else 0)


def draw_steps(data, out):
    fig = panel_figure(112, 80)
    for left, width, full, title in [(22.5, 39, False, 'Consecutive volumes'),
                                      (67.5, 42, True, 'Full range')]:
        ax = axes_mm(fig, left, 11, width, 61)
        boxes(ax, data, 'voxels', full=full, names=not full)
        ax.set_title(title, loc='left')
        ax.set_xlabel('Displacement (xy voxels)')
    save_panel(fig, out, 'a_intervolume', tight=False)

    fig = panel_figure(60, 80)
    ax = axes_mm(fig, 21, 11, 37, 61)
    boxes(ax, data, 'NN', names=True)
    ax.set_title('Relative to neuron spacing', loc='left')
    ax.set_xlabel('Displacement (NN)')
    save_panel(fig, out, 'b_intervolume_nn', tight=False)


def endpoint_labels(ax, endpoints, ymax, color):
    # Separate close endpoints vertically while preserving their rank.
    gap = .117 * ymax
    ordered = sorted(endpoints)
    ys = np.maximum.accumulate([max(y, .04 * ymax) - i * gap for i, (y, _) in enumerate(ordered)])
    ys += np.arange(len(ys)) * gap
    ys += np.mean([end for end, _ in ordered]) - ys.mean()
    ys += max(0, .04 * ymax - ys[0])
    ys -= max(0, ys[-1] - .96 * ymax)
    for (end, name), y in zip(ordered, ys):
        ax.plot([3.04, 3.27], [end, y], color=color, lw=.4, clip_on=False)
        ax.text(3.31, y, name, fontsize=6, va='center', ha='left')


def draw_lags(data, out):
    fig = panel_figure(174, 76)
    x = np.arange(4)
    for prefix, bottom, ylabel in [('raw_med', 43, 'Raw motion (NN)'), ('nonrigid_med', 10, 'Residual (NN)')]:
        cols = [f'{prefix}_{name}' for name in LAGS]
        ymax = 1.09 * data[cols].to_numpy().max()
        for i, lab in enumerate(LABS):
            ax = axes_mm(fig, 11.5 + 41 * i, bottom, 27.5, 24)
            color = LAB_COLORS[lab]
            group = [r for r in data.index if lab_of(r) == lab]
            ends = []
            for j, rec in enumerate(group):
                y = data.loc[rec, cols].to_numpy(dtype=float)
                ax.plot(x, y, color=color, marker=MARKERS[lab], linestyle=STYLES[j], lw=.9,
                        markersize=2.4, markeredgewidth=.5, markerfacecolor='white')
                ends.append((y[-1], recording_id(rec)))
            ax.set(xlim=(-.13, 3.14), ylim=(0, ymax), xticks=x)
            ax.set_xticklabels(['1 vol', '1 s', '10 s', '60 s'] if prefix == 'nonrigid_med' else [])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(axis='y', color=GRID, lw=.45)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis='y', labelleft=False)
            if prefix == 'raw_med':
                ax.set_title(lab, color=color, fontweight='bold', loc='left')
            endpoint_labels(ax, ends, ymax, color)
    fig.text(.5, .012, 'Time lag', ha='center')
    save_panel(fig, out, 'c_lag', tight=False)


def draw_accuracy(data, out):
    fig = panel_figure(174, 49)
    ax = axes_mm(fig, 13, 12, 158, 29)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, lw=.45)
    delta = data.pooled_drop_top_decile_pt
    median = delta.median()
    ax.axhline(0, color=INK2, lw=.55)
    ax.axhline(median, color=INK2, lw=.7, ls='--')
    ticks = []
    for i, lab in enumerate(LABS):
        group = [r for r in data.index if lab_of(r) == lab]
        x = len(ticks) + .35 * i + np.arange(len(group))
        ticks.extend(x)
        ax.vlines(x, 0, delta.loc[group], color=LAB_COLORS[lab], lw=.9)
        ax.scatter(x, delta.loc[group], marker=MARKERS[lab], color=LAB_COLORS[lab], s=15, zorder=3)
        ax.text(x.mean(), -.27, lab, transform=ax.get_xaxis_transform(), ha='center', va='center',
                fontsize=6.5, fontweight='bold', color=LAB_COLORS[lab])
    ax.set_xticks(ticks)
    ax.set_xticklabels([recording_id(r) for r in data.index])
    ax.set_xlim(-.6, ticks[-1] + .6)
    ax.set_ylim(min(0, delta.min() * 1.14), delta.max() * 1.14)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_ylabel('Pooled accuracy drop (pp)')
    ax.set_title('Tracking in the most unusual 10% of volumes', loc='left')
    ax.set_title(f'Dashed line = recording median ({median:.2f} pp)', loc='right', fontsize=6)
    save_panel(fig, out, 'd_accuracy', tight=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--t1', type=Path, help='T1 outputs for paper-label Leifer and Samuel 185')
    source.add_argument('--numbers', type=Path, help='redraw from a saved numbers.csv')
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.numbers:
        data = pd.read_csv(args.numbers).set_index('recording', verify_integrity=True).loc[RECORDINGS]
        if 'pooled_drop_top_decile_pt' not in data:
            parser.error('This numbers table has no pooled accuracy. Rebuild it from the saved tracks with --t1.')
    else:
        data = numbers(args.baseline, args.t1)
        data.to_csv(args.out / 'numbers.csv')
    draw_steps(data, args.out)
    draw_lags(data, args.out)
    draw_accuracy(data, args.out)


if __name__ == '__main__':
    main()
