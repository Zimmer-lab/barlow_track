"""Fig. 3 (benchmark) as separate panel SVGs at final size, for assembly in Inkscape.

Reuses the loaders of figure3_benchmark.py (the one-file preview) and the shared panel_style module. Differences from
the preview: Leifer uses the paper GT (leifer_stardist_paper) wherever it is scored (example tracks, consistency,
training volumes, pooled training, and the transfer matrix: the 11 transfers onto Leifer were rescored on the paper
GT from their cached embeddings, rescore_round.py --relabel, 2026-12-09; the Leifer network was trained on the same
project, whose training never reads GT, so its transfers onto other recordings carry the strict name only). New panels:
pooled training on the six tuning recordings, and the Leifer training-volume grid inside the volume panel.

Leifer accuracies are in full points (all-kept, the paper's Leifer number; leifer_full_points.py), never the
label's jsonl accuracy: every Leifer value is looked up by tag from the saved tracks' full-points table.

Outputs (docs/paper/panels/fig3/): one SVG + PNG per panel, layout.svg/.png, numbers.csv (every plotted value with
its source tags). Run from the repo root:
    /home/charles/anaconda3/envs/wbfm/bin/python -m barlow_track.scripts.paper_scripts.revision.fig3_panels
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D

from barlow_track.scripts.paper_scripts.revision.figure3_benchmark import (
    VOLUMES, load_results, own_tag, pool_transfer, projection, scores)
from barlow_track.scripts.paper_scripts.revision.gt_positions import ROUNDS, track_accuracy
from barlow_track.scripts.paper_scripts.revision import leifer_full_points as lfp
from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_XY_UM
from barlow_track.scripts.paper_scripts.revision.panel_style import (
    INK, INK2, GRID, LAB_COLORS, MM, NAMES, NOT_SELECTED, TUNING, compose_layout, lab_of, panel_figure, save_panel)

STRICT, PAPER = 'leifer_stardist_strict', 'leifer_stardist_paper'
MIN_CONSISTENCY_PCT = 60  # panel i shows evaluations with propagation consistency >= this
_FULL = {}


def pct(rec, variant='tracks_v2'):
    """Accuracy (%) of a jsonl record; Leifer (paper label) in full points from its saved tracks (`variant` folder)."""
    if rec['lab'] == PAPER:
        if variant not in _FULL:
            _FULL[variant] = lfp.lookup(variant)
        if rec['tag'] not in _FULL[variant]:
            raise KeyError(f"no full-points score for {variant}/{rec['tag']}: save its tracks, run leifer_full_points.py")
        return _FULL[variant][rec['tag']]
    if rec['lab'] == STRICT:
        raise ValueError(f"{rec['tag']}: strict-label Leifer accuracy must not be plotted")
    return 100 * rec['accuracy']
# the 12 benchmark recordings, Leifer on the paper GT (transfers onto Leifer rescored on it)
RECORDINGS = ['zimmer_1128', 'zimmer_1123', 'zimmer_1210', PAPER,
              'flavell', 'flavell_2022031603', 'flavell_2022033001', 'flavell_2022032402', 'flavell_2022033002',
              'samuel', 'samuel_137', 'samuel_184']
EXAMPLES = ('zimmer_1128', PAPER, 'flavell', 'samuel')
MARKERS = {'Zimmer': 'o', 'Leifer': 'D', 'Flavell': 's', 'Samuel': '^'}  # secondary encoding: orange/green fail protan
POOLED_VOLUMES = (16, 64, 128, 371)
T59_IGNORE = {'num_frames', 'seed', 'project_dir', 'project_path', 'project_paths', 'wandb_name', 'visnet_z_scale'}
NUMBERS = []


def note(panel, element, recording, value, tags, x=None, n=1, label=''):
    tags = [tags] if isinstance(tags, str) else list(tags)
    NUMBERS.append(dict(panel=panel, element=element, recording=recording, x=x, value=value, n=n,
                        gt_label=label, source_tags=';'.join(tags)))


def axes_mm(fig, left, bottom, width, height):
    W, H = fig.get_figwidth() / MM, fig.get_figheight() / MM
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


def short(recording):
    """Two-line tick label: lab over recording id."""
    name = NAMES[recording].replace(' (strict)', '')
    lab, rest = name.split(' ', 1)
    return f'{lab}\n{rest}'


# ---------------------------------------------------------------- data

def check_recipe(cfg, ref, tag):
    diff = {k for k in set(cfg) | set(ref) if k not in T59_IGNORE and cfg.get(k) != ref.get(k)}
    if diff:
        raise ValueError(f'{tag}: recipe differs from trial 59 in {sorted(diff)}')


def load(root):
    shared = root / 'round_shared_v1'
    own = scores(shared / 'exp_results_v2.jsonl')
    transfer = scores(shared / 'exp_results_transfer_v2.jsonl')
    pooled = scores(root / 'round_pooled_tuning6' / 'exp_results_pooled_v2.jsonl')
    leifer_volume = scores(root / 'round_sens_volume_leifer_stardist_paper' / 'exp_results.jsonl')
    matrix, consistency_strict, sizes_preview = load_results(root)
    matrix = paper_matrix(matrix, own, transfer)
    ref = own[own_tag('zimmer_1128')]['train_config']

    # consistency vs accuracy (panel i), Leifer on the paper GT; consistency itself is label-free
    rows = []
    for rec_id in RECORDINGS:
        for trial in range(60):
            tag = own_tag(rec_id, trial)
            if tag in own:
                c = own[tag]['consistency']
                if c['labelprop'] != 'v2' or c['n_runs'] != 50:
                    raise ValueError(tag)
                if pd.notna(c['agree_mean']):
                    rows.append((rec_id, trial, 100 * c['agree_mean'], pct(own[tag]), tag))
    consistency = pd.DataFrame(rows, columns=['recording', 'trial', 'agreement', 'accuracy', 'tag'])
    key = ['recording', 'agreement', 'accuracy']
    mine = consistency[consistency.recording != PAPER][key].sort_values(key).reset_index(drop=True)  # Leifer differs
    theirs = consistency_strict[consistency_strict.recording != STRICT].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, theirs)
    if len(consistency_strict[consistency_strict.recording == STRICT]) != len(consistency[consistency.recording == PAPER]):
        raise ValueError('Leifer consistency evaluations differ between labels')

    # training volumes (panel k): the preview's grid + Leifer paper-GT round, all at the trial 59 recipe
    size = []
    for lab in TUNING:
        for tag, rec in scores(root / f'round_sens_oat_{lab}' / 'exp_results_v2.jsonl').items():
            cfg = rec['train_config']
            if rec['lab'] == lab and cfg['num_frames'] in (128, 256, 1000):
                size.append((lab, cfg['num_frames'], cfg['seed'], 100 * rec['accuracy'], tag, rec))
        for tag, rec in scores(root / f'round_sens_loss_volume_{lab}' / 'exp_results_v2.jsonl').items():
            cfg = rec['train_config']
            if rec['lab'] == lab and cfg['fusion'] == 'add' and np.isclose(cfg['lambd_obj'], .3470413003182426):
                size.append((lab, cfg['num_frames'], cfg['seed'], 100 * rec['accuracy'], tag, rec))
    for tag, rec in leifer_volume.items():
        if rec['lab'] != PAPER or rec['gt_matching'] != 'gt_valid':
            raise ValueError(tag)
        size.append((PAPER, rec['train_config']['num_frames'], rec['train_config']['seed'], pct(rec), tag, rec))
    for rec_id, *_, tag, rec in size:
        check_recipe(rec['train_config'], own[own_tag(rec_id)]['train_config'], tag)
    sizes = pd.DataFrame([s[:5] for s in size], columns=['recording', 'volumes', 'seed', 'accuracy', 'tag'])
    k4 = ['recording', 'volumes', 'seed', 'accuracy']
    pd.testing.assert_frame_equal(sizes[sizes.recording != PAPER][k4].sort_values(k4).reset_index(drop=True),
                                  sizes_preview.sort_values(k4).reset_index(drop=True))
    if sizes.duplicated(['recording', 'volumes', 'seed']).any() or len(sizes[sizes.recording == PAPER]) != 18:
        raise ValueError('Unexpected volume cells')

    # pooled training (panel l)
    prow = []
    for tag, rec in pooled.items():
        m = re.fullmatch(r'round_pooled_tuning6_trial(\d+)_on_(.+)', tag)
        trial, target = int(m.group(1)), m.group(2)
        if target == STRICT:  # pooled networks were also scored on the strict label; never plotted
            continue
        cfg = yaml.safe_load(open(root / 'round_pooled_tuning6' / f'trial_{trial}' / 'train_config.yaml'))
        if (target != rec['lab'] or cfg['num_frames'] != rec['pooled_num_frames']
                or sorted(p['label'] for p in cfg['project_paths']) != sorted(TUNING)):
            raise ValueError(tag)
        if target == PAPER and rec['gt_matching'] != 'gt_valid':
            raise ValueError(tag)
        check_recipe(rec['train_config'], ref, tag)  # pooled: one crop size for all six (z 8, as Zimmer/Samuel)
        prow.append((target, trial, cfg['num_frames'], cfg['seed'], pct(rec), tag))
    pooled = pd.DataFrame(prow, columns=['recording', 'trial', 'volumes', 'seed', 'accuracy', 'tag'])
    if len(pooled) != 144 or (pooled.groupby(['recording', 'volumes']).size() != 3).any():
        raise ValueError('Unexpected pooled cells')

    own59 = {}
    for rec_id in RECORDINGS:
        tags = [t for t in own if re.fullmatch(rf'round_shared_v1_trial59(r\d)?_{rec_id}', t)]
        own59[rec_id] = (np.mean([pct(own[t]) for t in tags]), sorted(tags))
    return dict(own=own, transfer=transfer, matrix=matrix, consistency=consistency, sizes=sizes, pooled=pooled,
                own59=own59)


def transfer_tag(source, target):
    """Tag of a transfer cell; the Leifer network is recorded under the strict name (its training reads no GT)."""
    return f"transfer_t59_{STRICT if source == PAPER else source}_on_{target}"


def paper_matrix(matrix, own, transfer):
    """The preview's transfer matrix with Leifer as a test recording on the paper GT (rows and columns renamed)."""
    m = matrix.rename(index={STRICT: PAPER}, columns={STRICT: PAPER})
    for src in m.index:
        if src == PAPER:
            m.loc[src, PAPER] = pct(own[own_tag(PAPER)])
            continue
        rec = transfer[transfer_tag(src, PAPER)]
        strict = transfer[transfer_tag(src, STRICT)]  # the cell it rescores: same network and embedding
        if (rec.get('rescore_tag'), rec.get('relabel_of'), rec['gt_matching'], rec['lab']) != \
                (strict['tag'], STRICT, 'gt_valid', PAPER) or not rec['weights'].endswith(f'/{src}/resnet50.pth') \
                or (rec['weights'], rec['emb_path'], rec['visnet_z_scale']) != \
                (strict['weights'], strict['emb_path'], strict['visnet_z_scale']):
            raise ValueError(f'Unexpected paper-GT transfer metadata for {src}')
        m.loc[src, PAPER] = pct(rec, 'tracks_transfer_v2')
    if m.loc[[r for r in m.index if r != PAPER], PAPER].isna().any():
        raise ValueError('Missing paper-GT transfers onto Leifer')
    return m


def transfers_onto(data, target, sources=TUNING):
    """Single-recording transfers from tuning recordings onto target (Leifer on the paper GT)."""
    out = {}
    for src in sources:
        if src != target:
            tag = transfer_tag(src, target)
            out[src] = (pct(data['transfer'][tag], 'tracks_transfer_v2'), tag)
    return out


# ---------------------------------------------------------------- panels a-d, e-h

def panel_images(root, out, w=42, h=40):
    manifest = root.parent / 'revision_analysis/supplementary_videos/manifest.json'
    info = {r['benchmark_id']: r for r in json.loads(manifest.read_text())['recordings']}
    paths = []
    for letter, rec_id in zip('abcd', EXAMPLES):
        meta = info[STRICT if rec_id == PAPER else rec_id]  # same images for both Leifer labels
        frame = sum(meta['window_inclusive']) // 2
        proj = projection(meta, frame)
        lab = lab_of(rec_id)
        fig = panel_figure(w, h)
        aw, ah = w - 1.2, h - 5.5
        ax = axes_mm(fig, .6, .6, aw, ah)
        lo, hi = np.percentile(proj, [1, 99.85])
        ax.imshow(proj, cmap='gray_r', vmin=lo, vmax=hi, interpolation='nearest')
        # Leifer: the true 0.25 um xy (leifer_units); a manifest written before 2026-12-11 holds the project's 0.3226
        xy_um = LEIFER_XY_UM if rec_id in (STRICT, PAPER) else meta['xy_um']
        display_w = 115 / xy_um
        display_h = display_w * ah / aw
        yy, xx = np.nonzero(proj >= np.percentile(proj, 99))
        cx, cy = np.median(xx), np.median(yy)
        ih, iw = proj.shape
        left = np.clip(cx - display_w / 2, 0, iw - display_w) if iw >= display_w else (iw - display_w) / 2
        top = np.clip(cy - display_h / 2, 0, ih - display_h) if ih >= display_h else (ih - display_h) / 2
        bottom = top + display_h
        ax.set(xlim=(left, left + display_w), ylim=(bottom, top), xticks=[], yticks=[])
        x0 = left + .05 * display_w
        ax.plot([x0, x0 + 20 / xy_um], [bottom - .07 * display_h] * 2, color=INK, lw=1.2,
                solid_capstyle='butt')
        ax.text(x0 + 10 / xy_um, bottom - .1 * display_h, '20 µm', ha='center', va='bottom', fontsize=6)
        for s in ax.spines.values():
            s.set(visible=True, edgecolor=LAB_COLORS[lab], linewidth=1.2)
        fig.text(.5, 1 - 1 / h, f'{lab}', ha='center', va='top', fontsize=7, weight='bold')
        note(letter, 'max projection frame', rec_id, frame, meta['image_source'], label='image only')
        paths.append(save_panel(fig, out, f'fig3_{letter}_example_{lab.lower()}', tight=False))
    return paths


def panel_tracks(root, data, out, w=42, h=38):
    per = {}
    for rec_id in EXAMPLES:
        path = root / 'round_shared_v1/tracks_v2' / (own_tag(rec_id) + '.h5')
        correct, valid = track_accuracy(path)
        pred_all = pd.read_hdf(path, 'pred_all').reindex(index=valid.index)
        if rec_id == PAPER:  # full points per identity; coverage from the same strict-GT match of the same file
            ident = lfp.per_identity_file(path)  # the same file as the histogram, under the given root
            np.testing.assert_allclose(100 * ident.correct.sum() / ident.kept.sum(), pct(data['own'][own_tag(PAPER)]))
            acc, cov = ident.full_points, ident.coverage
        else:
            np.testing.assert_allclose(100 * correct.to_numpy().sum() / valid.to_numpy().sum(),
                                       100 * data['own'][own_tag(rec_id)]['accuracy'])
            acc = 100 * correct.sum() / valid.sum().replace(0, np.nan)
            pred = pd.read_hdf(path, 'pred_matched').reindex(index=valid.index, columns=valid.columns)
            cov = 100 * pred.notna().mean()
        keep = (cov >= 90) & acc.notna()
        per[rec_id] = (path, acc, cov, keep, 100 * pred_all.notna().mean())
    low = min(min(90, 10 * np.floor(acc[keep].min() / 10)) for _, acc, _, keep, _ in per.values())
    paths = []
    for i, (letter, rec_id) in enumerate(zip('efgh', EXAMPLES)):
        path, acc, cov, keep, all_cov = per[rec_id]
        lab = lab_of(rec_id)
        color = LAB_COLORS[lab]
        fig = panel_figure(w, h)
        hist = axes_mm(fig, 10.5, h - 10.5, w - 12, 8)
        ax = axes_mm(fig, 10.5, 7, w - 12, h - 19)
        bins = np.arange(90, 101)
        weights = np.full(len(all_cov), 100 / len(all_cov))
        counts, _, _ = hist.hist(all_cov, bins=bins, weights=weights, color='#c4c4c4', edgecolor='white', lw=.4)
        hist.set(xlim=(90, 100.2), xticks=[])
        hist.spines['bottom'].set_color(GRID)
        hist.set_yticks([0, 50, 100] if counts.max() > 50 else [0, 25, 50])
        ax.scatter(cov[keep], acc[keep], s=5, color=color, alpha=.6, edgecolor='none', marker=MARKERS[lab])
        if keep.sum() > 1 and cov[keep].nunique() > 1:
            fit = np.polyfit(cov[keep], acc[keep], 1)
            span = np.array([cov[keep].min(), cov[keep].max()])
            ax.plot(span, np.polyval(fit, span), color=INK, lw=.8)
        ax.set(xlim=(90, 100.2), ylim=(low, 101), xticks=range(90, 101, 2), xlabel='Track coverage (%)')
        if i == 0:
            ax.set_ylabel('Identity accuracy (%)')
            hist.set_ylabel('Tracks\n(%)', fontsize=6)
        else:
            ax.set_yticklabels([])
        label = 'paper GT, full points' if rec_id == PAPER else ''
        ax.text(.03, .04, f'{int(keep.sum())}/{int(acc.notna().sum())} identities', transform=ax.transAxes,
                fontsize=6, color=INK2)
        tag = own_tag(rec_id)
        for name in acc.index[keep]:
            note(letter, 'identity accuracy vs coverage', rec_id, round(acc[name], 4), tag, x=round(cov[name], 4),
                 label=label)
        for b, c in zip(bins[:-1], counts):
            note(letter, 'histogram % of all predicted tracks', rec_id, round(c, 4), tag, x=int(b), label=label)
        paths.append(save_panel(fig, out, f'fig3_{letter}_track_coverage_{lab.lower()}', tight=False))
    return paths


# ---------------------------------------------------------------- panels i, j, k

def panel_consistency(data, out, w=58, h=50):
    c = data['consistency']
    shown = c[c.agreement >= MIN_CONSISTENCY_PCT]
    fig = panel_figure(w, h)
    ax = axes_mm(fig, 10, 8, w - 12, h - 10)
    for rec_id, g in shown.groupby('recording'):
        lab = lab_of(rec_id)
        col = LAB_COLORS[lab]
        if rec_id in TUNING:
            ax.scatter(g.agreement, g.accuracy, s=5, color=col, alpha=.45, edgecolors='none', marker=MARKERS[lab])
            if g.agreement.nunique() > 1:
                span = np.array([g.agreement.min(), g.agreement.max()])
                ax.plot(span, np.polyval(np.polyfit(g.agreement, g.accuracy, 1), span), lw=.9, color=col)
        else:
            ax.scatter(g.agreement, g.accuracy, s=11, facecolors='none', edgecolors=col, linewidths=.6, zorder=3,
                       marker=MARKERS[lab])
        for r in g.itertuples():
            note('i', 'consistency vs accuracy (tuning)' if rec_id in TUNING else 'consistency vs accuracy (not used '
                 'to select)', rec_id, round(r.accuracy, 4), r.tag, x=round(r.agreement, 4),
                 label='paper GT, full points' if rec_id == PAPER else '')
    ax.set(xlabel='Propagation consistency (%)', ylabel='Accuracy (%)',
           xlim=(MIN_CONSISTENCY_PCT - .4, np.ceil(shown.agreement.max()) + .6),
           ylim=(5 * np.floor(shown.accuracy.min() / 5), 100.4))
    ax.text(.02, .98, f'{len(shown)} of {len(c)} evaluations shown', fontsize=6, color=INK2, va='top',
            transform=ax.transAxes)
    handles = [Line2D([], [], marker='o', ls='none', color=INK2, markersize=3, markerfacecolor=f, label=t)
               for f, t in [(INK2, 'Tuning (full search)'), ('none', 'Not used to select\nthe recipe (trial 59)')]]
    ax.legend(handles=handles, loc='lower right', frameon=False, handlelength=1, handletextpad=.3, fontsize=6)
    return save_panel(fig, out, 'fig3_i_consistency_vs_accuracy', tight=False), shown


def panel_transfer(data, out, w=56, h=50):
    pooled = pool_transfer(data['matrix'])
    labs = list(LAB_COLORS)
    values = pooled.pivot(index='training_lab', columns='test_lab', values='mean_accuracy_pct').loc[labs, labs]
    spread = pooled.pivot(index='training_lab', columns='test_lab', values='sd_accuracy_pct').loc[labs, labs]
    fig = panel_figure(w, h)
    ax = axes_mm(fig, 11.5, 12, 32, 32)
    cax = axes_mm(fig, 45, 12, 1.8, 32)
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('white')
    im = ax.imshow(values, cmap=cmap, vmin=np.floor(values.min().min()), vmax=np.ceil(values.max().max()))
    ticks = labs
    ax.set(xticks=range(4), yticks=range(4), xticklabels=ticks, yticklabels=ticks, xlabel='Test lab',
           ylabel='Training lab')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right', rotation_mode='anchor')
    for i, row in enumerate(values.to_numpy()):
        for j, v in enumerate(row):
            txt = f'{v:.1f}' if np.isfinite(v) else '–'
            if np.isfinite(spread.iat[i, j]):
                txt += f'\n±{spread.iat[i, j]:.1f}'
            ax.text(j, i, txt, ha='center', va='center', fontsize=6, linespacing=1.0,
                    color='white' if np.isfinite(v) and im.norm(v) < .5 else INK)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Accuracy (%)', fontsize=6, labelpad=2)
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_visible(False)
    m = data['matrix']
    for r in pooled[pooled.scored_pairs > 0].itertuples():
        tags = [transfer_tag(s, t) for s in m.index for t in m.columns
                if s != t and lab_of(s) == r.training_lab and lab_of(t) == r.test_lab]
        note('j', f'transfer mean (sd {r.sd_accuracy_pct:.4f}) {r.training_lab}->{r.test_lab}', '',
             r.mean_accuracy_pct, tags, n=r.scored_pairs,
             label='paper GT, full points' if r.test_lab == 'Leifer' else '')
    return save_panel(fig, out, 'fig3_j_transfer_by_lab', tight=False), pooled


def panel_volumes(data, out, name='fig3_k_training_volumes', labs=('Zimmer', 'Leifer', 'Flavell', 'Samuel'),
                  w=58, h=50, letter='k'):
    s = data['sizes']
    fig = panel_figure(w, h)
    ax = axes_mm(fig, 9, 8, w - 11, h - 10)
    offs = dict(zip(labs, np.linspace(-.27, .27, len(labs))))
    rng = np.random.default_rng(2026)
    for lab in labs:
        g = s[s.recording.map(lab_of) == lab]
        col = LAB_COLORS[lab]
        means = []
        for j, v in enumerate(VOLUMES):
            cell = g[g.volumes == v]
            if not len(cell):
                continue
            x = j + offs[lab] + rng.uniform(-.04, .04, len(cell))
            ax.scatter(x, cell.accuracy, s=4, color=col, alpha=.55, edgecolors='none', marker=MARKERS[lab])
            means.append((j + offs[lab], cell.accuracy.mean()))
            for r in cell.itertuples():
                note(letter, 'accuracy per recording x seed', r.recording, round(r.accuracy, 4), r.tag, x=v,
                     label='paper GT, full points' if r.recording == PAPER else '')
            note(letter, f'{lab} mean', lab, round(cell.accuracy.mean(), 4), list(cell.tag), x=v, n=len(cell),
                 label='paper GT, full points' if lab == 'Leifer' else '')
        mx, my = zip(*means)
        ax.plot(mx, my, color=col, lw=.9, marker=MARKERS[lab], markersize=3, markerfacecolor='white',
                markeredgewidth=.7, label=lab + (' (1 rec.)' if lab == 'Leifer' else ''))
    ax.set(xticks=range(len(VOLUMES)), xticklabels=VOLUMES, xlim=(-.5, len(VOLUMES) - .5),
           xlabel='Training volumes', ylabel='Accuracy (%)')
    ax.set_ylim(top=100.3)
    ax.legend(loc='lower right', frameon=False, handlelength=1.4, handletextpad=.3, fontsize=6, ncol=2,
              columnspacing=.8)
    return save_panel(fig, out, name, tight=False)


# ---------------------------------------------------------------- panel l: pooled training

def pooled_table(data):
    p = data['pooled'].groupby(['recording', 'volumes'])
    rows = []
    for rec_id in RECORDINGS:
        tr = transfers_onto(data, rec_id)
        own, own_tags = data['own59'][rec_id]
        row = dict(recording=rec_id, group='tuning' if rec_id in TUNING else 'not_selected',
                   own=own, own_n=len(own_tags), own_tags=own_tags,
                   transfer={k: v for k, v in tr.items()})
        for v in POOLED_VOLUMES:
            cell = p.get_group((rec_id, v))
            row[f'pooled{v}'] = cell.accuracy.mean()
            row[f'pooled{v}_tags'] = list(cell.tag)
        if tr:
            vals = [a for a, _ in tr.values()]
            row.update(tr_min=min(vals), tr_mean=np.mean(vals), tr_max=max(vals),
                       tr_worst=min(tr, key=lambda k: tr[k][0]), tr_best=max(tr, key=lambda k: tr[k][0]))
        rows.append(row)
    return pd.DataFrame(rows).set_index('recording')


def panel_pooled(data, out, delta=False, w=174, h=50):
    T = pooled_table(data)
    order_ns = ['zimmer_1128', PAPER, 'flavell', 'flavell_2022031603', 'flavell_2022033001', 'samuel']
    order_t = ['zimmer_1123', 'zimmer_1210', 'flavell_2022032402', 'flavell_2022033002', 'samuel_137', 'samuel_184']
    xs = {r: i for i, r in enumerate(order_ns)}
    xs.update({r: len(order_ns) + .7 + i for i, r in enumerate(order_t)})
    fig = panel_figure(w, h)
    ax = axes_mm(fig, 10, 9.5, w - 46, h - 15)
    panel = 'l_alt' if delta else 'l'
    for rec_id, x in xs.items():
        r = T.loc[rec_id]
        lab = lab_of(rec_id)
        col = LAB_COLORS[lab]
        base = r.own if delta else 0
        label = 'paper GT, full points' if rec_id == PAPER else ''
        if r.transfer:
            vals = np.array([a for a, _ in r.transfer.values()]) - base
            ax.plot([x - .2] * 2, [vals.min(), vals.max()], color='#9a9a9a', lw=.9, solid_capstyle='butt')
            ax.scatter(np.full(len(vals), x - .2), vals, s=5, color='#9a9a9a', edgecolors='none', zorder=2)
            for src, (a, tag) in r.transfer.items():
                note(panel, f'single-recording transfer from {src}', rec_id, round(a - base, 4), tag, label=label)
        ax.plot([x - .08, x + .08], [r.own - base] * 2, color=INK, lw=1.3, solid_capstyle='butt', zorder=3)
        note(panel, 'own-recording (trial 59, mean of replicates)', rec_id, round(r.own - base, 4), r.own_tags,
             n=r.own_n, label=label)
        ax.scatter([x + .22], [r.pooled16 - base], s=13, facecolors='white', edgecolors=col, linewidths=.8,
                   marker=MARKERS[lab], zorder=4)
        ax.scatter([x + .22], [r.pooled371 - base], s=13, color=col, edgecolors='none', marker=MARKERS[lab], zorder=5)
        for v in (16, 371):
            note(panel, f'pooled, {v} volumes/recording (mean of 3 seeds)', rec_id, round(r[f'pooled{v}'] - base, 4),
                 r[f'pooled{v}_tags'], n=3, label=label)
    if delta:
        ax.axhline(0, color=INK, lw=.5, zorder=1)
        ax.set_ylabel('Accuracy − own-recording (pt)')
    else:
        ax.set_ylabel('Accuracy (%)')
        ax.set_ylim(top=100)
    ax.yaxis.grid(True, color=GRID, lw=.4)
    ax.set_axisbelow(True)
    ticks = sorted(xs, key=xs.get)
    ax.set_xticks([xs[t] for t in ticks])
    ax.set_xticklabels([short(t) for t in ticks], fontsize=6, linespacing=1.0)
    ax.set_xlim(-.5, max(xs.values()) + .5)
    ax.tick_params(axis='x', length=0)
    y0, y1 = ax.get_ylim()
    sep = len(order_ns) - .15
    ax.axvline(sep, color=GRID, lw=.6)
    ax.text((len(order_ns) - 1) / 2, y1, 'Not used to select the recipe (not in pooled training set)',
            ha='center', va='bottom', fontsize=6, color=INK2)
    ax.text(len(order_ns) + .7 + 2.5, y1, 'Tuning recordings (in pooled training set)', ha='center',
            va='bottom', fontsize=6, color=INK2)
    handles = [Line2D([], [], color='#9a9a9a', marker='o', markersize=2.5, lw=.9,
                      label='Single-recording transfer\n(each tuning recording; range)'),
               Line2D([], [], color=INK, lw=1.3, label='Own-recording training\n(trial 59)'),
               Line2D([], [], color=INK2, marker='o', ls='none', markersize=3.5,
                      label='Pooled, 371 volumes/rec.'),
               Line2D([], [], color=INK2, marker='o', ls='none', markersize=3.5, markerfacecolor='white',
                      label='Pooled, 16 volumes/rec.')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=((w - 34) / w, (h - 3) / h), frameon=False,
               fontsize=6, handlelength=1.4, handletextpad=.4, labelspacing=.8)
    name = 'fig3_l_pooled_training_delta_alt' if delta else 'fig3_l_pooled_training'
    return save_panel(fig, out, name, tight=False), T


# ---------------------------------------------------------------- main

def summaries(data, T, transfer_by_lab, shown):
    lines = []
    ns = [r for r in NOT_SELECTED]
    f = lambda rows, col: T.loc[rows, col].astype(float).mean()
    for col in ('pooled371', 'pooled16', 'own', 'tr_min', 'tr_mean', 'tr_max'):
        lines.append((f'{col} mean, 6 not-selected (Leifer paper)', f(ns, col)))
    for col in ('pooled371', 'pooled16', 'pooled64', 'pooled128', 'own', 'tr_min', 'tr_mean', 'tr_max'):
        lines.append((f'{col} mean, 6 tuning', f(TUNING, col)))
    for col in ('pooled64', 'pooled128'):
        lines.append((f'{col} mean, 6 not-selected (Leifer paper)', f(ns, col)))
    return pd.DataFrame(lines, columns=['quantity', 'value_pct'])


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    data = load(root)
    placements = []
    p = panel_images(root, out)
    placements += [(s, 44 * i, 0, l) for i, (s, l) in enumerate(zip(p, 'abcd'))]
    p = panel_tracks(root, data, out)
    placements += [(s, 44 * i, 41, l) for i, (s, l) in enumerate(zip(p, 'efgh'))]
    s_i, shown = panel_consistency(data, out)
    s_j, transfer_by_lab = panel_transfer(data, out)
    s_k = panel_volumes(data, out)
    s_l, T = panel_pooled(data, out)
    panel_pooled(data, out, delta=True)
    placements += [(s_i, 0, 81, 'i'), (s_j, 59, 81, 'j'), (s_k, 116, 81, 'k'), (s_l, 0, 133, 'l')]
    compose_layout(placements, out / 'layout.svg', height_mm=185)

    nums = pd.DataFrame(NUMBERS)
    nums.to_csv(out / 'numbers.csv', index=False)
    summ = summaries(data, T, transfer_by_lab, shown)
    summ.to_csv(out / 'pooled_summary.csv', index=False)
    cols = ['group', 'own', 'own_n', 'pooled16', 'pooled64', 'pooled128', 'pooled371', 'tr_min', 'tr_mean',
            'tr_max', 'tr_worst', 'tr_best']
    T[cols].to_csv(out / 'pooled_per_recording.csv')
    pd.set_option('display.width', 220)
    print(T[cols].round(2))
    print(summ.round(2).to_string(index=False))
    print(transfer_by_lab.round(2).to_string(index=False))
    lv = data['sizes'][data['sizes'].recording == PAPER].groupby('volumes').accuracy.agg(['mean', 'min', 'max',
                                                                                          'count'])
    print('Leifer paper volumes\n', lv.round(2))
    print(len(nums), 'plotted numbers')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=Path, default=Path(ROUNDS))
    parser.add_argument('--out', type=Path, default=Path('docs/paper/panels/fig3'))
    args = parser.parse_args()
    main(args.rounds, args.out)
