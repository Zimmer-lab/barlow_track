"""Supplementary training-sensitivity panels (revision; replace preprint Fig. S1e-f) and the sensitivity table.

Reads the round_sens_<round>_<label> rounds on the six tuning recordings (panel_style.TUNING): the frozen
round_shared_v1 trial 59 recipe retrained on each recording with one factor changed, scored by full-video tracking
accuracy with label propagation v2 (the paper's tracker). Nothing is trained or embedded here.

Records: exp_results_v2.jsonl (the v2 rescore) where it exists, else exp_results.jsonl when the round scored with
objective_labelprop v2 in the job; every record used must say labelprop 'v2' (asserted, so the legacy tracker can
never enter). Latest record per tag. A trial's setting is how its train_config.yaml differs from the recipe
(sensitivity_report.variant_name; the crop_depth trial at the recording's own depth is the control again).

Pairing: every trial is compared with the control trials of the same recording and the same training seed
(the recipe seed 769243397 or the two loss_volume replicate seeds); Delta = accuracy - mean of those controls
(at the recipe seed: the loss_volume control and its crop_depth repeat, as sensitivity_report.py). The noise
reference ('control, other seed') is the control at each replicate seed minus the control at the recipe seed.

Writes to docs/paper/panels/supp_sensitivity/ (--out):
    sens_augmentation.svg/.png  a  Delta per recording: drop one augmentation, keep only one   (86 x 68 mm)
    sens_architecture.svg/.png  b  Delta per recording: encoder, heads, crop                   (86 x 68 mm)
    sens_loss_volume.svg/.png   c  accuracy vs training volumes x lambda_obj, fused / image-only (174 x 56 mm)
    sens_training.svg/.png      d  Delta per recording: learning rate, epochs, matched steps     (86 x 35 mm)
    sens_modality.svg/.png      e  Delta per recording: image-only, position-only (3 seeds)      (86 x 33 mm)
    layout.svg / layout.png     rough page layout (174 mm wide) for Inkscape
    sensitivity_table.tsv       every round x setting x recording (and pooled "all"): mean, SD, n, Delta vs control

    python -m barlow_track.scripts.paper_scripts.revision.sensitivity_panels [--out docs/paper/panels/supp_sensitivity]
"""
import argparse
import glob
import json
import os
import re
import subprocess
from collections import OrderedDict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import yaml

from barlow_track.scripts.paper_scripts.revision import panel_style as ps
from barlow_track.scripts.sensitivity_report import BASE, ROUNDS, variant_name

ROUND_NAMES = ['loss_volume', 'oat', 'aug_none', 'only_affine', 'only_elastic', 'only_noise', 'matched_steps',
               'attention2', 'crop_depth', 'posonly_reps', 'affine_reps']
RECIPE_SEED = 769243397
CROP_DEPTH_RERUN = 'control (crop_depth repeat)'

# image augmentations that the only_* / aug_none rounds switch off (crop_photometric.crop_degrees_z, the per-crop
# z rotation, is off in all four; position dropout and spurious objects only in aug_none)
_A, _E, _N, _C = ('global_augment.p_global_affine=0', 'global_augment.elastic_scale=0',
                  'crop_photometric.p_noise=0', 'crop_photometric.crop_degrees_z=0')
_D, _S = 'position_augment.dropout_p=0', 'position_augment.spurious_p=0'


def _v(*parts):
    return ', '.join(sorted(parts))


# setting string -> (panel, display label); order within a panel is the row order
SETTINGS = OrderedDict([
    # a: augmentation
    ('global_augment.p_global_affine=0', ('aug', 'Global affine + flip')),
    ('global_augment.max_degrees_z=0', ('aug', 'Global z-rotation')),
    ('global_augment.elastic_scale=0', ('aug', 'Elastic deformation')),
    ('crop_photometric.p_noise=0', ('aug', 'Intensity noise')),
    ('crop_photometric.crop_degrees_z=0', ('aug', 'Per-crop z-rotation')),
    ('position_augment.dropout_p=0', ('aug', 'Keypoint dropout')),
    ('position_augment.spurious_p=0', ('aug', 'Spurious keypoints')),
    ('reaugment_each_epoch=False', ('aug', 'Fixed view pair per volume')),
    (_v(_E, _N, _C), ('aug', 'Global affine + flip')),
    (_v(_A, _N, _C), ('aug', 'Elastic deformation')),
    (_v(_A, _E, _C), ('aug', 'Intensity noise')),
    (_v(_A, _E, _N, _C, _D, _S), ('aug', 'None (keypoint jitter only)')),
    # b: architecture
    ('fusion=concat', ('arch', 'Fusion: concat (recipe add)')),
    ('position_encoder=keypoint_mlp', ('arch', 'Position encoder: keypoint MLP')),
    ('use_attention=True', ('arch', 'Self-attention, 1 layer')),
    ('self_layers=2, use_attention=True', ('arch', 'Self-attention, 2 layers')),
    ('visnet_hidden=128', ('arch', 'ViSNet hidden 128 (512)')),
    ('visnet_neighbors=8', ('arch', 'ViSNet neighbours 8 (32)')),
    ('backbone_kwargs.f_maps=2', ('arch', 'Image encoder width 2 (4)')),
    ('backbone_kwargs.f_maps=8', ('arch', 'Image encoder width 8 (4)')),
    ('embedding_dim=64', ('arch', 'Embedding 64 (512)')),
    ('embedding_dim=128', ('arch', 'Embedding 128 (512)')),
    ('embedding_dim=1024', ('arch', 'Embedding 1024 (512)')),
    ('projector_final=128', ('arch', 'Projector out 128 (512)')),
    ('projector_final=2048', ('arch', 'Projector out 2048 (512)')),
    ('target_sz_xy=32', ('arch', 'Crop xy 32 (64)')),
    ('target_sz_xy=48', ('arch', 'Crop xy 48 (64)')),
    ('target_sz_z=16', ('arch', 'Crop depth: other')),  # 16 on Zimmer/Samuel (recipe 8)
    ('target_sz_z=8', ('arch', 'Crop depth: other')),  # 8 on Flavell (recipe 16)
    # d: optimisation and training length
    ('lr=7.22e-06', ('train', 'Learning rate \u00d70.3')),
    ('lr=7.22e-05', ('train', 'Learning rate \u00d73')),
    ('epochs=10', ('train', '10 epochs (30)')),
    ('epochs=60', ('train', '60 epochs (30)')),
    ('num_frames=64', ('train', '64 volumes, 30 epochs')),
    ('epochs=174, num_frames=64', ('train', '64 volumes, 174 epochs')),
    # e: input modality (3 seeds each)
    ('fusion=visual_only', ('modality', 'Image only')),
    ('fusion=position_only', ('modality', 'Position only')),
])
AUG_GROUPS = [('Drop one', ['Global affine + flip', 'Global z-rotation', 'Elastic deformation', 'Intensity noise',
                            'Per-crop z-rotation', 'Keypoint dropout', 'Spurious keypoints',
                            'Fixed view pair per volume']),
              ('Keep only', ['Global affine + flip', 'Elastic deformation', 'Intensity noise',
                             'None (keypoint jitter only)'])]
ONLY_ROUNDS = {'only_affine', 'only_elastic', 'only_noise', 'aug_none'}
# recordings: lab colour, marker by recording within a lab
MARKERS = {'zimmer_1123': 'o', 'zimmer_1210': '^', 'flavell_2022032402': 'o', 'flavell_2022033002': '^',
           'samuel_137': 'o', 'samuel_184': '^'}
LAMBDA_COLORS = {0.0: '#9ec5f0', 0.347: '#257de0', 1.0: '#0b3d7a'}  # one hue, light -> dark


# ----------------------------------------------------------------------------------------------------------- data

def _latest(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('tag'):
                out[r['tag']] = r
    return out


def records_file(d):
    """The v2 records of a round directory: the rescore if present, else the job's own when it scored with v2."""
    v2 = os.path.join(d, 'exp_results_v2.jsonl')
    if os.path.exists(v2):
        return v2
    tmpl = os.path.join(d, 'hyperparameter_search_template.yaml')
    if os.path.exists(tmpl) and (yaml.safe_load(open(tmpl)) or {}).get('objective_labelprop') == 'v2':
        return os.path.join(d, 'exp_results.jsonl')
    return None


def collect(rounds_dir=ROUNDS, labels=ps.TUNING):
    """One row per scored trial: round, label, trial, setting, seed, accuracy (v2 only). Also unscored trials."""
    base = yaml.safe_load(open(BASE))
    rows, unscored = [], []
    for rnd in ROUND_NAMES:
        for label in labels:
            d = os.path.join(rounds_dir, f'round_sens_{rnd}_{label}')
            f = records_file(d)
            if f is None:
                unscored.append((rnd, label, 'no v2 records'))
                continue
            recs = _latest(f)
            for cfg_path in sorted(glob.glob(os.path.join(d, 'trial_*', 'train_config.yaml'))):
                trial = int(re.search(r'trial_(\d+)', cfg_path).group(1))
                tag = f'round_sens_{rnd}_{label}_trial{trial}_{label}'
                cfg = yaml.safe_load(open(cfg_path))
                setting = variant_name(cfg, base, label)
                r = recs.get(tag)
                if r is None or r.get('accuracy') is None:
                    unscored.append((rnd, label, f'trial_{trial} ({setting or "control"})'))
                    continue
                assert r.get('labelprop') == 'v2', (f, tag, r.get('labelprop'))
                rows.append(dict(round=rnd, label=label, trial=trial, seed=int(cfg['seed']), setting=setting,
                                 accuracy=float(r['accuracy']), source=os.path.basename(f)))
    df = pd.DataFrame(rows)
    # the crop_depth trial at the recording's own depth repeats the control with the recipe seed
    df.loc[(df['round'] == 'crop_depth') & (df.setting == ''), 'setting'] = CROP_DEPTH_RERUN
    return df, unscored


def pair(df):
    """Add ctrl (mean control accuracy of the same recording and seed) and delta_pt = 100 * (accuracy - ctrl)."""
    is_ctrl = df.setting.isin(['', CROP_DEPTH_RERUN])
    ctrl = df[is_ctrl].groupby(['label', 'seed']).accuracy.mean()
    lv0 = df[(df.setting == '') & (df.seed == RECIPE_SEED)].groupby('label').accuracy.mean()
    df = df.copy()
    df['ctrl'] = [ctrl.get((l, s), np.nan) for l, s in zip(df.label, df.seed)]
    # the reruns are compared with the loss_volume control alone, the replicate seeds with the recipe-seed control
    m = df.setting == CROP_DEPTH_RERUN
    df.loc[m, 'ctrl'] = df.loc[m, 'label'].map(lv0)
    m = (df.setting == '') & (df.seed != RECIPE_SEED)
    df.loc[m, 'ctrl'] = df.loc[m, 'label'].map(lambda l: ctrl.get((l, RECIPE_SEED), np.nan))
    m = (df.setting == '') & (df.seed == RECIPE_SEED)
    df.loc[m, 'ctrl'] = np.nan
    df['delta_pt'] = 100 * (df.accuracy - df.ctrl)
    return df


def setting_label(rnd, setting):
    if setting == '':
        return 'Control (recipe)'
    if setting == CROP_DEPTH_RERUN:
        return 'Control, same seed rerun'
    lab = SETTINGS.get(setting, (None, None))[1]
    if lab is None:
        return setting
    if rnd in ONLY_ROUNDS:
        return 'Only: ' + lab if not lab.startswith('None') else 'Augmentation: ' + lab
    if setting == _A or setting in ('global_augment.max_degrees_z=0', 'global_augment.elastic_scale=0',
                                    'crop_photometric.p_noise=0', 'crop_photometric.crop_degrees_z=0', _D, _S):
        return 'No ' + lab[0].lower() + lab[1:]
    return lab


def table(df):
    """Every round x setting x recording: accuracy mean / SD / n, and Delta vs the paired control."""
    out = []
    for (rnd, setting, label), g in df.groupby(['round', 'setting', 'label'], sort=False):
        per_seed = g.groupby('seed').accuracy.mean()
        d = g.delta_pt.dropna()
        out.append(OrderedDict(
            round=rnd, setting=setting or 'control', description=setting_label(rnd, setting), recording=label,
            recording_name=ps.NAMES[label], n=len(g), n_seeds=g.seed.nunique(),
            acc_mean=g.accuracy.mean(), acc_sd=g.accuracy.std(ddof=1) if len(g) > 1 else np.nan,
            acc_min=g.accuracy.min(), acc_max=g.accuracy.max(),
            ctrl_mean_paired=g.ctrl.mean() if g.ctrl.notna().any() else np.nan,
            delta_pt_mean=d.mean() if len(d) else np.nan, delta_pt_sd=d.std(ddof=1) if len(d) > 1 else np.nan,
            n_pairs=len(d), seeds=' '.join(str(s) for s in sorted(per_seed.index)), records=g.source.iloc[0]))
    # pooled over the six recordings: Delta over all pairs (acc_* left empty: recordings differ in level)
    for (rnd, setting), g in df.groupby(['round', 'setting'], sort=False):
        d = g.delta_pt.dropna()
        out.append(OrderedDict(
            round=rnd, setting=setting or 'control', description=setting_label(rnd, setting), recording='all',
            recording_name=f'all ({g.label.nunique()} recordings)', n=len(g), n_seeds=g.seed.nunique(),
            acc_mean=np.nan, acc_sd=np.nan, acc_min=np.nan, acc_max=np.nan, ctrl_mean_paired=np.nan,
            delta_pt_mean=d.mean() if len(d) else np.nan, delta_pt_sd=d.std(ddof=1) if len(d) > 1 else np.nan,
            n_pairs=len(d), seeds=' '.join(str(s) for s in sorted(g.seed.unique())), records=g.source.iloc[0]))
    t = pd.DataFrame(out)
    order = {r: i for i, r in enumerate(ROUND_NAMES)}
    t['_r'] = t['round'].map(order)
    t['_l'] = t.recording.map({l: i for i, l in enumerate(ps.TUNING + ['all'])})
    t['_c'] = t.setting != 'control'
    return t.sort_values(['_r', '_c', 'setting', '_l']).drop(columns=['_r', '_l', '_c']).reset_index(drop=True)


def strip_rows(df, panel):
    """Rows of a Delta strip panel: [(group or None, label, sub-DataFrame of paired trials)]."""
    rows = []
    sel = df[df.setting.map(lambda s: SETTINGS.get(s, (None,))[0] == panel)]
    if panel == 'aug':
        for group, labels in AUG_GROUPS:
            only = group == 'Keep only'
            for lab in labels:
                g = sel[(sel.setting.map(lambda s: SETTINGS[s][1]) == lab) & (sel['round'].isin(ONLY_ROUNDS) == only)]
                rows.append((group, lab, g))
        return rows
    seen = OrderedDict()
    for s, (p, lab) in SETTINGS.items():
        if p == panel:
            seen.setdefault(lab, []).append(s)
    for lab, ss in seen.items():
        g = sel[sel.setting.isin(ss)]
        if panel == 'train' and lab == '64 volumes, 30 epochs':
            g = g[g['round'] == 'loss_volume']
        rows.append((None, lab, g))
    return rows


def null_deltas(df):
    """Control at each replicate seed minus control at the recipe seed (12 = 6 recordings x 2)."""
    return df[(df.setting == '') & (df.seed != RECIPE_SEED)]


# ------------------------------------------------------------------------------------------------------- drawing

BREAK, XMIN, XMAX = -6.0, -36.0, 3.5  # Delta axis: linear [BREAK, XMAX], compressed linear [XMIN, BREAK]
DODGE = {l: (i - 2.5) * 0.13 for i, l in enumerate(ps.TUNING)}


def _mm_axes(fig, w_mm, h_mm, x0, y0, w, h):
    """Axes at (x0, y0, w, h) in mm from the figure's bottom-left."""
    return fig.add_axes([x0 / w_mm, y0 / h_mm, w / w_mm, h / h_mm])


def _recording_handles(ms=3.2):
    return [Line2D([], [], marker=MARKERS[l], linestyle='', markersize=ms, markerfacecolor=ps.LAB_COLORS[ps.lab_of(l)],
                   markeredgecolor='white', markeredgewidth=0.4, label=ps.NAMES[l]) for l in ps.TUNING]


def _draw_points(axes, y, g):
    """Per recording: mean Delta over seeds (marker) and min-max over seeds (line) when there are several."""
    for label, gl in g.groupby('label'):
        d = gl.groupby('seed').delta_pt.mean()  # same-seed trials averaged first
        yy = y + DODGE[label]
        c = ps.LAB_COLORS[ps.lab_of(label)]
        for ax in axes:
            if len(d) > 1:
                ax.plot([d.min(), d.max()], [yy, yy], color=c, linewidth=0.7, alpha=0.8, zorder=2,
                        solid_capstyle='butt', clip_on=True)
            ax.plot([d.mean()], [yy], marker=MARKERS[label], linestyle='', markersize=3.2, markerfacecolor=c,
                    markeredgecolor='white', markeredgewidth=0.4, zorder=3, clip_on=True)


def strip_panel(df, panel, out_dir, name, w_mm=86, h_mm=None, title=None, legend=False, label_mm=33, row_mm=3.1):
    """Delta (pt) vs the paired control per recording, one row per setting; broken x axis at BREAK."""
    rows = [(None, 'Control, other seed', null_deltas(df))] + strip_rows(df, panel)
    # y layout (top to bottom): rows of 1, group headers of 0.9
    ys, ticks, heads, prev, y = [], [], [], 'start', 0.0
    for group, lab, g in rows:
        if group is not None and group != prev:
            y += 1.25
            heads.append((y, group))
            y += 0.15
        prev = group if group is not None else prev
        y += 1.0
        ys.append(y)
    n_units = y + 0.6
    top_mm = 9.0 if legend else 3.0
    bottom_mm = 8.5
    h_mm = h_mm or (n_units * row_mm + top_mm + bottom_mm)
    fig = ps.panel_figure(w_mm, h_mm)
    plot_w = w_mm - label_mm - 1.5
    left_w = 0.2 * plot_w
    gap = 1.2
    axL = _mm_axes(fig, w_mm, h_mm, label_mm, bottom_mm, left_w, h_mm - bottom_mm - top_mm)
    axR = _mm_axes(fig, w_mm, h_mm, label_mm + left_w + gap, bottom_mm, plot_w - left_w - gap,
                   h_mm - bottom_mm - top_mm)
    for ax in (axL, axR):
        ax.set_ylim(n_units, 0.4)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', color=ps.GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
    axL.set_xlim(XMIN, BREAK)
    axR.set_xlim(BREAK, XMAX)
    axL.set_xticks([-30, -10])
    axR.set_xticks([-6, -4, -2, 0, 2])
    axR.set_xticklabels(['', '−4', '−2', '0', '2'])
    axL.set_xticklabels(['−30', '−10'])
    axR.set_yticks([])
    axL.set_yticks(ys)
    axL.set_yticklabels([lab for _, lab, _ in rows])
    axL.get_yticklabels()[0].set_color(ps.INK2)
    for t in axL.get_yticklabels()[1:]:
        t.set_color(ps.INK)
    # break marks on the x axis
    for ax, xs in ((axL, [1.0]), (axR, [0.0])):
        for x in xs:
            ax.plot([x - 0.012 * (1 if ax is axL else 3), x + 0.012 * (1 if ax is axL else 3)], [-0.025, 0.025],
                    transform=ax.transAxes, color=ps.INK2, linewidth=0.6, clip_on=False)
    axR.axvline(0, color=ps.INK2, linewidth=0.6, zorder=1)
    # noise reference: the range of control-at-another-seed Deltas, as a band
    nd = null_deltas(df).delta_pt
    axR.axvspan(nd.min(), nd.max(), color='#d9d9d9', alpha=0.55, linewidth=0, zorder=0.5)
    for (group, lab, g), y in zip(rows, ys):
        if lab == 'Control, other seed':
            for _, r in g.iterrows():
                axR.plot([r.delta_pt], [y + DODGE[r.label]], marker=MARKERS[r.label], linestyle='', markersize=3.2,
                         markerfacecolor=ps.INK2, markeredgecolor='white', markeredgewidth=0.4, zorder=3)
            continue
        _draw_points((axL, axR), y, g)
    for y, group in heads:
        axL.text(-label_mm / left_w * 1.0 + 0.0, y, group, transform=axL.get_yaxis_transform(), fontweight='bold',
                 ha='left', va='center', fontsize=ps.FONT - 1)
    fig.text((label_mm + plot_w / 2) / w_mm, 1.2 / h_mm, 'Δ accuracy vs paired control (pt)', ha='center',
             va='bottom', fontsize=ps.FONT)
    if title:
        fig.text(1.0 / w_mm, 1 - 1.0 / h_mm, title, ha='left', va='top', fontsize=ps.FONT, fontweight='bold')
    if legend:
        fig.legend(handles=_recording_handles(), loc='upper right', bbox_to_anchor=(1 - 0.5 / w_mm, 1 - 0.3 / h_mm),
                   ncol=3, frameon=False, handletextpad=0.2, columnspacing=0.8, borderaxespad=0, labelspacing=0.25)
    return ps.save_panel(fig, out_dir, name, tight=False), h_mm


LV_FRAMES = [16, 64, 371]


def loss_volume_panel(df, out_dir, name='sens_loss_volume', w_mm=174, h_mm=56):
    """Accuracy (%) vs training volumes per lambda_obj; columns recordings, rows fused / image-only; 3 seeds."""
    lv = df[df['round'] == 'loss_volume'].copy()
    cfg = lv.setting.str
    lv['fusion'] = np.where(cfg.contains('fusion=visual_only'), 'image', 'fused')
    lv['lam'] = np.where(cfg.contains('lambd_obj=0'), 0.0, np.where(cfg.contains('lambd_obj=1'), 1.0, 0.347))
    lv['frames'] = [int(re.search(r'num_frames=(\d+)', s).group(1)) if 'num_frames' in s else 371 for s in lv.setting]
    assert lv.groupby(['label', 'fusion', 'lam', 'frames']).seed.nunique().eq(3).all()
    fig = ps.panel_figure(w_mm, h_mm)
    left, right, bottom, top, hgap, vgap = 14.0, 1.0, 8.0, 9.5, 4.2, 3.0
    cw = (w_mm - left - right - 5 * hgap) / 6
    rh = (h_mm - bottom - top - vgap) / 2
    xs = {f: i for i, f in enumerate(LV_FRAMES)}
    for j, label in enumerate(ps.TUNING):
        sub = lv[lv.label == label]
        lo = 100 * sub.accuracy.min()
        hi = 100 * sub.accuracy.max()
        lo = np.floor((lo - 1) / 5) * 5
        hi = min(100, np.ceil((hi + 0.5) / 5) * 5)
        for i, fus in enumerate(['fused', 'image']):
            ax = _mm_axes(fig, w_mm, h_mm, left + j * (cw + hgap), bottom + (1 - i) * (rh + vgap), cw, rh)
            g = sub[sub.fusion == fus]
            for k, lam in enumerate([0.0, 0.347, 1.0]):
                gl = g[g.lam == lam]
                st = gl.groupby('frames').accuracy.agg(['mean', 'min', 'max']).reindex(LV_FRAMES) * 100
                x = np.array([xs[f] for f in st.index]) + (k - 1) * 0.12
                ax.vlines(x, st['min'], st['max'], color=LAMBDA_COLORS[lam], linewidth=0.7, zorder=2)
                ax.plot(x, st['mean'], color=LAMBDA_COLORS[lam], linewidth=1.0, marker='o', markersize=2.4,
                        markeredgecolor='white', markeredgewidth=0.3, zorder=3)
            ax.set_xlim(-0.4, 2.4)
            ax.set_ylim(lo, hi)
            ax.set_xticks(range(3))
            ax.set_xticklabels([str(f) for f in LV_FRAMES] if i == 1 else [])
            ax.grid(axis='y', color=ps.GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            if i == 0:
                ax.text(0.1, 1.05, ps.NAMES[label], transform=ax.transAxes, ha='left', va='bottom',
                        fontsize=ps.FONT)
                ax.plot([0.03], [1.09], transform=ax.transAxes, marker=MARKERS[label], markersize=3.2,
                        markerfacecolor=ps.LAB_COLORS[ps.lab_of(label)], markeredgecolor='white',
                        markeredgewidth=0.4, clip_on=False)
            if j == 0:
                ax.set_ylabel(('Fused (recipe)' if fus == 'fused' else 'Image only') + '\naccuracy (%)',
                              fontsize=ps.FONT, labelpad=2)
    fig.text((left + (w_mm - left - right) / 2) / w_mm, 0.8 / h_mm, 'Training volumes', ha='center', va='bottom')
    handles = [Line2D([], [], color=LAMBDA_COLORS[l], marker='o', markersize=2.4, linewidth=1.0, label=t)
               for l, t in ((0.0, '0 (feature term only)'), (0.347, '0.35 (recipe)'), (1.0, '1 (object term only)'))]
    fig.text(left / w_mm, 1 - 2.0 / h_mm, 'Loss balance λ$_{obj}$ (min–max over 3 seeds):', ha='left',
             va='center', fontsize=ps.FONT - 1)
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=((left + 47) / w_mm, 1 - 2.0 / h_mm), ncol=3,
               frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)
    return ps.save_panel(fig, out_dir, name, tight=False), lv


def render_png(svg, png, dpi=200):
    subprocess.run(['inkscape', str(svg), '--export-type=png', f'--export-filename={png}', f'--export-dpi={dpi}',
                    '--export-background=white', '--export-background-opacity=1'], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='docs/paper/panels/supp_sensitivity')
    ap.add_argument('--rounds_dir', default=ROUNDS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df, unscored = collect(a.rounds_dir)
    df = pair(df)
    t = table(df)
    t.to_csv(os.path.join(a.out, 'sensitivity_table.tsv'), sep='\t', index=False, float_format='%.4f')
    print(f'{len(df)} scored trials (v2), unscored: {unscored}')

    W = 86
    a_svg, ha = strip_panel(df, 'aug', a.out, 'sens_augmentation', w_mm=W, legend=True)
    b_svg, hb = strip_panel(df, 'arch', a.out, 'sens_architecture', w_mm=W, h_mm=ha)
    c_svg, _ = loss_volume_panel(df, a.out)
    d_svg, hd = strip_panel(df, 'train', a.out, 'sens_training', w_mm=W)
    e_svg, he = strip_panel(df, 'modality', a.out, 'sens_modality', w_mm=W, row_mm=6.0)
    y2 = ha + 3
    y3 = y2 + 56 + 3
    H = int(np.ceil(y3 + hd + 2))
    lay = ps.compose_layout([(a_svg, 0, 0, 'a'), (b_svg, 88, 0, 'b'), (c_svg, 0, y2, 'c'),
                                       (d_svg, 0, y3, 'd'), (e_svg, 88, y3, 'e')],
                                      os.path.join(a.out, 'layout.svg'), height_mm=H)
    render_png(lay, os.path.join(a.out, 'layout.png'))
    print('layout', H, 'mm high')


if __name__ == '__main__':
    main()
