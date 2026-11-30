"""Draft manuscript Fig. 3 from the mounted benchmark results; see the generated caption."""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import zarr

from barlow_track.scripts.paper_scripts.revision.gt_positions import ROUNDS, TUNING, track_accuracy
from barlow_track.scripts.scratch.gt_free_proxy.rescore_round import latest_records

ORDER = {
    'zimmer_1123': 'Z 1123', 'zimmer_1128': 'Z 1128', 'zimmer_1210': 'Z 1210',
    'leifer_stardist_strict': 'L worm 1',
    'flavell_2022031603': 'F 0316', 'flavell_2022032402': 'F 0324',
    'flavell_2022033001': 'F 0330-1', 'flavell_2022033002': 'F 0330-2', 'flavell': 'F 0331',
    'samuel_137': 'S 137', 'samuel': 'S 153', 'samuel_184': 'S 184',
}
LAB_COLORS = {'Zimmer': '#4c79a7', 'Leifer': '#ed8519', 'Flavell': '#299735', 'Samuel': '#865ab0'}
EXAMPLES = ('zimmer_1128', 'leifer_stardist_strict', 'flavell', 'samuel')
VOLUMES = (16, 64, 128, 256, 371, 1000)


def lab_of(recording):
    return recording.split('_')[0].capitalize()


def scores(path):
    records = latest_records(path)
    return {tag: r for tag, r in records.items() if r.get('labelprop') == 'v2'
            and r.get('cluster') == 'labelprop' and pd.notna(r.get('accuracy'))}


def own_tag(recording, trial=59):
    return f'round_shared_v1_trial{trial}_{recording}'


def load_results(root):
    shared = root / 'round_shared_v1'
    own = scores(shared / 'exp_results_v2.jsonl')
    transfer = scores(shared / 'exp_results_transfer_v2.jsonl')
    matrix = pd.DataFrame(np.nan, index=list(ORDER), columns=list(ORDER))
    for source in ORDER:
        for target in ORDER:
            if source == target:
                rec = own.get(own_tag(target))
            else:
                rec = transfer.get(f'transfer_t59_{source}_on_{target}')
                if rec and (rec['transfer_z_scale_policy'], rec['transfer_source'], rec['transfer_target']) != (
                        'target', source, target):
                    raise ValueError(f'Unexpected transfer metadata for {source} on {target}')
            if rec:
                matrix.loc[source, target] = 100 * rec['accuracy']

    pairs, size = [], []
    for lab in ORDER:
        for trial in range(60):
            tag = own_tag(lab, trial)
            if tag in own:
                rec = own[tag]
                consistency = rec['consistency']
                if consistency['labelprop'] != 'v2' or consistency['n_runs'] != 50:
                    raise ValueError(f'Incompatible propagation settings for {tag}')
                agreement = consistency['agree_mean']
                if pd.notna(agreement):
                    pairs.append((lab, 100 * agreement, 100 * rec['accuracy']))
    for lab in TUNING:
        oat = scores(root / ('round_sens_oat_' + lab) / 'exp_results_v2.jsonl')
        for rec in oat.values():
            cfg = rec['train_config']
            if rec['lab'] == lab and cfg['num_frames'] in (128, 256, 1000):
                size.append((lab, cfg['num_frames'], cfg['seed'], 100 * rec['accuracy']))
        path = root / ('round_sens_loss_volume_' + lab) / 'exp_results_v2.jsonl'
        for rec in scores(path).values():
            cfg = rec['train_config']
            if rec['lab'] == lab and cfg['fusion'] == 'add' and np.isclose(cfg['lambd_obj'], .3470413003182426):
                size.append((lab, cfg['num_frames'], cfg['seed'], 100 * rec['accuracy']))
    sizes = pd.DataFrame(size, columns=['recording', 'volumes', 'seed', 'accuracy'])
    if sizes.duplicated(['recording', 'volumes', 'seed']).any() or not sizes.volumes.isin(VOLUMES).all():
        raise ValueError('Unexpected training-volume/seed cells')
    return matrix, pd.DataFrame(pairs, columns=['recording', 'agreement', 'accuracy']), sizes


def projection(info, frame):
    if info['source'] == 'project':
        with zarr.ZipStore(info['image_source'], mode='r') as store:
            return zarr.open(store, mode='r')[frame].max(axis=0)
    path, field = info['image_source'].split('::')
    with h5py.File(path) as data:
        return data[field.split('[')[0]][frame, ..., 0].max(axis=2).T


def pool_transfer(matrix):
    rows = []
    for train_lab in LAB_COLORS:
        for test_lab in LAB_COLORS:
            pairs = [matrix.at[src, tgt] for src in matrix.index for tgt in matrix.columns
                     if src != tgt and lab_of(src) == train_lab and lab_of(tgt) == test_lab]
            observed = np.asarray(pairs, dtype=float)
            observed = observed[np.isfinite(observed)]
            rows.append((train_lab, test_lab, len(pairs), len(observed),
                         observed.mean() if len(observed) else np.nan,
                         observed.std(ddof=1) if len(observed) > 1 else np.nan))
    return pd.DataFrame(rows, columns=['training_lab', 'test_lab', 'possible_pairs',
                                       'scored_pairs', 'mean_accuracy_pct', 'sd_accuracy_pct'])


def letter(ax, label):
    ax.text(-.14, 1.12, label, transform=ax.transAxes, fontsize=17, weight='bold', va='baseline')


def draw(root, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = root.parent / 'revision_analysis/supplementary_videos/manifest.json'
    info = {r['benchmark_id']: r for r in json.loads(manifest.read_text())['recordings']}
    matrix, consistency, sizes = load_results(root)
    pooled = pool_transfer(matrix)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'svg.fonttype': 'path',
                         'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': .8,
                         'xtick.major.size': 3, 'ytick.major.size': 3})
    fig = plt.figure(figsize=(12, 7.8))
    top = fig.add_gridspec(1,4,left=.068,right=.966,top=.924,bottom=.745,wspace=.34)
    middle = fig.add_gridspec(1,4,left=.068,right=.938,top=.632,bottom=.454,wspace=.57)
    bottom = fig.add_gridspec(1,3,left=.068,right=.966,top=.32,bottom=.104,wspace=.50)
    frames, displayed, accuracy_axes = [], [], []
    for i, recording in enumerate(EXAMPLES):
        lab = lab_of(recording)
        color = LAB_COLORS[lab]
        meta = info[recording]
        frame = sum(meta['window_inclusive']) // 2
        frames.append(frame)
        proj = projection(meta, frame)
        ax = fig.add_subplot(top[0,i])
        ax.set_title(lab, fontsize=15, weight='bold', pad=12)
        letter(ax, 'abcd'[i])
        lo, hi = np.percentile(proj, [1,99.85])
        ax.imshow(proj, cmap='gray_r', vmin=lo, vmax=hi, interpolation='nearest')
        box = top[0,i].get_position(fig)
        ratio = box.width * fig.get_figwidth() / (box.height * fig.get_figheight())
        display_w = 115 / meta['xy_um']
        display_h = display_w / ratio
        y, x = np.nonzero(proj >= np.percentile(proj,99))
        cx, cy = np.median(x), np.median(y)
        h, w = proj.shape
        left = np.clip(cx-display_w/2, 0, w-display_w) if w >= display_w else (w-display_w)/2
        top_y = np.clip(cy-display_h/2, 0, h-display_h) if h >= display_h else (h-display_h)/2
        bottom_y = top_y + display_h
        ax.set(xlim=(left,left+display_w), ylim=(bottom_y,bottom_y-display_h), xticks=[], yticks=[])
        ax.plot([left+.05*display_w, left+.05*display_w+20/meta['xy_um']],
                [bottom_y-.075*display_h]*2, color='#202020', lw=1.8)
        for spine in ax.spines.values():
            spine.set(visible=True, edgecolor=color, linewidth=2)

        path = root / 'round_shared_v1/tracks_v2' / (own_tag(recording) + '.h5')
        correct, valid = track_accuracy(path)
        pred = pd.read_hdf(path,'pred_matched').reindex(index=valid.index,columns=valid.columns)
        pred_all = pd.read_hdf(path,'pred_all').reindex(index=valid.index)
        acc = 100*correct.sum() / valid.sum().replace(0,np.nan)
        np.testing.assert_allclose(100*correct.to_numpy().sum()/valid.to_numpy().sum(),matrix.at[recording,recording])
        x = 100*pred.notna().mean()
        keep = (x >= 90) & acc.notna()
        displayed.append((int(keep.sum()), int(acc.notna().sum())))
        ax = fig.add_subplot(middle[0,i])
        letter(ax, 'efgh'[i])
        all_x = 100*pred_all.notna().mean()
        ax.hist(all_x, bins=np.arange(90,101), weights=np.full(len(all_x),100/len(all_x)),
                color='#cecece', edgecolor='white', linewidth=.45)
        ax.set(xlim=(90,100.15), xticks=np.arange(90,101,2), xlabel='Track coverage (%)')
        if i == 0:
            ax.set_ylabel('Tracks (%)')
        points = ax.twinx()
        points.spines['right'].set_visible(True)
        points.scatter(x[keep],acc[keep],s=10,color=color,alpha=.58,edgecolor='none')
        if keep.sum()>1 and x[keep].nunique()>1:
            model = np.polyfit(x[keep], acc[keep], 1)
            span = np.array([x[keep].min(), x[keep].max()])
            points.plot(span,np.polyval(model,span),color=color,lw=1.5)
        points.tick_params(axis='y', colors=color, labelsize=8)
        points.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        low = min(90, 10*np.floor(acc[keep].min()/10))
        accuracy_axes.append((points, low))
        if i==3:
            points.set_ylabel('Accuracy',color=color)

    for points, _ in accuracy_axes:
        points.set_ylim(min(low for _, low in accuracy_axes),101)

    consistency_ax, heat, size_ax = (fig.add_subplot(bottom[0,i]) for i in range(3))
    for ax, label in zip((consistency_ax,heat,size_ax),'ijk'):
        letter(ax,label)
    for lab,color in LAB_COLORS.items():
        group = consistency[consistency.recording.map(lab_of) == lab]
        consistency_ax.scatter(group.agreement,group.accuracy,s=9,color=color,alpha=.45,edgecolor='none')
        if group.agreement.nunique()>1:
            span = np.array([group.agreement.min(),group.agreement.max()])
            fit = np.polyfit(group.agreement,group.accuracy,1)
            consistency_ax.plot(span,np.polyval(fit,span),lw=1.6,color=color)
    consistency_ax.set(xlabel='Propagation consistency (%)',ylabel='Accuracy (%)',ylim=(25,100))

    labs = list(LAB_COLORS)
    values = pooled.pivot(index='training_lab',columns='test_lab',values='mean_accuracy_pct').loc[labs,labs]
    spread = pooled.pivot(index='training_lab',columns='test_lab',values='sd_accuracy_pct').loc[labs,labs]
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('white')
    im = heat.imshow(values, cmap=cmap, vmin=np.floor(values.min().min()), vmax=np.ceil(values.max().max()))
    heat.set(xticks=range(4),yticks=range(4),xticklabels=labs,yticklabels=labs,
             xlabel='Test lab',ylabel='Training lab')
    plt.setp(heat.get_xticklabels(),rotation=29,ha='right',rotation_mode='anchor')
    for i,row in enumerate(values.to_numpy()):
        for j,v in enumerate(row):
            label = f'{v:.0f}' if np.isfinite(v) else '—'
            sd = spread.iat[i,j]
            if np.isfinite(sd):
                label += f'\n±{sd:.1f}'
            heat.text(j,i,label,ha='center',va='center',fontsize=8,linespacing=1.1,
                      color='white' if np.isfinite(v) and im.norm(v)<.48 else '#171717')
    cb = fig.colorbar(im,ax=heat,shrink=.80,pad=.045,fraction=.05)
    cb.set_label('Accuracy (%)',fontsize=8)
    for n,lab in enumerate(['Zimmer','Flavell','Samuel']):
        group = sizes[sizes.recording.map(lab_of)==lab]
        for j,v in enumerate(VOLUMES):
            cell = group.loc[group.volumes==v,'accuracy'].to_numpy()
            if len(cell):
                color = LAB_COLORS[lab]
                size_ax.boxplot(cell, positions=[j+(n-1)*.25], widths=.21, manage_ticks=False,
                                patch_artist=True, whis=1.5, boxprops=dict(facecolor=color,edgecolor=color),
                                medianprops=dict(color='#17212b',linewidth=1),
                                whiskerprops=dict(color=color),capprops=dict(color=color),
                                flierprops=dict(marker='o',markersize=3,markeredgecolor=color,markerfacecolor='none'))
    size_ax.set(xticks=range(len(VOLUMES)),xticklabels=VOLUMES,xlim=(-.55,len(VOLUMES)-.45),
                xlabel='Number of training volumes',ylabel='Accuracy (%)')
    size_ax.set_ylim(top=101.5)
    for ext in ('png','svg'):
        fig.savefig(out/('figure3_benchmark_preview.'+ext),dpi=240,facecolor='white')
    plt.close(fig)
    matrix.rename_axis('training_recording').to_csv(out/'transfer_accuracy_pct.csv')
    pooled.to_csv(out/'transfer_by_lab.csv',index=False)
    expected = pooled.possible_pairs.sum()
    used = pooled.scored_pairs.sum()
    notes = f"""# Figure 3. Tracking performance and transfer across laboratories

**(a–d)** Maximum-intensity projections of the red reference channel from Zimmer 1128, Leifer NeRVE worm 1, Flavell 2022-03-31-01 and Samuel 153. Zero-based volumes {', '.join(map(str,frames))} are the midpoints of the example windows used in the supplementary videos. Each 115 µm-wide field is centered on the median position of the brightest 1% of projection pixels, with the crop kept inside the acquired field where possible. Dark nuclei on white, independently scaled to the 1st–99.85th percentiles. Bars, 20 µm. Lab colors apply throughout the figure.

**(e–h)** Gray histograms show the percentage of all predicted tracks in each one-percentage-point coverage bin (left axis). Coverage is the fraction of benchmark volumes with a track assignment. Each colored point is the accuracy of a matched reference identity (right axis), the number of correct frame-local mask assignments divided by all observed reference assignments for that identity. Lines are least-squares fits over the displayed 90–100% coverage range. All four accuracy axes share limits encompassing every point in the displayed coverage range. The numbers of reference identities displayed out of those with observations are {', '.join(f'{n}/{total}' for n,total in displayed)}, respectively. These are the original trial 59 v2 predictions, using curated Zimmer tracks, strict assigned Leifer clicks on StarDist masks (before additional midpoint exclusions), Flavell published tracker identities and Samuel reference-derived detections.

**(i)** Propagation consistency versus full-recording tracking accuracy. For each checkpoint, consistency (`agree_mean`) is the percentage of objects with a consensus identity for which a propagation run assigns that same identity after label alignment, averaged over 50 seed volumes. This ground-truth-free score was the criterion used to select recipes. Both coordinates shown here come from the same v2 evaluation. Each dot represents one recipe on one recording ({len(consistency)} evaluations across {consistency.recording.nunique()} recordings, first training seed only). The six tuning recordings contribute the full search and the six held-out recordings contribute the selected recipes. Lines show descriptive linear fits within labs.

**(j)** Transfer accuracy (%), shown as the mean ± sample standard deviation across directed recording pairs. Rows give the training lab and columns the test lab. Each pair receives equal weight. Same-lab cells include only transfers between different recordings. Leifer has one recording, so its within-lab cell is empty. The first trial 59 network from each recording is used throughout. {used}/{expected} directed transfers are scored. The lab table gives the unrounded mean, standard deviation in percentage points and pair count for each cell. The recording-level table also includes the 12 own-recording scores.

**(k)** Full-recording tracking accuracy versus the number of training volumes at the fixed combined-encoder recipe. Each box summarizes the available recording and training-seed scores for one lab at one volume count. Lines mark medians, boxes span the 25th to 75th percentiles, whiskers extend to the most extreme observations within 1.5 interquartile ranges of the box and circles mark values beyond the whiskers. Each lab contributes two tuning recordings. At 16, 64 and 371 volumes, three seeds per recording give six scores per box. At 128, 256 and 1000 volumes, one seed per recording gives two scores per box. Leifer was outside these grids.

Regenerate from the repository root with `/home/charles/anaconda3/envs/wbfm/bin/python -m barlow_track.scripts.paper_scripts.revision.figure3_benchmark`.
"""
    (out/'caption.md').write_text(notes)
    print(f'{used}/{expected} transfer pairs; {len(consistency)} consistency/accuracy pairs; {len(sizes)} volume scores.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=Path, default=Path(ROUNDS))
    parser.add_argument('--out', type=Path, default=Path('docs/paper/figure3_benchmark'))
    args = parser.parse_args()
    draw(args.rounds, args.out)
