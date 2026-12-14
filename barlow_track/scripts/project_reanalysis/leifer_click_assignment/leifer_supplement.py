"""Render the Leifer click-assignment supplement at its final physical size.

--panels_dir writes six editable SVGs and PNG previews for the revision assembler.
--out writes the standalone page and leifer_click_examples.png used by run_pipeline.sh.
Both outputs can be requested together.

Inputs are the image review, click geometry, leifer_click_cohorts outputs and the merge-signature
rates of leifer_merge_signatures.py. Positions are on the click-independent axis (`position`: own
centroid -> its nearest StarDist neighbour). BarlowTrack is trial 59, mean of five training replicates.
"""
import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import zarr

# assemble_figures (lxml, Inkscape) is imported only where the page is rendered: leifer_nerve_volume.py imports
# this module for its colors on the cluster, which has neither
from barlow_track.scripts.paper_scripts.revision import panel_style as ps
from barlow_track.scripts.project_reanalysis.leifer_click_assignment.plot_click_midpoints import centroid_line_percent

TEAL = '#17646b'
LIGHT = '#bbd4d3'
GREEN = '#7bf1a5'
PINK = '#fb85cd'
GOLD = '#ffcd58'
LAVENDER = '#b7a3ff'
CYAN = '#59e8ff'
RUST = '#a54538'
CLICK_DISTANCE = 'Distance between clicks'
CENTROID_POSITION = 'Position towards the nearest neighbour'
T59 = [f'BarlowTrack trial 59 rep {k}' for k in range(5)]
from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_XYZ_UM

SPACING = LEIFER_XYZ_UM
HALF_WIDTH = 86  # mm; two panels and a 2 mm gutter span the page
IMAGE_HEIGHT = 60
# Panel E and both mask groups in F use these columns in the same order.
COHORTS = [('All','After coincidence',None),('40%','After 40% screen',40),('30%','After 30% screen',30),
           ('25%','After 25% screen',25)]

# The first three columns follow one identity/pair. The rest are separate volumes.
PAIR_FRAMES = [(t,'010','047') for t in (764,765,766)] + [
    (1482,'068','078'),(593,'006','071'),(682,'055','063')]
MIDPOINT_FRAMES = [(t,'002') for t in (1314,1315,1316)] + [
    (1518,'023'),(761,'023'),(1223,'051')]


def click(ax, xy, second=False):
    x, y = xy
    marker, color = ('o' if second else '+'), CYAN
    for edge, width in [('#17232b', 1.75), (color, 1.0)]:
        ax.plot(y, x, marker, ms=5.2, mec=edge, mfc='none', mew=width)


def mark_excluded(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#ff514e')
        spine.set_linewidth(1.2)


def image_panel(title, measure):
    fig = ps.panel_figure(HALF_WIDTH, IMAGE_HEIGHT)
    fig.text(.5, 1 - .5 / IMAGE_HEIGHT, title, ha='center', va='top', weight='bold')
    fig.text(.5, 1.0 / IMAGE_HEIGHT, measure, ha='center', va='bottom')
    return fig


def image_grid(fig, i, row, image, title, row_label, identity):
    # Six square crops. A wider gap separates the sequence from the three independent examples.
    side, gap = 12.4, .9  # mm
    left = 4.5 + (side + gap) * i + (1.5 if i >= 3 else 0)
    top = 12.0 + (side + gap) * row
    ax = fig.add_axes([left / HALF_WIDTH, 1 - (top + side) / IMAGE_HEIGHT,
                       side / HALF_WIDTH, side / IMAGE_HEIGHT])
    if row == 0 and (i == 1 or i >= 3):
        fig.text((left + side / 2) / HALF_WIDTH, 1 - 6.1 / IMAGE_HEIGHT, identity,
                 ha='center', va='center', color=ps.INK2)
    lo, hi = np.percentile(image, [2, 99.7])
    ax.imshow(image, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if row == 0:
        ax.set_title(title, fontsize=ps.FONT, pad=1.2)
        ax.plot([1.5, 1.5+2/SPACING[0]], [image.shape[0]-2.4]*2, color='white', lw=1.45)
    if i == 0:
        ax.set_ylabel(row_label, labelpad=2)
    return ax


def outline(ax, volume, label, color, linewidth=.85):
    mask = (volume == label).any(axis=2)
    if mask.any() and not mask.all():
        ax.contour(mask, levels=[.5], colors=[color], linewidths=linewidth)


def crop(raw, sd, nv, t, points, half, center_xy=None):
    if center_xy is None:
        center_xy = points[:,:2].mean(axis=0)
    x, y = np.rint(center_xy).astype(int)
    zs = np.rint(points[:,2]).astype(int)
    z = slice(zs.min(), zs.max()+1)
    sx, sy = slice(x-half,x+half+1), slice(y-half,y+half+1)
    red = raw[t,sx,sy,z,0].max(axis=2)
    current = sd[t,z,sx,sy].transpose(1,2,0)
    original = nv[t,sx,sy,z]
    return red, current, original, points - [sx.start,sy.start,z.start]


def coincident_example(fig, raw, sd, nv, positions, clicks):
    distances = []
    for i,(t,first,second) in enumerate(PAIR_FRAMES):
        names = ['neuron_'+first,'neuron_'+second]
        points = np.stack([positions[n]['data'][t] for n in names])
        red, current, original, local = crop(raw,sd,nv,t,points,half=14)
        distance = np.linalg.norm((points[0]-points[1])*SPACING)
        distances.append(distance)
        frame = clicks.loc[clicks.t.eq(t)].set_index('neuron').loc[names]
        voxels = tuple(np.rint(local).astype(int).T)
        for volume,field in [(current,'sd_label'),(original,'nerve_label')]:
            np.testing.assert_array_equal(volume[voxels],frame[field])
            assert frame[field].nunique()==(1 if distance<1 else 2)
        for k,label in enumerate(['Raw','StarDist','NeRVE']):
            ax = image_grid(fig,i,k,red,str(t),label,first+'/'+second)
            if k:
                volume,field,colors = ((current,'sd_label',(GREEN,PINK)) if k==1
                                       else (original,'nerve_label',(GOLD,LAVENDER)))
                for obj,color in zip(frame[field].unique(),colors):
                    outline(ax,volume,obj,color,linewidth=.75)
                click(ax,local[1,:2],second=True)
                click(ax,local[0,:2])
                if distance<1:
                    mark_excluded(ax)
                if k==2:
                    ax.text(.5,-.07,f'{distance:.2f} µm',transform=ax.transAxes,ha='center',va='top',fontsize=7)
    return np.array(distances)


def midpoint_sequence(fig, selected, raw, sd, nv, metadata):
    for i, row in enumerate(selected.itertuples()):
        pair = metadata[row.t].loc[[row.reference,row.rival],'centroids']
        center_xy = np.stack(pair)[:,1:].mean(axis=0)
        red, current, original, local = crop(raw,sd,nv,int(row.t),np.array([[row.x,row.y,row.z]]),
                                             half=13,center_xy=center_xy)
        voxel = tuple(np.rint(local[0]).astype(int))
        assert original[voxel] == row.nerve_label < 1000 and current[voxel] == row.reference
        for k, label in enumerate(['Raw','StarDist','NeRVE']):
            ax = image_grid(fig,i,k,red,str(row.t),label,row.neuron[-3:])
            if k == 1:
                outline(ax,current,row.reference,GREEN)
                outline(ax,current,row.rival,PINK)
            if k == 2:
                outline(ax,original,row.nerve_label,GOLD)
            if k:
                click(ax,local[0,:2])
                if row.position>=30:
                    mark_excluded(ax)
                if k==2:
                    ax.text(.5,-.07,f'{row.position:.1f}%',transform=ax.transAxes,
                            ha='center',va='top',fontsize=7)


def histogram_axes(right_mm):
    fig = ps.panel_figure(HALF_WIDTH, 38)
    ax = fig.add_axes([10.5 / HALF_WIDTH, 9.5 / 38, (HALF_WIDTH - 10.5 - right_mm) / HALF_WIDTH, 26 / 38])
    ax.set_ylabel('Clicks', labelpad=1)
    ax.set_yticks([0, 5000, 10000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, pos: f'{n/1000:g}k' if n >= 1000 else f'{n:g}'))
    return fig, ax


def click_distance(clicks, pair_distances):
    fig, ax = histogram_axes(right_mm=2)
    v = clicks.nearest_click_um
    bins = np.arange(0, 12.25, .25)
    ax.hist(v, bins=bins, color=LIGHT)
    ax.hist(v[v < 1], bins=bins[bins <= 1], color=RUST)
    ax.axvline(1, color=RUST, ls='--', lw=.9)
    ax.set(xlim=(0, 12), xticks=[0, 1, 3, 6, 9, 12])
    ax.set_xlabel(f'{CLICK_DISTANCE} (µm)', labelpad=1)
    ax.text(.98, .93, '<1 µm excluded', transform=ax.transAxes, ha='right', va='top', color=RUST)
    for i, distance in enumerate(pair_distances[pair_distances < 1]):
        ax.plot(distance, .89 - .12*i, 'v', ms=3.5, color=RUST, transform=ax.get_xaxis_transform())
    return fig


def position_screen(clicks, selected, merge):
    fig, ax = histogram_axes(right_mm=11)
    v = clicks.loc[clicks.nearest_click_um >= 1, 'position'].dropna()
    bins = np.arange(-70, 112, 2)
    ax.hist(v, bins=bins, color=LIGHT)
    ax.hist(v[v >= 30], bins=bins[bins >= 30], color=RUST)
    ax.axvline(25, color=ps.INK2, ls='-.', lw=.9, label='25% cutoff')
    ax.axvline(30, color=RUST, ls='--', lw=1.05, label='30% cutoff')
    ax.axvline(40, color=ps.INK, ls=':', lw=1.05, label='40% cutoff')
    ax.set(xlim=(-70, 110), xticks=[-50, 0, 30, 50, 100])
    ax.set_xlabel(f'{CENTROID_POSITION} (%)', labelpad=1)
    for i, percent in enumerate(selected.position[selected.position >= 25]):
        ax.plot(percent, .82 - .10*i, 'v', ms=3.5, color=RUST if percent >= 30 else ps.INK2,
                transform=ax.get_xaxis_transform())
    ax.legend(loc='upper left', frameon=False, handlelength=1.4, borderpad=.1, labelspacing=.3)

    # Image evidence on the same axis: NeRVE detections spanning both StarDist objects.
    rate, summary = merge
    twin = ax.twinx()
    mid = (rate.lo + rate.hi) / 2
    twin.plot(mid, 100*rate.rate, '.', ms=2.2, color=TEAL, alpha=.55)
    twin.step(np.r_[rate.lo, rate.hi.iloc[-1]], 100*np.r_[rate.fit, rate.fit.iloc[-1]],
              where='post', color=TEAL, lw=1.1)
    twin.text(.98, .94, 'one NeRVE\ndetection over\nboth masks', transform=twin.transAxes, color=TEAL,
              ha='right', va='top', linespacing=1.0)
    b = summary['halfway_spans_ab']['boundary_pct']
    twin.plot(b, 100*np.interp(b, rate.lo, rate.fit), 'D', ms=3.4, color=TEAL, mec='white', mew=.5)
    twin.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    twin.set_ylabel('Spanning (%)', color=TEAL, labelpad=1)
    twin.tick_params(axis='y', colors=TEAL)
    twin.spines['right'].set_visible(True)
    twin.spines['right'].set_color(TEAL)
    return fig


def table_axes(height):
    """Place editable table cells and rules in millimetres from the top left."""
    width = ps.WIDTH_MM['full']
    fig = ps.panel_figure(width, height)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def cell(ax, x, y, value, ha='left', **style):
    ax.text(x, y, value, ha=ha, va='center', **style)


def rule(ax, left, right, y):
    ax.hlines(y, left, right, color=ps.GRID, linewidth=.6)


def accounting(clicks,counts):
    fig, ax = table_axes(34)
    after_c = clicks.loc[clicks.nearest_click_um.ge(1)]
    assert len(after_c)==counts.loc['After coincidence','kept']
    assert after_c.position.notna().equals(after_c.sd_label.gt(0))
    for _,cohort,cutoff in COHORTS:
        kept = after_c if cutoff is None else after_c.loc[~after_c.position.ge(cutoff)]
        on = kept.sd_label.gt(0)
        shared = on & kept.duplicated(['t','sd_label'],keep=False)
        actual = [len(kept),(on & ~shared).sum(),shared.sum(),(~on).sum()]
        np.testing.assert_array_equal(actual,counts.loc[cohort,['kept','unique','shared_clicks','offmask']])
        assert sum(actual[1:])==actual[0]

    cell(ax, 4.5, 2, f'{len(clicks):,} manual clicks', weight='bold')
    assert len(clicks)==counts.loc['All clicks','kept']
    close = len(clicks)-len(after_c)
    cell(ax, 4.5, 8, '<1 µm')
    cell(ax, 18, 8, f'−{close:,} ({close/len(clicks):.2%})')
    cell(ax, 4.5, 13, f'All = {len(after_c):,} clicks')
    rule(ax, 4.5, 51, 16)
    for (label,cohort,_),y in zip(COHORTS[1:],[20,25,30]):
        removed = len(after_c)-counts.loc[cohort,'kept']
        cell(ax, 4.5, y, f'≥{label}')
        cell(ax, 18, y, f'−{removed:,} ({removed/len(after_c):.2%})')

    left = 60
    cell(ax, left, 2, 'Where the scored clicks land on StarDist masks', weight='bold')
    cols = [118, 136, 154, 172]
    for x,(label,_,_) in zip(cols,COHORTS):
        cell(ax, x, 8, label, ha='right')
    rule(ax, left, cols[-1], 10.5)
    for field,label,y in [('unique','Alone in a mask',14),('shared_clicks','Shares a mask (miss)',19),
                          ('offmask','Outside masks (miss)',24),('kept','Clicks scored in f',30)]:
        cell(ax, left, y, label)
        for x,(_,cohort,_) in zip(cols,COHORTS):
            cell(ax, x, y, f'{counts.loc[cohort,field]:,}', ha='right')
    rule(ax, left, cols[-1], 27)
    return fig


def accuracies(scores,counts,pairwise):
    fig, ax = table_axes(44)
    cell(ax, 4.5, 2, 'Tracking accuracy (%)', weight='bold')
    cols = [4.5, 28, 47, 65, 78, 91, 104, 121, 136, 151, 166]
    for left,right,label in [(19,56,'IDs in both volumes'),(59,110,'NeRVE masks'),(115,172,'StarDist masks')]:
        cell(ax, (left+right)/2, 7, label, ha='center', color=TEAL)
        rule(ax, left, right, 9.5)
    cell(ax, cols[0], 13.5, 'Tracker')
    headers = [label for label,_,_ in COHORTS]
    for x,label in zip(cols[1:],['Published\nYu et al.','Local range']+headers+headers):
        cell(ax, x, 13.5, label, ha='center', linespacing=1.1)
    rule(ax, cols[0], 172, 17.5)
    methods = ['NeRVE','fDNC','BarlowTrack']
    data,ceilings,ranges = [],[],[]
    score_columns = []
    for mask in ['NeRVE','StarDist']:
        for _,cohort,_ in COHORTS:
            group = scores.xs((mask,cohort),level=('segmentation','cohort'))
            assert group.kept.eq(counts.loc[cohort,'kept']).all() and group.ceiling.nunique()==1
            np.testing.assert_allclose(group.accuracy,group.correct/group.kept)
            np.testing.assert_allclose(group.ceiling,group.assignable/group.kept)
            score_columns.append((mask,cohort))
            ceilings.append(100*group.ceiling.iloc[0])
            nerve = 'NeRVE (transferred)' if mask=='StarDist' else 'NeRVE'
            barlow = group.loc[T59,'accuracy']
            assert len(barlow)==5
            data.append(100*np.r_[group.loc[[nerve,'fDNC'],'accuracy'].to_numpy(),barlow.mean()])
            ranges.append(100*barlow.agg(['min','max']).to_numpy())
    for i,name in enumerate(methods):
        y = 20.5 + 5*i
        cell(ax, cols[0], y, name)
        local = 100*pairwise.loc[pairwise.method==name,'mean_pair_accuracy']
        entries = [(['82.9','79.1','—'][i],False),
                   ((f'{local.min():.1f}–{local.max():.1f}' if len(local) else '—'),False)]
        for (mask,cohort),col in zip(score_columns,data):
            paper_score = name=='BarlowTrack' and mask=='StarDist' and cohort=='After 30% screen'
            # bold every entry tied with the best at the printed precision (the replicate spread is ~0.5 pt)
            entries.append((f'{col[i]:.1f}'+('*' if paper_score else ''),f'{col[i]:.1f}'==f'{max(col):.1f}'))
        for x,(value,bold) in zip(cols[1:],entries):
            cell(ax, x, y, value, ha='center', weight='bold' if bold else 'normal')
    rule(ax, cols[0], 172, 33)
    cell(ax, cols[0], 36, 'Ceiling', color=TEAL)
    for x,value in zip(cols[3:],ceilings):
        cell(ax, x, 36, f'{value:.1f}', ha='center', color=TEAL)

    # The paper reports means over the five replicates everywhere (Table 2, Results, Table S1: 92.2).
    cell(ax, cols[0], 42, '* Result reported in the main paper. BarlowTrack: shared recipe (trial 59), '
         'mean of five training replicates.')
    for (mask,cohort),(lo,hi),col in zip(score_columns,ranges,data):
        print(f'BarlowTrack trial 59 {mask} {cohort}: mean {col[2]:.2f}, replicates {lo:.2f}-{hi:.2f}')

    assert pairwise.test_volumes.eq(1371).all()
    assert (pairwise.groupby('method').template.nunique()==5).all()
    return fig


def draw_panels(args, panels_dir):
    clicks = pd.read_csv(args.cohorts/'clicks.csv.gz')
    clicks = clicks.loc[~clicks.corrupted_volume]  # four corrupted volumes (leifer_click_cohorts.CORRUPTED_VOLUMES)
    counts = pd.read_csv(args.cohorts/'counts.csv').set_index('cohort')
    scores = pd.read_csv(args.cohorts/'scores.csv').set_index(['method','segmentation','cohort']).sort_index()
    geometry = pd.read_csv(args.audit/'geometry.csv.gz')
    examples = pd.DataFrame([(t,'neuron_'+identity) for t,identity in MIDPOINT_FRAMES],columns=['t','neuron'])
    selected = examples.merge(clicks,on=['t','neuron'],validate='one_to_one').merge(
        geometry,on=['t','neuron'],validate='one_to_one')
    assert len(selected)==len(examples) and np.array_equal(examples.t,selected.t)
    np.testing.assert_allclose(selected.projection,centroid_line_percent(selected),atol=1e-7)
    assert (selected['After 30% screen'].eq('Excluded') == selected.position.ge(30)).all()
    print(selected[['t','neuron','projection','position','After 30% screen']].to_string(index=False))
    with (args.merge/'summary.json').open() as summary:
        merge = (pd.read_csv(args.merge/'merge_halfway_table.csv'), json.load(summary))
    pairs = image_panel('Two labels on one nucleus', f'{CLICK_DISTANCE} (µm)')
    between = image_panel('A click between two nuclei', f'{CENTROID_POSITION} (%)')
    sd_root = args.revision_root/'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    sd = zarr.open(str(sd_root/'1-segmentation/masks.zarr'),mode='r')
    with h5py.File(args.revision_root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        data = (f['acquisition/CalciumImageSeries/data'],sd,f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data'])
        pair_distances = coincident_example(pairs,*data,f['processing/CalciumActivity/NeuronCentroids'],clicks)
        midpoint_sequence(between,selected,*data,pd.read_pickle(sd_root/'1-segmentation/metadata.pickle'))
    figures = [
        ('a_two_labels', pairs),
        ('b_click_between', between),
        ('c_click_distance', click_distance(clicks, pair_distances)),
        ('d_position_screen', position_screen(clicks, selected, merge)),
        ('e_click_accounting', accounting(clicks, counts)),
        ('f_tracking_accuracy', accuracies(scores, counts, pd.read_csv(args.pairwise))),
    ]
    for name, fig in figures:
        ps.save_panel(fig, panels_dir, f'supp_leifer_gt_{name}', tight=False)


def save_standalone(panels_dir, tmp, out):
    """Keep the pipeline's two standalone outputs using the same panels, placement and letters."""
    from barlow_track.scripts.paper_scripts.revision import assemble_figures
    page = assemble_figures.FIGURES['supp_leifer_gt']
    examples = replace(page, height=IMAGE_HEIGHT, panels=page.panels[:2])
    svg = tmp / 'preview.svg'
    for spec, dest, dpi in [(page, out, 320), (examples, out.with_name('leifer_click_examples.png'), 260)]:
        assemble_figures.build(spec, panels_dir=panels_dir).write(str(svg), xml_declaration=True, encoding='utf-8')
        subprocess.run([assemble_figures.INKSCAPE, str(svg), '--export-area-page', f'--export-dpi={dpi}',
                        '--export-background=white', '--export-background-opacity=1',
                        f'--export-filename={dest.resolve()}'], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('revision-root', 'audit', 'cohorts', 'pairwise', 'merge'):
        p.add_argument('--' + arg, required=True, type=Path)
    p.add_argument('--out', type=Path, help='standalone page (PDF) and adjacent image examples preview')
    p.add_argument('--panels_dir', type=Path, help='directory for the six panel SVGs and PNGs')
    args = p.parse_args()
    if args.out is None and args.panels_dir is None:
        p.error('supply --out, --panels_dir, or both')
    with TemporaryDirectory() as tmp:
        panels_dir = args.panels_dir or Path(tmp)
        draw_panels(args, panels_dir)
        if args.out:
            save_standalone(panels_dir, Path(tmp), args.out)


if __name__=='__main__':
    main()
