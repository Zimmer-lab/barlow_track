"""Render the standalone Leifer click-assignment supplement.

Inputs are the click geometry and example candidates from plot_click_midpoints,
the reviewed exclusion list, shared_mask_spacing and score_leifer_methods outputs.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import zarr

from plot_click_midpoints import centroid_line_percent

TEAL = '#17646b'
INK = '#17232b'
GRAY = '#53616a'
LIGHT = '#bbd4d3'
GREEN = '#7bf1a5'
PINK = '#fb85cd'
GOLD = '#ffcd58'
CYAN = '#59e8ff'
RUST = '#a54538'
SPACING = np.array([.3226, .3226, 1.5])
LEFT = [.035, .358, .681]
WIDTH = .288


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=11.7, weight='bold', va='top', color=TEAL)
    fig.text(x + .019, y, title, fontsize=10.7, weight='bold', va='top')


def note(fig, x, y, string, size=8):
    fig.text(x, y, string, color=GRAY, fontsize=size, va='top', linespacing=1.35)


def click(ax, xy, second=False):
    x, y = xy
    marker, color = ('o', GOLD) if second else ('+', CYAN)
    for edge, width in [('#17232b', 1.75), (color, 1.0)]:
        ax.plot(y, x, marker, ms=5.2, mec=edge, mfc='none', mew=width)


def image_grid(fig, column, i, row, total, image, title, row_label):
    # All crops have equal aspect ratio and identical scaling within each column of images.
    left = LEFT[column] + .023
    step = (WIDTH - .017) / total
    ax = fig.add_axes([left + step*i, .792 - .088*row, step-.003, .084])
    lo, hi = np.percentile(image, [2, 99.7])
    ax.imshow(image, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if row == 0:
        ax.set_title(title, fontsize=8.3, pad=2)
        ax.plot([1.5, 1.5+2/SPACING[0]], [image.shape[0]-2.4]*2, color='white', lw=1.45)
    if i == 0:
        ax.set_ylabel(row_label, fontsize=7.6, labelpad=2)
    return ax


def outline(ax, volume, label, color, linewidth=.85):
    mask = (volume == label).any(axis=2)
    if mask.any() and not mask.all():
        ax.contour(mask, levels=[.5], colors=[color], linewidths=linewidth)


def crop(raw, sd, nv, t, points, half):
    x, y = np.rint(points[:,:2].mean(axis=0)).astype(int)
    zs = np.rint(points[:,2]).astype(int)
    z = slice(zs.min(), zs.max()+1)
    sx, sy = slice(x-half,x+half+1), slice(y-half,y+half+1)
    red = raw[t,sx,sy,z,0].max(axis=2)
    current = sd[t,z,sx,sy].transpose(1,2,0)
    original = nv[t,sx,sy,z]
    return red, current, original, points - [sx.start,sy.start,z.start]


def pair_examples(fig, raw, sd, nv, positions, spacing, ids, frames, column):
    distances = []
    for i, t in enumerate(frames):
        points = np.stack([positions[name]['data'][t] for name in ids])
        red, current, original, local = crop(raw, sd, nv, t, points, half=14)
        voxel = tuple(np.rint(local).astype(int).T)
        sample = spacing.loc[[(t,name) for name in ids]]
        expected = [1,2][column] if i==1 else 0
        assert (sample.status == expected).all()
        distances.append(np.linalg.norm((points[0]-points[1])*SPACING))
        labels = [current[voxel],original[voxel]]
        if column == 1:
            np.testing.assert_array_equal(labels[0], sample.sd_label)
            np.testing.assert_array_equal(labels[1], sample.nerve_label)
            assert (labels[0][0]==labels[0][1]) == (i==1)
            assert 0 < min(labels[1]) <= max(labels[1]) < 1000 and len(set(labels[1])) == 2
        rows = ['Raw','Clicks'] if column == 0 else ['Raw','StarDist','NeRVE']
        for k, row in enumerate(rows):
            ax = image_grid(fig,column,i,k,3,red,f'{t}',row)
            if column==1 and k:
                labs = labels[k-1]
                vol = (current,original)[k-1]
                for neighbor in np.setdiff1d(np.unique(vol), np.r_[0,labs]):
                    outline(ax,vol,neighbor,'#b0b7b9',linewidth=.55)
                if labs[0] == labs[1]:
                    outline(ax,vol,labs[0],GOLD)
                else:
                    for lab, color in zip(labs,[GREEN,PINK]):
                        outline(ax,vol,lab,color)
            if k:
                click(ax,local[1,:2],second=True)
                click(ax,local[0,:2])
            if k == len(rows)-1:
                caption = (f'{distances[-1]:.2f} µm' if column==0 else
                           f'{labels[0][0]} / {labels[0][1]}')
                if column==1 and i==0:
                    ax.text(-.13,-.065,'SD IDs',transform=ax.transAxes,ha='right',va='top',fontsize=7.1)
                ax.text(.5,-.065,caption,transform=ax.transAxes,ha='center',va='top',fontsize=7.6)
    return distances[1]


def midpoint_examples(fig, selected, raw, sd, nv):
    for i, row in enumerate(selected.itertuples()):
        red, current, original, local = crop(raw,sd,nv,int(row.t),np.array([[row.x,row.y,row.z]]),half=13)
        voxel = tuple(np.rint(local[0]).astype(int))
        assert original[voxel] == row.nerve_label < 1000 and current[voxel] == row.reference
        for k, label in enumerate(['Raw','StarDist','NeRVE']):
            ax = image_grid(fig,2,i,k,len(selected),red,f'{row.neuron[-3:]} / {row.t}',label)
            if k == 1:
                outline(ax,current,row.reference,GREEN)
                outline(ax,current,row.rival,PINK)
            if k == 2:
                outline(ax,original,row.nerve_label,GOLD)
            if k:
                click(ax,local[0,:2])


def hist_axis(fig, column, xlabel):
    ax = fig.add_axes([LEFT[column]+.043,.369,WIDTH-.049,.124])
    ax.set_ylabel('Clicks', fontsize=8, labelpad=1)
    ax.set_xlabel(xlabel, fontsize=8, labelpad=2)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=7.5, length=2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n,pos: f'{n/1000:g}k' if n>=1000 else f'{n:g}'))
    return ax


def histograms(fig, spacing, geometry, selected, distances):
    axes = [hist_axis(fig,0,'Distance to closest other click (µm)'),
            hist_axis(fig,1,'Distance to closest click in same mask (µm)'),
            hist_axis(fig,2,'Position along 3D centroid line (%)')]
    all_dist = spacing.nearest_click_um
    shared_dist = spacing.loc[spacing.status==2,'shared_um']
    bins = np.arange(0,12.01,.25)
    for i, (values, ax) in enumerate(zip([all_dist,shared_dist],axes)):
        ax.hist(values,bins=bins,color=LIGHT if i==0 else TEAL)
        ax.set_xlim(0,12)
        ax.set_xticks(np.arange(0,13,2))
        ax.plot(distances[i],.92,'v',ms=4.3,color=RUST,transform=ax.get_xaxis_transform())
    axes[0].hist(all_dist[all_dist<1],bins=bins[bins<=1],color=RUST)
    axes[0].axvline(1,color=RUST,lw=1,ls='--')
    ax = axes[2]
    values = centroid_line_percent(geometry)
    bins = np.arange(-60,102,2)
    ax.hist(values,bins=bins,color=TEAL)
    ax.hist(values[values>=40],bins=bins[bins>=40],color=RUST)
    ax.axvline(40,color=RUST,ls='--',lw=1)
    for k, v in enumerate(centroid_line_percent(selected)):
        ax.plot(v,.94-.09*k,'v',ms=4.3,color=RUST,transform=ax.get_xaxis_transform())
    ax.set_xlim(-60,100)
    ax.set_xticks([-50,0,40,100])
    note(fig,LEFT[0]+.015,.312,f'{(all_dist<1).sum():,} clicks below 1 µm. The axis shows 0–12 µm.')
    note(fig,LEFT[1]+.015,.312,f'Median {shared_dist.median():.2f} µm. Sharing a mask defines this group.')
    note(fig,LEFT[2]+.015,.312,f'{(values>=40).sum():,} assigned clicks at or above 40%.')


def effects(fig, spacing, scores):
    heading(fig,LEFT[0],.264,'g','Fate of the original clicks')
    note(fig,LEFT[0]+.019,.236,f'{len(spacing):,} clicks before exclusions')
    status = spacing.status
    fates = [('Coincident clicks', (status==1).sum(), 'Excluded'),
             ('Shared mask', (status==2).sum(), 'Excluded'),
             ('Outside a mask', (status>=3).sum(), 'Scored as miss'),
             ('Unique mask', (status==0).sum(), 'Scored on identity')]
    for i,(name,count,action) in enumerate(fates):
        y = .198-.031*i
        fig.text(.054,y,name,fontsize=8.3)
        fig.text(.207,y,f'{count:,}',ha='right',fontsize=8.7,weight='bold')
        fig.text(.219,y,action,fontsize=8,color=GRAY)
    note(fig,.054,.071,'The strict benchmark retains 115,507 clicks.\nThe midpoint cutoff is a sensitivity analysis.')

    heading(fig,LEFT[1],.264,'h','Tracking accuracy before and after the 40% cutoff')
    headers = ['Tracker','Masks','Assigned','All kept','Assigned','All kept']
    xs = [LEFT[1]+.019,.563,.737,.806,.895,.962]
    for x,string in [(np.mean(xs[2:4]),'Strict benchmark'),(np.mean(xs[4:]),'With 40% cutoff')]:
        fig.text(x,.228,string,ha='center',fontsize=8.3,weight='bold',color=TEAL)
    for i,(x,txt) in enumerate(zip(xs,headers)):
        fig.text(x,.205,txt,ha='left' if i<2 else 'right',fontsize=7.8,color=GRAY)
    native = scores[scores.cohort=='native']
    base = native[native.cutoff.isna()].set_index(['method','masks'])
    cut = native[(native.cutoff==40)&native.upper.isna()].set_index(['method','masks'])
    methods = [('NeRVE','NeRVE'),('BarlowTrack base','NeRVE'),('BarlowTrack base','StarDist'),
               ('fDNC','StarDist'),('BarlowTrack trial 59','StarDist')]
    for i,key in enumerate(methods):
        y = .181-.025*i
        fig.text(xs[0],y,key[0],fontsize=8.7)
        fig.text(xs[1],y,key[1],fontsize=8.5)
        values = [row.loc[key,metric] for row in (base,cut) for metric in ['accuracy_assigned','accuracy_kept']]
        for x,v in zip(xs[2:],values):
            fig.text(x,y,f'{100*v:.1f}%',ha='right',fontsize=8.7,weight='bold' if i in (0,4) else 'normal')
    common = scores[(scores.cohort=='common retained') & (scores.cutoff==40) & scores.upper.isna()]
    nv = common[common.method=='NeRVE'].iloc[0]
    bt = common[common.method=='BarlowTrack trial 59'].iloc[0]
    assert nv.kept == bt.kept
    note(fig,xs[0],.059,f'On the same {nv.kept:,} retained clicks after cutoff: NeRVE {100*nv.accuracy_kept:.2f}%, '
         f'BarlowTrack trial 59 {100*bt.accuracy_kept:.2f}%.',8.4)
    note(fig,xs[0],.033,'Original paper evaluation: NeRVE 82.9%, fDNC 79.1%, BarlowTrack (label propagation) 97.4%.',7.8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('revision-root','audit','reviewed','spacing','scores','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args = parser.parse_args()
    root = args.revision_root
    project = root/'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    sd = zarr.open(str(project/'1-segmentation/masks.zarr'),mode='r')
    spacing = pd.read_csv(args.spacing).set_index(['t','neuron'],verify_integrity=True)
    scores = pd.read_csv(args.scores)
    geometry = pd.read_csv(args.audit/'geometry.csv.gz')
    peaks = pd.read_csv(args.audit/'example_candidates.csv')
    selected = pd.read_csv(args.reviewed).merge(peaks,on=['neuron','t','nerve_label'],validate='one_to_one')
    selected = selected.merge(geometry,on=['neuron','t'],validate='one_to_one')
    assert len(selected)==4
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'text.color':INK,
                         'axes.labelcolor':INK,'axes.edgecolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY})
    fig = plt.figure(figsize=(11.5,8.0),facecolor='white')
    fig.text(.035,.976,'Assigning Leifer worm 1 manual clicks to segmented nuclei',
             fontsize=15.5,weight='bold',va='top')
    for i, (letter,title,subtitle) in enumerate([
            ('a','Two identities briefly coincide','Identities 010 (+) and 047 (○)  ·  frame'),
            ('b','Two clicks share one StarDist mask','Identities 002 (+) and 046 (○)  ·  frame'),
            ('c','One click between two nuclei','Four reviewed clicks  ·  identity / frame')]):
        heading(fig,LEFT[i],.930,letter,title)
        note(fig,LEFT[i]+.019,.904,subtitle)
    with h5py.File(root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        data = (f['acquisition/CalciumImageSeries/data'],sd,
                f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data'])
        pos = f['processing/CalciumActivity/NeuronCentroids']
        dist_a = pair_examples(fig,*data,pos,spacing,['neuron_010','neuron_047'],[764,765,766],0)
        dist_b = pair_examples(fig,*data,pos,spacing,['neuron_002','neuron_046'],[1324,1325,1326],1)
        midpoint_examples(fig,selected,*data)
    note(fig,LEFT[0]+.024,.669,'Bars, 2 µm. Triangles in the histograms mark\nthe examples shown above each plot.')
    for i,(letter,title,sub) in enumerate([
            ('d','Spacing of all manual clicks',f'{len(spacing):,} clicks  ·  dashed line at 1 µm'),
            ('e','Spacing within shared masks',f'{(spacing.status==2).sum():,} clicks after removing coincidences'),
            ('f','Position between mask centroids','0% = assigned centroid  ·  50% = midpoint')]):
        heading(fig,LEFT[i],.566,letter,title)
        note(fig,LEFT[i]+.019,.537,sub)
    histograms(fig,spacing,geometry,selected,[dist_a,dist_b])
    effects(fig,spacing,scores)
    fig.savefig(args.out,dpi=300)
    plt.close(fig)


if __name__=='__main__':
    main()
