"""Render the standalone Leifer click-assignment supplement.

Inputs are the image review, click geometry, and leifer_click_cohorts outputs.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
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
LEFT = [.043, .503]
WIDTH = [.408, .455]


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=10.6, weight='bold', va='top', color=TEAL)
    fig.text(x + .030, y, title, fontsize=10.1, weight='bold', va='top')


def note(fig, x, y, string, size=8):
    fig.text(x, y, string, color=GRAY, fontsize=size, va='top', linespacing=1.35)


def click(ax, xy, second=False):
    x, y = xy
    marker, color = ('o', GOLD) if second else ('+', CYAN)
    for edge, width in [('#17232b', 1.75), (color, 1.0)]:
        ax.plot(y, x, marker, ms=5.2, mec=edge, mfc='none', mew=width)


def mark_excluded(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#ff514e')
        spine.set_linewidth(1.2)


def image_grid(fig, column, i, row, total, image, title, row_label):
    # All crops have equal aspect ratio and identical scaling within each column of images.
    left = LEFT[column] + .033
    step = (WIDTH[column] - .031) / total
    ax = fig.add_axes([left + step*i, .802 - .073*row, step-.006, .067])
    lo, hi = np.percentile(image, [2, 99.7])
    ax.imshow(image, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if row == 0:
        ax.set_title(title, fontsize=7.2, pad=1.2)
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


def coincident_example(fig, raw, sd, nv, positions, clicks):
    names = ['neuron_010','neuron_047']
    for i,t in enumerate([764,765,766]):
        points = np.stack([positions[n]['data'][t] for n in names])
        red, _, _, local = crop(raw,sd,nv,t,points,half=14)
        distance = np.linalg.norm((points[0]-points[1])*SPACING)
        if i==1:
            assert (clicks.loc[(clicks.t==t)&clicks.neuron.isin(names),'status']==1).all()
        for k,label in enumerate(['Raw','Clicks']):
            ax = image_grid(fig,0,i,k,3,red,f'{t}',label)
            if k:
                click(ax,local[1,:2],second=True)
                click(ax,local[0,:2])
                if i==1:
                    mark_excluded(ax)
                ax.text(.5,-.07,f'{distance:.2f} µm',transform=ax.transAxes,ha='center',va='top',fontsize=7)


def midpoint_examples(fig, selected, raw, sd, nv):
    for i, row in enumerate(selected.itertuples()):
        red, current, original, local = crop(raw,sd,nv,int(row.t),np.array([[row.x,row.y,row.z]]),half=13)
        voxel = tuple(np.rint(local[0]).astype(int))
        assert original[voxel] == row.nerve_label < 1000 and current[voxel] == row.reference
        for k, label in enumerate(['Raw','StarDist','NeRVE']):
            ax = image_grid(fig,1,i,k,len(selected),red,f'{row.neuron[-3:]} / {row.t}',label)
            if k == 1:
                outline(ax,current,row.reference,GREEN)
                outline(ax,current,row.rival,PINK)
            if k == 2:
                outline(ax,original,row.nerve_label,GOLD)
            if k:
                click(ax,local[0,:2])
                mark_excluded(ax)


def histograms(fig, clicks, selected, diagnostics):
    for column,title in enumerate(['Distance to the nearest other click','Position on the centroid line']):
        left = LEFT[column]
        heading(fig,left,.627,'cd'[column],title)
        ax = fig.add_axes([left+.062,.492,WIDTH[column]-.073,.096])
        ax.set_ylabel('Clicks',fontsize=7,labelpad=0)
        ax.tick_params(labelsize=7,length=2)
        ax.spines[['top','right']].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n,pos: f'{n/1000:g}k' if n>=1000 else f'{n:g}'))
        if column==0:
            ax.text(.98,.87,'<1 µm excluded',transform=ax.transAxes,ha='right',color=RUST,fontsize=7)
            v = clicks.nearest_click_um
            bins = np.arange(0,12.25,.25)
            ax.hist(v,bins=bins,color=LIGHT)
            ax.hist(v[v<1],bins=bins[bins<=1],color=RUST)
            ax.axvline(1,color=RUST,ls='--',lw=.9)
            ax.set(xlim=(0,12),xticks=[0,1,3,6,9,12])
            ax.set_xlabel('3D inter-click distance (µm)',fontsize=7.8,labelpad=1)
            ax.plot(.26,.89,'v',ms=3.8,color=RUST,transform=ax.get_xaxis_transform())
            note(fig,left+.029,.605,f'{len(v):,} original clicks',7.5)
            near = diagnostics[diagnostics.measure.str.startswith('spacing') & (diagnostics.upper<=1)]
            note(fig,left+.029,.448,f'{int(near.same_mask.sum())} of {int(near.clicks.sum())} clicks below 1 µm share a mask.',7.6)
        else:
            v = clicks.loc[clicks.nearest_click_um>=1,'projection'].dropna()
            bins = np.arange(-70,112,2)
            ax.hist(v,bins=bins,color=LIGHT)
            ax.hist(v[v>=40],bins=bins[bins>=40],color=RUST)
            for cutoff,color,style in [(30,GRAY,':'),(40,RUST,'--')]:
                ax.axvline(cutoff,color=color,ls=style,lw=1.1)
            ax.set(xlim=(-70,110),xticks=[-50,0,50,100])
            ax.set_xlabel('Assigned centroid (0%) to nearest rival (100%)',fontsize=7.8,labelpad=1)
            for i,percent in enumerate(centroid_line_percent(selected)):
                assert percent >= 40
                ax.plot(percent,.72-.105*i,'v',ms=3.8,color=RUST,transform=ax.get_xaxis_transform())
            ax.text(.99,.93,'≥40% excluded',transform=ax.transAxes,ha='right',va='top',color=RUST,fontsize=7.3)
            ax.text(.99,.77,'30% comparison',transform=ax.transAxes,ha='right',va='top',color=GRAY,fontsize=7.1)
            note(fig,left+.030,.605,f'{len(v):,} clicks inside StarDist masks after C',7.5)
            note(fig,left+.030,.448,'40% lies just before the midpoint (50%).',7.6)


def text(fig,x,y,value,right=False,bold=False,size=8.1,color=INK):
    fig.text(x,y,value,ha='right' if right else 'left',va='center',fontsize=size,
             color=color,weight='bold' if bold else 'normal')


def rule(fig,x0,x1,y):
    fig.add_artist(plt.Line2D([x0,x1],[y,y],transform=fig.transFigure,lw=.55,color=LIGHT))


def accounting(fig,clicks,counts):
    heading(fig,.043,.405,'e','Which clicks enter the tracking score?')
    n = len(clicks)
    close = clicks.nearest_click_um.lt(1)
    after_c = clicks.loc[~close]
    assert n==counts.loc['All clicks','kept'] and len(after_c)==counts.loc['After coincidence','kept']
    rows = []
    removed = []
    for cutoff in (40,30):
        excluded = after_c.projection.ge(cutoff)
        final = after_c.loc[~excluded]
        cohort = counts.loc[f'After {cutoff}% screen']
        on = final.sd_label.gt(0)
        shared = on & final.duplicated(['t','sd_label'],keep=False)
        fates = [(on & ~shared).sum(),shared.sum(),(~on).sum()]
        assert sum(fates)==len(final)==cohort.kept and list(cohort[['unique','shared_clicks','offmask']])==fates
        assert after_c.projection.notna().sum()==after_c.sd_label.gt(0).sum()
        assert not final.reviewed.any()
        removed.append(excluded.sum())
        rows.append(fates+[len(final)])

    text(fig,.074,.366,f'{n:,} original clicks',size=9.0)
    text(fig,.089,.341,f'− {close.sum():,} less than 1 µm apart',size=8.3,color=RUST)
    rule(fig,.074,.452,.326)
    text(fig,.074,.309,f'{len(after_c):,} remain after C',size=9)
    text(fig,.074,.279,'Apply one centroid cutoff (D)',size=8.0)
    text(fig,.090,.255,f'Primary ≥40%     − {removed[0]:,} clicks',size=8.2,color=RUST)
    text(fig,.090,.232,f'Alternative ≥30%     − {removed[1]:,} clicks',size=8.2)
    fig.add_artist(FancyArrowPatch((.459,.267),(.507,.267),transform=fig.transFigure,
                                   arrowstyle='-|>',mutation_scale=9,color=GRAY,linewidth=.9))
    text(fig,.526,.368,'StarDist masks after exclusions',size=9,color=TEAL)
    xs = [.850,.951]
    text(fig,.526,.340,'Where the click lands',size=7.8)
    for x,label in zip(xs,['40%','30%']):
        text(fig,x,.340,label,True,size=8.2)
    rule(fig,.526,.951,.328)
    for i,(label,y) in enumerate(zip(['Alone in a mask','Shares a mask (miss)','Outside all masks (miss)','Total scored in F'],
                                     [.309,.286,.263,.232])):
        text(fig,.526,y,label,size=7.8)
        for x,values in zip(xs,rows):
            text(fig,x,y,f'{values[i]:,}',right=True,size=8.0)
    rule(fig,.526,.951,.249)


def accuracies(fig,scores,counts,pairwise):
    heading(fig,.043,.205,'f','Tracking accuracy on labeled pairs and on clicks (%)')
    cols = [.060,.234,.341,.450,.545,.620,.731,.844,.935]
    for left,right,label in [(.178,.392,'IDs in both volumes'),(.406,.661,'NeRVE masks'),(.677,.972,'StarDist masks')]:
        fig.text((left+right)/2,.166,label,ha='center',fontsize=8.5,color=TEAL)
        rule(fig,left,right,.160)
    text(fig,cols[0],.138,'Tracker',size=8.0)
    for x,label in zip(cols[1:],['Published\nYu et al.','Local range\n5 templates','All','40%','30%','All','40%','30%']):
        fig.text(x,.138,label,ha='center',va='center',fontsize=7.5,linespacing=1.1)
    rule(fig,.060,.972,.118)
    cohorts = ['All clicks','After 40% screen','After 30% screen']
    methods = ['NeRVE','fDNC','BarlowTrack']
    data,ceilings = [],[]
    for mask in ['NeRVE','StarDist']:
        for cohort in cohorts:
            group = scores.xs((mask,cohort),level=('segmentation','cohort'))
            assert group.kept.eq(counts.loc[cohort,'kept']).all() and group.ceiling.nunique()==1
            np.testing.assert_allclose(group.accuracy,group.correct/group.kept)
            np.testing.assert_allclose(group.ceiling,group.assignable/group.kept)
            ceilings.append(100*group.ceiling.iloc[0])
            nerve = 'NeRVE (transferred)' if mask=='StarDist' else 'NeRVE'
            data.append(100*group.loc[[nerve,'fDNC','BarlowTrack base'],'accuracy'].to_numpy())
    for i,name in enumerate(methods):
        y = .104-.021*i
        text(fig,cols[0],y,name,size=8.1)
        local = 100*pairwise.loc[pairwise.method==name,'mean_pair_accuracy']
        entries = [(['82.9','79.1','—'][i],i==0),
                   ((f'{local.min():.1f}–{local.max():.1f}' if len(local) else '—'),False)]
        entries.extend([(f'{col[i]:.2f}',col[i]==max(col)) for col in data])
        for x,(value,bold) in zip(cols[1:],entries):
            fig.text(x,y,value,ha='center',va='center',fontsize=7.9,weight='bold' if bold else 'normal')
    rule(fig,.060,.972,.049)
    text(fig,cols[0],.031,'Ceiling',size=8.1,color=TEAL)
    for x,value in zip(cols[1:],[100,100]+ceilings):
        fig.text(x,.031,'100' if value==100 else f'{value:.2f}',ha='center',va='center',fontsize=7.9,color=TEAL)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('revision-root','audit','reviewed','cohorts','diagnostics','pairwise','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    args = p.parse_args()
    clicks = pd.read_csv(args.cohorts/'clicks.csv.gz')
    counts = pd.read_csv(args.cohorts/'counts.csv').set_index('cohort')
    scores = pd.read_csv(args.cohorts/'scores.csv').set_index(['method','segmentation','cohort']).sort_index()
    geometry = pd.read_csv(args.audit/'geometry.csv.gz')
    selected = pd.read_csv(args.reviewed).merge(geometry,on=['t','neuron'],validate='one_to_one')
    assert len(selected)==clicks.reviewed.sum()==4
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,
                         'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GRAY,
                         'xtick.color':GRAY,'ytick.color':GRAY})
    fig = plt.figure(figsize=(7.05,8.25),facecolor='white')
    fig.text(.043,.970,'Assigning Leifer worm 1 clicks to segmented nuclei',fontsize=13.4,va='top',weight='bold')
    heading(fig,LEFT[0],.928,'a','Two labels on one nucleus')
    heading(fig,LEFT[1],.928,'b','A click between two nuclei')
    note(fig,LEFT[0]+.030,.903,'Identities 010 (+) and 047 (○) by frame',7.5)
    note(fig,LEFT[1]+.030,.903,'Examples by identity / frame',7.5)
    sd_root = args.revision_root/'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    sd = zarr.open(str(sd_root/'1-segmentation/masks.zarr'),mode='r')
    with h5py.File(args.revision_root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        data = (f['acquisition/CalciumImageSeries/data'],sd,f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data'])
        coincident_example(fig,*data,f['processing/CalciumActivity/NeuronCentroids'],clicks)
        midpoint_examples(fig,selected,*data)
    note(fig,LEFT[0]+.032,.687,'Red borders mark examples of excluded clicks.\nTriangles locate them in C and D. Bars, 2 µm.',7.5)
    histograms(fig,clicks,selected,pd.read_csv(args.diagnostics))
    accounting(fig,clicks,counts)
    accuracies(fig,scores,counts,pd.read_csv(args.pairwise))
    fig.savefig(args.out,dpi=320)
    plt.close(fig)


if __name__=='__main__':
    main()
