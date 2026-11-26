"""Render the standalone Leifer click-assignment supplement.

Inputs are the image review, click geometry, and leifer_click_cohorts outputs.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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


def mark_excluded(ax, xyz, half_width=3.2):
    x,y = xyz[:2]
    ax.add_patch(Rectangle((y-half_width,x-half_width),2*half_width,2*half_width,
                           fill=False,edgecolor='#ff4c47',linewidth=1.30,zorder=8))


def image_grid(fig, column, i, row, total, image, title, row_label):
    # All crops have equal aspect ratio and identical scaling within each column of images.
    left = LEFT[column] + .033
    step = (WIDTH[column] - .031) / total
    ax = fig.add_axes([left + step*i, .802 - .071*row, step-.006, .069])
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
                    mark_excluded(ax,local.mean(axis=0))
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
                if k==1:
                    mark_excluded(ax,local[0])


def histograms(fig, clicks, selected, scores, diagnostics):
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
            note(fig,left+.029,.448,f'{int(near.same_mask.sum()):,}/{int(near.clicks.sum()):,} clicks below 1 µm share the nearest click’s mask.\n'
                 'The illustrated pair usually lies 5.03 µm apart.',7.1)
        else:
            v = clicks.loc[clicks.nearest_click_um>=1,'projection'].dropna()
            bins = np.arange(-70,112,2)
            ax.hist(v,bins=bins,color=TEAL)
            ax.axvline(25,color=GRAY,ls=':',lw=.9,label='25%')
            ax.axvline(40,color=RUST,ls='--',lw=.9,label='40%')
            ax.legend(loc='upper left',fontsize=6.4,frameon=False,handlelength=1.2,borderpad=0)
            ax.set(xlim=(-70,110),xticks=[-50,0,50,100])
            ax.set_xlabel('From assigned centroid (0%) to rival (100%)',fontsize=7.8,labelpad=1)
            ax.text(.98,.42,'50% = halfway',transform=ax.transAxes,ha='right',color=GRAY,fontsize=7)
            for i,percent in enumerate(centroid_line_percent(selected)):
                ax.plot(percent,.93-.105*i,'v',ms=3.8,color=RUST,transform=ax.get_xaxis_transform())
            note(fig,left+.030,.605,f'{len(v):,} on-mask clicks after C (see E)',7.5)
            method = scores.loc[('BarlowTrack base','StarDist')]
            note(fig,left+.030,.448,'If all flagged clicks were excluded, BarlowTrack scores\n'
                 f'{100*method.loc["After 25% screen","accuracy"]:.2f}% at 25% and '
                 f'{100*method.loc["After 40% screen","accuracy"]:.2f}% at 40%.',7.1)


def text(fig,x,y,value,right=False,bold=False,size=8.1,color=INK):
    fig.text(x,y,value,ha='right' if right else 'left',va='center',fontsize=size,
             color=color,weight='bold' if bold else 'normal')


def rule(fig,x0,x1,y):
    fig.add_artist(plt.Line2D([x0,x1],[y,y],transform=fig.transFigure,lw=.55,color=LIGHT))


def accounting(fig,clicks,counts):
    heading(fig,.043,.395,'e','How the original clicks enter the reviewed score')
    original,after_c,review = [counts.loc[n] for n in ['All clicks','After coincidence','After review']]
    on = int(after_c.kept-after_c.offmask)
    nclose = int((clicks.nearest_click_um<1).sum())
    nreview = int(clicks.reviewed.sum())
    assert int(original.kept)-nclose==after_c.kept
    assert on == clicks.loc[clicks.nearest_click_um>=1,'projection'].notna().sum()
    assert on-nreview==review['unique']+review.shared_clicks
    assert review.offmask+review.shared_clicks+review['unique']==review.kept==after_c.kept-nreview
    text(fig,.074,.358,f'{original.kept:,} original clicks  −  {nclose:,} coincident clicks (A, C)  =  {after_c.kept:,} remaining',size=9.0)
    rule(fig,.074,.945,.340)
    text(fig,.074,.320,'Where the remaining clicks land',size=8.2,color=TEAL)
    text(fig,.557,.320,'Clicks kept for scoring',size=8.2,color=TEAL)
    for y,label,n in [(.296,'Inside a mask (shown in D)',on),(.272,'Outside all masks',after_c.offmask)]:
        text(fig,.074,y,label)
        text(fig,.476,y,f'{n:,}',True)
    text(fig,.074,.245,f'Exclude {nreview} reviewed on-mask clicks (B).',size=7.9)
    for y,label,n in [(.296,'One click in mask',review['unique']),(.272,'Shared mask (miss)',review.shared_clicks),
                      (.248,'Outside all masks (miss)',review.offmask)]:
        text(fig,.557,y,label)
        text(fig,.945,y,f'{n:,}',True)
    rule(fig,.557,.945,.235)
    text(fig,.557,.220,'Reviewed denominator')
    text(fig,.945,.220,f'{review.kept:,}',True)


def accuracies(fig,scores,counts):
    heading(fig,.043,.201,'f','Tracking accuracy on the same clicks')
    xs = [.074,.365,.529,.669,.810,.943]
    for x1,x2,title in [(xs[2],xs[3],'NeRVE masks'),(xs[4],xs[5],'StarDist masks')]:
        fig.text((x1+x2)/2-.03,.169,title,ha='center',fontsize=8.3,color=TEAL)
    for i,(x,title) in enumerate(zip(xs,['Tracker','Published*','All clicks','After review','All clicks','After review'])):
        text(fig,x,.151,title,right=i>0,size=7.8)
    rule(fig,xs[0],xs[-1],.139)
    data = []
    for name,paper in [('NeRVE',82.9),('fDNC',79.1),('BarlowTrack',97.4)]:
        row = [paper]
        for masks in ['NeRVE','StarDist']:
            method = 'BarlowTrack base' if name=='BarlowTrack' else name
            if masks=='StarDist' and name=='NeRVE':
                method = 'NeRVE (transferred)'
            for cohort in ['All clicks','After review']:
                row.append(100*scores.loc[(method,masks,cohort),'accuracy'])
        data.append(row)
    best = np.max(data,axis=0)
    for cohort in ['All clicks','After review']:
        assert (scores.xs(cohort,level='cohort').kept==counts.loc[cohort,'kept']).all()
    for i,(name,row) in enumerate(zip(['NeRVE','fDNC','BarlowTrack'],data)):
        y = .123-.020*i
        text(fig,xs[0],y,name)
        for k,v in enumerate(row):
            suffix = '*' if k==0 else ('†' if i==0 and k>=3 else '')
            val = f'{v:.1f}' if k==0 else f'{v:.2f}'
            text(fig,xs[k+1],y,val+'%'+suffix,True,v==best[k],8.1)
    note(fig,.074,.065,'* NeRVE and fDNC: mean accuracy on labeled template–test matches (Yu et al., Fig. 3C).\n'
         '   Published BarlowTrack tracked manual points only. All-click and reviewed scores include segmentation misses.\n'
         '† Released NeRVE tracks transferred onto StarDist masks. BarlowTrack uses the same base network throughout the reruns.',7.1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('revision-root','audit','reviewed','cohorts','diagnostics','out'):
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
    note(fig,LEFT[1]+.030,.903,'Reviewed examples by identity / frame',7.5)
    sd_root = args.revision_root/'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    sd = zarr.open(str(sd_root/'1-segmentation/masks.zarr'),mode='r')
    with h5py.File(args.revision_root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        data = (f['acquisition/CalciumImageSeries/data'],sd,f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data'])
        coincident_example(fig,*data,f['processing/CalciumActivity/NeuronCentroids'],clicks)
        midpoint_examples(fig,selected,*data)
    note(fig,LEFT[0]+.032,.687,'Red boxes mark excluded clicks in A and B.\nTriangles mark their positions below. Bars, 2 µm.',7.5)
    histograms(fig,clicks,selected,scores,pd.read_csv(args.diagnostics))
    accounting(fig,clicks,counts)
    accuracies(fig,scores,counts)
    fig.savefig(args.out,dpi=320)
    plt.close(fig)


if __name__=='__main__':
    main()
