"""Render the standalone Leifer click-assignment supplement.

Inputs are the image review, click geometry, and leifer_click_cohorts outputs.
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


def histograms(fig, clicks, selected):
    for column,title in enumerate(['Distance to the nearest other click','Position on the centroid line']):
        left = LEFT[column]
        heading(fig,left,.627,'cd'[column],title)
        ax = fig.add_axes([left+.062,.476,WIDTH[column]-.073,.112])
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
            ax.set_xlabel('Inter-click distance (µm)',fontsize=7.8,labelpad=1)
            ax.plot(.26,.89,'v',ms=3.8,color=RUST,transform=ax.get_xaxis_transform())
            note(fig,left+.029,.605,f'{len(v):,} clicks before exclusions',7.5)
        else:
            v = clicks.loc[clicks.nearest_click_um>=1,'projection'].dropna()
            bins = np.arange(-70,112,2)
            ax.hist(v,bins=bins,color=TEAL)
            ax.hist(v[v>=40],bins=bins[bins>=40],color=RUST)
            ax.axvline(40,color=RUST,ls='--',lw=.9)
            ax.set(xlim=(-70,110),xticks=[-50,0,40,100])
            ax.set_xlabel('Projection towards competing centroid (%)',fontsize=7.8,labelpad=1)
            ax.text(.98,.37,'≥40% review screen',transform=ax.transAxes,ha='right',color=RUST,fontsize=7)
            for i,percent in enumerate(centroid_line_percent(selected)):
                ax.plot(percent,.93-.105*i,'v',ms=3.8,color=RUST,transform=ax.get_xaxis_transform())
            note(fig,left+.030,.605,f'{len(v):,} on-mask clicks after the 1 µm rule',7.5)


def text(fig,x,y,value,right=False,bold=False,size=8.1,color=INK):
    fig.text(x,y,value,ha='right' if right else 'left',va='center',fontsize=size,
             color=color,weight='bold' if bold else 'normal')


def rule(fig,x0,x1,y):
    fig.add_artist(plt.Line2D([x0,x1],[y,y],transform=fig.transFigure,lw=.55,color=LIGHT))


def accounting(fig,clicks,counts,evidence):
    heading(fig,.043,.417,'e','Which clicks are excluded or counted as misses?')
    x = [.074,.703,.940]
    text(fig,x[0],.373,'Click category')
    text(fig,x[1],.373,'All clicks',True)
    text(fig,x[2],.373,'After review',True)
    rule(fig,x[0],x[2],.361)
    all_clicks,review = [counts.loc[n] for n in ['All clicks','After review']]
    rows = [('Two identities <1 µm apart (excluded)',0,(clicks.nearest_click_um<1).sum()),
            ('Reviewed click between nuclei (excluded)',0,clicks.reviewed.sum()),
            ('Multiple remaining clicks in one mask (miss)',all_clicks.shared_clicks,review.shared_clicks),
            ('Click outside all masks (miss)',all_clicks.offmask,review.offmask),
            ('Scored against one mask',all_clicks['unique'],review['unique'])]
    for i,(label,n,m) in enumerate(rows):
        y = .346-i*.019
        text(fig,x[0],y,label)
        text(fig,x[1],y,f'{n:,}',True)
        text(fig,x[2],y,f'{m:,}',True)
    rule(fig,x[0],x[2],.258)
    text(fig,x[0],.245,'Denominator for tracking accuracy')
    text(fig,x[1],.245,f'{all_clicks.kept:,}',True)
    text(fig,x[2],.245,f'{review.kept:,}',True)
    screened = counts.loc['After 40% screen']
    two_peaks = (evidence.after_screen & (evidence.two_peak_labels>=2)).sum()
    note(fig,.074,.225,f'After the ≥40% screen, {screened.shared_clicks:,} clicks share {screened.shared_objects:,} masks. '
         f'Of {screened.two_native_centers} with two clicked NeRVE centers, {two_peaks} show two peaks.',7.25)


def accuracies(fig,scores):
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
    for i,(name,row) in enumerate(zip(['NeRVE','fDNC','BarlowTrack'],data)):
        y = .123-.020*i
        text(fig,xs[0],y,name)
        for k,v in enumerate(row):
            suffix = '*' if k==0 else ('†' if i==0 and k>=3 else '')
            val = f'{v:.1f}' if k==0 else f'{v:.2f}'
            text(fig,xs[k+1],y,val+'%'+suffix,True,v==best[k],8.1)
    note(fig,.074,.065,'* Original evaluations. BarlowTrack tracked only manual points. NeRVE and fDNC used their published protocols.\n'
         '† Released NeRVE tracks transferred to StarDist masks. BarlowTrack uses the same base network on both masks.',7.2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('revision-root','audit','reviewed','cohorts','evidence','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    args = p.parse_args()
    clicks = pd.read_csv(args.cohorts/'clicks.csv.gz')
    counts = pd.read_csv(args.cohorts/'counts.csv').set_index('cohort')
    scores = pd.read_csv(args.cohorts/'scores.csv').set_index(['method','segmentation','cohort'])
    geometry = pd.read_csv(args.audit/'geometry.csv.gz')
    selected = pd.read_csv(args.reviewed).merge(geometry,on=['t','neuron'],validate='one_to_one')
    assert len(selected)==clicks.reviewed.sum()==4
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,
                         'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GRAY,
                         'xtick.color':GRAY,'ytick.color':GRAY})
    fig = plt.figure(figsize=(7.05,8.25),facecolor='white')
    fig.text(.043,.970,'Assigning Leifer worm 1 clicks to segmented nuclei',fontsize=13.4,va='top',weight='bold')
    heading(fig,LEFT[0],.928,'a','Two identities briefly coincide')
    heading(fig,LEFT[1],.928,'b','Click between two visible nuclei')
    note(fig,LEFT[0]+.030,.903,'Identities 010 (+) and 047 (○) by frame',7.5)
    note(fig,LEFT[1]+.030,.903,'Reviewed examples by identity / frame',7.5)
    sd_root = args.revision_root/'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    sd = zarr.open(str(sd_root/'1-segmentation/masks.zarr'),mode='r')
    with h5py.File(args.revision_root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        data = (f['acquisition/CalciumImageSeries/data'],sd,f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data'])
        coincident_example(fig,*data,f['processing/CalciumActivity/NeuronCentroids'],clicks)
        midpoint_examples(fig,selected,*data)
    note(fig,LEFT[0]+.032,.687,'Bars, 2 µm. Triangles below mark\nthe examples in each column.',7.5)
    histograms(fig,clicks,selected)
    note(fig,LEFT[1]+.055,.438,'0% = assigned centroid     50% = halfway.',7.2)
    accounting(fig,clicks,counts,pd.read_csv(args.evidence))
    accuracies(fig,scores)
    fig.savefig(args.out,dpi=320)
    plt.close(fig)


if __name__=='__main__':
    main()
