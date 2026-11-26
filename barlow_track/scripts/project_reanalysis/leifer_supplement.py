"""Render the standalone Leifer click-assignment supplement.

Inputs are the image review, click geometry, and leifer_click_cohorts outputs.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import zarr
from scipy.stats import norm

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


def histograms(fig, clicks, selected, mixture, diagnostics):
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
            fit = mixture.query("cohort=='all' and components==2")
            assert fit.n.eq(len(v)).all()
            grid = np.linspace(bins.min(),bins.max(),800)
            curves = [r.weight*norm.pdf(grid,r.mean,r.sd)*len(v)*2 for r in fit.itertuples()]
            ax.plot(grid,sum(curves),color=INK,lw=1.0,label='Two-Gaussian fit')
            ax.plot(grid,curves[-1],color=RUST,ls=':',lw=1.2,label='Broader component')
            boundary = fit.upper_crossover.iloc[0]
            ax.axvline(boundary,color=RUST,ls='--',lw=.8)
            ax.legend(loc='upper right',fontsize=6.1,frameon=False,handlelength=1.35,borderpad=0)
            ax.set(xlim=(-70,110),xticks=[-50,0,50,100])
            ax.set_xlabel('From assigned centroid (0%) to rival (100%)',fontsize=7.8,labelpad=1)
            ax.text(.98,.32,'50% = halfway',transform=ax.transAxes,ha='right',color=GRAY,fontsize=7)
            for i,percent in enumerate(centroid_line_percent(selected)):
                ax.plot(percent,.53-.087*i,'v',ms=3.8,color=RUST,transform=ax.get_xaxis_transform())
            note(fig,left+.030,.605,f'{len(v):,} on-mask clicks after C (see E)',7.5)
            crossings = mixture.query("cohort=='all' and components>1 and rank==1").sort_values('components')
            values = ', '.join(f'{v:.1f}' for v in crossings.upper_crossover)
            note(fig,left+.030,.448,f'Rightward crossovers: {values}% (2, 3, 4 components).\n'
                 'Each fitted density has one peak.',7.1)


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
    def center(x,y,label,size,color=INK):
        fig.text(x,y,label,ha='center',va='center',fontsize=size,color=color)

    def arrow(start,end):
        fig.add_artist(FancyArrowPatch(start,end,transform=fig.transFigure,arrowstyle='-|>',
                                       mutation_scale=7,color=GRAY,linewidth=.7))

    nodes = [( .138,original.kept,'Original clicks'),(.496,after_c.kept,'After C'),
             (.847,review.kept,'Reviewed clicks in F')]
    for x,n,label in nodes:
        center(x,.351,f'{n:,}',10.2)
        center(x,.332,label,7.7)
    for x1,x2,n,label in [(.216,.416,nclose,'<1 µm apart'),(.573,.768,nreview,'verified in images')]:
        arrow((x1,.350),(x2,.350))
        center((x1+x2)/2,.364,f'−{n:,}',8.5,RUST)
        center((x1+x2)/2,.332,label,7.5)
    center(.5,.300,'StarDist assignment of the reviewed clicks',8.0,TEAL)
    rule(fig,.099,.901,.286)
    for x,n,label in [(.203,review['unique'],'unique mask'),(.500,review.shared_clicks,'shared mask · miss'),
                      (.801,review.offmask,'off mask · miss')]:
        center(x,.270,f'{n:,}  {label}',8.0)


def accuracies(fig,scores,counts,pairwise,boundary):
    heading(fig,.043,.242,'f','Tracking accuracy and maximum possible score (%)')
    cols = [.060,.253,.400,.544,.664,.804,.940]
    for x1,x2,title in [(cols[1],cols[2],'Labeled volume pairs'),(cols[3],cols[4],'NeRVE masks'),
                        (cols[5],cols[6],'StarDist masks')]:
        fig.text((x1+x2)/2,.210,title,ha='center',fontsize=8.2,color=TEAL)
    for x,label in zip(cols[1:],['Published*','Local range*','All clicks','Reviewed','All clicks','Reviewed']):
        fig.text(x,.191,label,ha='center',fontsize=7.5)
    text(fig,cols[0],.196,'Tracker',size=7.8)
    rule(fig,.060,.974,.183)
    groups = [(mask,cohort) for mask in ['NeRVE','StarDist'] for cohort in ['All clicks','After review']]
    methods = ['NeRVE','fDNC','BarlowTrack']
    data,ceilings = [],[]
    for mask,cohort in groups:
        group = scores.xs((mask,cohort),level=('segmentation','cohort'))
        assert group.kept.eq(counts.loc[cohort,'kept']).all() and group.ceiling.nunique()==1
        ceilings.append(100*group.ceiling.iloc[0])
        data.append([100*group.loc[('NeRVE (transferred)' if mask=='StarDist' else 'NeRVE'),'accuracy'],
                     100*group.loc['fDNC','accuracy'],100*group.loc['BarlowTrack base','accuracy']])
    for i,name in enumerate(methods):
        y = .169-.020*i
        text(fig,cols[0],y,name,size=8.0)
        local = 100*pairwise.loc[pairwise.method==name,'mean_pair_accuracy']
        entries = [(['82.9','79.1','—'][i],i==0),
                   ((f'{local.min():.1f}–{local.max():.1f}' if len(local) else '—'),False)]
        entries.extend([(f'{col[i]:.2f}'+('†' if i==0 and j>=2 else ''),col[i]==max(col))
                        for j,col in enumerate(data)])
        for x,(value,bold) in zip(cols[1:],entries):
            fig.text(x,y,value,ha='center',va='center',fontsize=7.9,weight='bold' if bold else 'normal')
    rule(fig,.060,.974,.116)
    text(fig,cols[0],.103,'Scoring ceiling',size=7.8,color=TEAL)
    for x,value in zip(cols[1:],[100,100]+ceilings):
        fig.text(x,.103,f'{value:g}' if value==100 else f'{value:.2f}',ha='center',va='center',fontsize=7.9,color=TEAL)
    native = scores.xs(('NeRVE','All clicks'),level=('segmentation','cohort'))
    text(fig,.060,.080,f'Among uniquely assigned NeRVE-mask clicks, NeRVE scores {100*native.loc["NeRVE","accuracy_assigned"]:.2f}% '
         f'and fDNC {100*native.loc["fDNC","accuracy_assigned"]:.2f}%.',size=7.5,color=GRAY)
    method = scores.loc[('BarlowTrack base','StarDist')]
    text(fig,.060,.060,'If every on-mask click at or above a cutoff were removed after C (BarlowTrack on StarDist)',size=7.8)
    for x,cohort,threshold in [( .065,'After two-component crossover',boundary),
                               (.378,'After 25% screen',25),(.700,'After 40% screen',40)]:
        row = method.loc[cohort]
        number = counts.loc['After coincidence','kept']-row.kept
        text(fig,x,.040,f'≥{threshold:.1f}%: {number:,.0f} removed',size=7.4,color=GRAY)
        text(fig,x,.022,f'{row.correct:,.0f}/{row.kept:,.0f} = {100*row.accuracy:.2f}%',size=7.4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('revision-root','audit','reviewed','cohorts','diagnostics','mixture','pairwise','out'):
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
    mixture = pd.read_csv(args.mixture)
    histograms(fig,clicks,selected,mixture,pd.read_csv(args.diagnostics))
    accounting(fig,clicks,counts)
    boundary = mixture.query("cohort=='all' and components==2 and rank==1").upper_crossover.item()
    accuracies(fig,scores,counts,pd.read_csv(args.pairwise),boundary)
    fig.savefig(args.out,dpi=320)
    plt.close(fig)


if __name__=='__main__':
    main()
