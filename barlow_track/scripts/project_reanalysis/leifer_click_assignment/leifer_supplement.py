"""Render the standalone Leifer click-assignment supplement.

Inputs are the image review, click geometry, leifer_click_cohorts outputs and the merge-signature
rates of leifer_merge_signatures.py. Positions are on the click-independent axis (`position`: own
centroid -> its nearest StarDist neighbour). BarlowTrack is trial 59, mean of five training replicates.
"""
import json
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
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
LAVENDER = '#b7a3ff'
CYAN = '#59e8ff'
RUST = '#a54538'
CLICK_DISTANCE = 'Distance between clicks'
CENTROID_POSITION = 'Position towards the nearest neighbour'
T59 = [f'BarlowTrack trial 59 rep {k}' for k in range(5)]
SPACING = np.array([.3226, .3226, 1.5])
LEFT = [.043, .503]
WIDTH = [.408, .455]
# Panel E and both mask groups in F use these columns in the same order.
COHORTS = [('All','After coincidence',None),('40%','After 40% screen',40),('30%','After 30% screen',30),
           ('25%','After 25% screen',25)]

# The first three columns follow one identity/pair. The rest are separate volumes.
PAIR_FRAMES = [(t,'010','047') for t in (764,765,766)] + [
    (1482,'068','078'),(593,'006','071'),(682,'055','063')]
MIDPOINT_FRAMES = [(t,'002') for t in (1314,1315,1316)] + [
    (1518,'023'),(761,'023'),(1223,'051')]


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=10.6, weight='bold', va='top', color=TEAL)
    fig.text(x + .030, y, title, fontsize=10.1, weight='bold', va='top')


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


def image_grid(fig, column, i, row, total, image, title, row_label, identity):
    # All crops have equal aspect ratio and identical scaling within each column of images.
    left = [.055,.535][column]
    step = .422 / total
    xpos = left + step*i + (.014 if i>=3 else 0)
    ax = fig.add_axes([xpos, .861 - .067*row, step-.003, .066])
    if row==0 and (i==1 or i>=3):
        fig.text(xpos+(step-.003)/2,.950,identity,ha='center',fontsize=6.9,color=GRAY)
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
            ax = image_grid(fig,0,i,k,len(PAIR_FRAMES),red,str(t),label,first+'/'+second)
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
            ax = image_grid(fig,1,i,k,len(selected),red,str(row.t),label,row.neuron[-3:])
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


def histograms(fig, clicks, selected, pair_distances, merge):
    for column,title in enumerate([CLICK_DISTANCE,CENTROID_POSITION]):
        left = LEFT[column]
        heading(fig,left,.665,'cd'[column],title)
        ax = fig.add_axes([left+.062,.519,WIDTH[column]-.073,.112])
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
            ax.set_xlabel(f'{CLICK_DISTANCE} (µm)',fontsize=7.8,labelpad=1)
            for i,distance in enumerate(pair_distances[pair_distances<1]):
                ax.plot(distance,.89-.12*i,'v',ms=3.5,color=RUST,transform=ax.get_xaxis_transform())
        else:
            v = clicks.loc[clicks.nearest_click_um>=1,'position'].dropna()
            bins = np.arange(-70,112,2)
            ax.hist(v,bins=bins,color=LIGHT)
            ax.hist(v[v>=30],bins=bins[bins>=30],color=RUST)
            ax.axvline(25,color=GRAY,ls='-.',lw=.9,label='25% cutoff')
            ax.axvline(30,color=RUST,ls='--',lw=1.05,label='30% cutoff')
            ax.axvline(40,color=INK,ls=':',lw=1.05,label='40% cutoff')
            ax.set(xlim=(-70,110),xticks=[-50,0,30,50,100])
            ax.set_xlabel(f'{CENTROID_POSITION} (%)',fontsize=7.8,labelpad=1)
            for i,percent in enumerate(selected.position[selected.position>=25]):
                ax.plot(percent,.82-.10*i,'v',ms=3.5,color=RUST if percent>=30 else GRAY,
                        transform=ax.get_xaxis_transform())
            # Image evidence on the same axis: NeRVE detections spanning both StarDist objects.
            rate, summary = merge
            twin = ax.twinx()
            mid = (rate.lo + rate.hi) / 2
            twin.plot(mid,100*rate.rate,'.',ms=2.2,color=TEAL,alpha=.55)
            twin.step(np.r_[rate.lo,rate.hi.iloc[-1]],100*np.r_[rate.fit,rate.fit.iloc[-1]],where='post',color=TEAL,lw=1.1)
            twin.text(84,100*rate.fit.iloc[-1]-6,'one NeRVE\ndetection over\nboth masks',color=TEAL,fontsize=6.3,
                      ha='center',va='top',linespacing=1.0)
            b = summary['halfway_spans_ab']['boundary_pct']
            twin.plot(b,100*np.interp(b,rate.lo,rate.fit),'D',ms=3.4,color=TEAL,mec='white',mew=.5)
            twin.set_ylim(0,100)
            twin.set_ylabel('Spanning (%)',fontsize=7,color=TEAL,labelpad=1)
            twin.tick_params(labelsize=7,length=2,colors=TEAL)
            twin.spines[['top']].set_visible(False)
            twin.spines['right'].set_color(TEAL)
            ax.legend(loc='upper left',frameon=False,fontsize=7.0,handlelength=1.4,borderpad=.1,labelspacing=.3)


def text(fig,x,y,value,right=False,bold=False,size=8.1,color=INK):
    fig.text(x,y,value,ha='right' if right else 'left',va='center',fontsize=size,
             color=color,weight='bold' if bold else 'normal')


def rule(fig,x0,x1,y):
    fig.add_artist(plt.Line2D([x0,x1],[y,y],transform=fig.transFigure,lw=.55,color=LIGHT))


def accounting(fig,clicks,counts):
    heading(fig,.043,.459,'e','Which clicks enter each mask-based score?')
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

    text(fig,.060,.420,f'{len(clicks):,} manual clicks',size=8.6,color=TEAL)
    assert len(clicks)==counts.loc['All clicks','kept']
    close = len(clicks)-len(after_c)
    text(fig,.060,.389,f'<1 µm     −{close:,} ({close/len(clicks):.2%})',size=8.3)
    text(fig,.060,.363,f'All = {len(after_c):,} clicks',size=8.4)
    rule(fig,.060,.364,.348)
    for (label,cohort,_),y in zip(COHORTS[1:],[.327,.303,.279]):
        removed = len(after_c)-counts.loc[cohort,'kept']
        text(fig,.060,y,f'≥{label}     −{removed:,} ({removed/len(after_c):.2%})',size=8.2)
    text(fig,.390,.420,'Where the scored clicks land on StarDist masks',size=8.6,color=TEAL)
    cols = [.692,.781,.872,.963]
    for x,(label,_,_) in zip(cols,COHORTS):
        text(fig,x,.385,label,right=True,size=8.1)
    rule(fig,.390,.961,.372)
    for field,label,y in [('unique','Alone in a mask',.355),('shared_clicks','Shares a mask (miss)',.332),
                          ('offmask','Outside masks (miss)',.309),('kept','Clicks scored in f',.278)]:
        text(fig,.390,y,label,size=7.9)
        for x,(_,cohort,_) in zip(cols,COHORTS):
            text(fig,x,y,f'{counts.loc[cohort,field]:,}',right=True,size=8.0)
    rule(fig,.390,.961,.294)


def accuracies(fig,scores,counts,pairwise):
    heading(fig,.043,.248,'f','Tracking accuracy (%)')
    cols = [.051,.204,.309,.412,.485,.558,.631,.717,.790,.863,.936]
    for left,right,label in [(.157,.368,'IDs in both volumes'),(.377,.663,'NeRVE masks'),(.675,.974,'StarDist masks')]:
        fig.text((left+right)/2,.196,label,ha='center',fontsize=8.5,color=TEAL)
        rule(fig,left,right,.190)
    text(fig,cols[0],.169,'Tracker',size=8.0)
    headers = [label for label,_,_ in COHORTS]
    for x,label in zip(cols[1:],['Published\nYu et al.','Local range']+headers+headers):
        fig.text(x,.169,label,ha='center',va='center',fontsize=7.7,linespacing=1.1)
    rule(fig,.060,.973,.149)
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
        y = .134-.022*i
        text(fig,cols[0],y,name,size=8.1)
        local = 100*pairwise.loc[pairwise.method==name,'mean_pair_accuracy']
        entries = [(['82.9','79.1','—'][i],False),
                   ((f'{local.min():.1f}–{local.max():.1f}' if len(local) else '—'),False)]
        for (mask,cohort),col in zip(score_columns,data):
            paper_score = name=='BarlowTrack' and mask=='StarDist' and cohort=='After 30% screen'
            # bold every entry tied with the best at the printed precision (the replicate spread is ~0.5 pt)
            entries.append((f'{col[i]:.1f}'+('*' if paper_score else ''),f'{col[i]:.1f}'==f'{max(col):.1f}'))
        for x,(value,bold) in zip(cols[1:],entries):
            fig.text(x,y,value,ha='center',va='center',fontsize=7.9,weight='bold' if bold else 'normal')
    rule(fig,.060,.973,.076)
    text(fig,cols[0],.063,'Ceiling',size=8.1,color=TEAL)
    for x,value in zip(cols[3:],ceilings):
        fig.text(x,.063,f'{value:.1f}',ha='center',va='center',fontsize=7.9,color=TEAL)

    text(fig,cols[0],.039,'* Result reported in the main paper. BarlowTrack: shared recipe (trial 59), '
         'mean of five training replicates.',size=7.5)
    for (mask,cohort),(lo,hi),col in zip(score_columns,ranges,data):
        print(f'BarlowTrack trial 59 {mask} {cohort}: mean {col[2]:.2f}, replicates {lo:.2f}-{hi:.2f}')

    assert pairwise.test_volumes.eq(1371).all()
    assert (pairwise.groupby('method').template.nunique()==5).all()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('revision-root','audit','cohorts','pairwise','merge','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    args = p.parse_args()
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
    merge = (pd.read_csv(args.merge/'merge_halfway_table.csv'), json.load(open(args.merge/'summary.json')))
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,
                         'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GRAY,
                         'xtick.color':GRAY,'ytick.color':GRAY})
    fig = plt.figure(figsize=(7.05,7.5),facecolor='white')
    heading(fig,LEFT[0],.986,'a','Two labels on one nucleus')
    heading(fig,LEFT[1],.986,'b','A click between two nuclei')
    sd_root = args.revision_root/'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    sd = zarr.open(str(sd_root/'1-segmentation/masks.zarr'),mode='r')
    with h5py.File(args.revision_root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        data = (f['acquisition/CalciumImageSeries/data'],sd,f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data'])
        pair_distances = coincident_example(fig,*data,f['processing/CalciumActivity/NeuronCentroids'],clicks)
        midpoint_sequence(fig,selected,*data,pd.read_pickle(sd_root/'1-segmentation/metadata.pickle'))
    for x,label in [(.273,f'{CLICK_DISTANCE} (µm)'),
                    (.753,f'{CENTROID_POSITION} (%)')]:
        fig.text(x,.686,label,ha='center',fontsize=7.6)
    histograms(fig,clicks,selected,pair_distances,merge)
    accounting(fig,clicks,counts)
    accuracies(fig,scores,counts,pd.read_csv(args.pairwise))
    fig.savefig(args.out,dpi=320,bbox_inches=Bbox.from_extents(0,.20,7.05,7.5))
    fig.savefig(args.out.with_name('leifer_click_examples.png'),dpi=260,
                bbox_inches=Bbox.from_extents(.02,5.06,7.04,7.49))
    plt.close(fig)


if __name__=='__main__':
    main()
