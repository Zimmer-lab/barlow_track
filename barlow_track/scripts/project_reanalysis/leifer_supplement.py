"""Render the single-page Leifer segmentation and manual-reference supplement."""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr

from plot_click_midpoints import centroid_line_percent

TEAL = '#17646b'
PURPLE = '#91547f'
GREEN = '#7bf1a5'
PINK = '#fb85cd'
GOLD = '#ffcd58'
CYAN = '#59e8ff'
INK = '#17232b'
GRAY = '#53616a'
SPACING_XYZ = np.array([.3226, .3226, 1.5])


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=13, fontweight='bold', va='top', color=TEAL)
    fig.text(x+.024, y-.001, title, fontsize=10.3, fontweight='bold', va='top')


def note(fig, x, y, string):
    fig.text(x, y, string, color=GRAY, fontsize=8.1, va='top', linespacing=1.25)


def draw_crop(fig, rect, image, limits=None):
    ax = fig.add_axes(rect)
    lo, hi = np.percentile(image, [2, 99.7]) if limits is None else limits
    ax.imshow(image, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    ax.set_axis_off()
    return ax


def outline(ax, plane, label, color):
    binary = plane == label
    if label > 0 and binary.any() and not binary.all():
        ax.contour(binary, levels=[.5], colors=[color], linewidths=.68)


def click(ax, x, y, marker='+'):
    if marker == 'o':
        ax.plot(y, x, 'o', markersize=6, markerfacecolor='none', markeredgecolor=GOLD,
                markeredgewidth=1.15)
    else:
        ax.plot(y, x, '+', markersize=7, markeredgewidth=1.6, color='#132b33')
        ax.plot(y, x, '+', markersize=7, markeredgewidth=1, color=CYAN)


def slice_at(raw, sd, nv, t, xyz, half=16):
    x, y, z = np.rint(xyz).astype(int)
    sx = slice(max(x-half, 0), x+half+1)
    sy = slice(max(y-half, 0), y+half+1)
    return (raw[t,sx,sy,z,0], sd[t,z,sx,sy], nv[t,sx,sy,z] if nv is not None else None,
            np.array([sx.start, sy.start]))


def pair_strip(fig, left, ids, frames, code, raw, sd, positions, status, names):
    # Each pair's two rounded z coordinates agree at every illustrated frame.
    indices = [list(names).index(name) for name in ids]
    for i, t in enumerate(frames):
        points = np.stack([positions[name]['data'][t] for name in ids])
        assert len(set(np.rint(points[:,2]))) == 1
        assert (status[t, indices] == (code if i==1 else 0)).all()
        image, mask, _, origin = slice_at(raw, sd, None, t, points.mean(axis=0), half=18)
        xy = points[:,:2]-origin
        pixels = np.rint(xy).astype(int)
        labs = mask[tuple(pixels.T)]
        if code == 2 and i == 1:
            assert labs[0] == labs[1] > 0
        if i != 1:
            assert labs[0] != labs[1]
        ax = draw_crop(fig,[left+i*.142,.630,.135,.096],image)
        if code == 2:
            for lab in np.unique(labs):
                outline(ax,mask,lab,GREEN)
        click(ax,*xy[1],marker='o')
        click(ax,*xy[0])
        distance = np.linalg.norm((points[0]-points[1])*SPACING_XYZ)
        ax.set_title(f'Frame {t}', pad=2.3, fontsize=8)
        ax.text(.5,-.065,f'{distance:.2f} µm',transform=ax.transAxes,ha='center',va='top',fontsize=8)
        if i == 0:
            ax.plot([2,2+2/SPACING_XYZ[0]],[image.shape[0]-3]*2,color='white',lw=1.6)


def midpoint_examples(fig, selected, raw, sd, nv):
    left, step = .081, .119
    for i, row in enumerate(selected.itertuples()):
        pos = np.array([row.x,row.y,row.z])
        im, current, orig, origin = slice_at(raw,sd,nv,int(row.t),pos)
        xy = pos[:2]-origin
        assert orig[tuple(np.rint(xy).astype(int))] == row.nerve_label < 1000
        assert current[tuple(np.rint(xy).astype(int))] == row.reference
        for k, base in enumerate([.469,.373,.277]):
            ax = draw_crop(fig,[left+step*i,base,.112,.087],im)
            if k == 0:
                ax.set_title(f'{row.neuron[-3:]} · {row.t}', fontsize=8.4, pad=2)
                ax.plot([1.5,1.5+2/SPACING_XYZ[0]],[im.shape[0]-3]*2,color='white',lw=1.5)
            elif k == 1:
                outline(ax,current,row.reference,GREEN)
                outline(ax,current,row.rival,PINK)
            else:
                outline(ax,orig,row.nerve_label,GOLD)
                ax.text(.5,-.07,f'{100*row.fraction:.0f}% along peaks', transform=ax.transAxes,
                        ha='center',va='top',fontsize=7.4)
            if k:
                click(ax,*xy)
            if i == 0:
                ax.text(-.09,.5,['Raw','StarDist','NeRVE'][k],va='center',ha='right',
                        rotation=90,transform=ax.transAxes,fontsize=8.6)


def histograms(fig, geometry, peaks, selected):
    stats = [(centroid_line_percent(geometry), centroid_line_percent(selected), 2, TEAL,
              '3D centroid line', .434),
             (100*peaks.fraction,100*selected.fraction,5,PURPLE,'2D intensity-peak line',.264)]
    for values, reviewed, width, color, title, bottom in stats:
        ax = fig.add_axes([.638,bottom,.327,.086])
        low = min(0,width*np.floor(values.min()/width))
        high = max(100,width*np.ceil(values.max()/width))
        ax.hist(values,bins=np.arange(low,high+width,width),color=color,edgecolor='white',linewidth=.35)
        ax.axvline(50,color=INK,ls='--',lw=.9)
        for i,v in enumerate(reviewed):
            ax.plot(v,.93-.09*i,marker='v',color='#97345e',ms=3.4,transform=ax.get_xaxis_transform())
        ax.set_xlim(low,high)
        cohort = 'assigned clicks' if width == 2 else 'preselected clicks'
        ax.set_title(f'{title}  ·  {len(values):,} {cohort}',loc='left',fontsize=8.6,pad=2.5)
        ax.set_ylabel('Clicks',fontsize=8)
        ax.tick_params(labelsize=7.5,length=2)
        ax.set_xlabel('Position along line (%)',fontsize=8,labelpad=1)
        if width == 2:
            ax.set_yticks([0,5000,10000],['0','5k','10k'])
        ax.spines[['top','right']].set_visible(False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('revision-root','audit','split-clicks','reviewed','scores','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    root=args.revision_root
    project=root/'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    sd=zarr.open(str(project/'1-segmentation/masks.zarr'),mode='r')
    with np.load(project/'3-tracking/manual_annotation/variants/sd_strict_status.npz',allow_pickle=True) as s:
        status,names=s['status'],s['names'].astype(str)
    geometry=pd.read_csv(args.audit/'geometry.csv.gz')
    peaks=pd.read_csv(args.audit/'example_candidates.csv')
    selected=pd.read_csv(args.reviewed).merge(peaks,on=['neuron','t','nerve_label'],validate='one_to_one')
    selected=selected.merge(geometry,on=['neuron','t'],validate='one_to_one')
    assert len(selected)==4
    scores=pd.read_csv(args.scores)
    base=scores[scores.metric=='strict'].iloc[0]
    paired=pd.read_csv(args.split_clicks)
    split=paired.nv_in_sd>=2
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none',
                         'font.size':8,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GRAY,
                         'xtick.color':GRAY,'ytick.color':GRAY})
    fig=plt.figure(figsize=(9.5,11.6),facecolor='white')
    fig.text(.043,.978,'Assigning Leifer worm 1 manual clicks to segmented nuclei',
             ha='left',va='top',fontsize=16,weight='bold')
    heading(fig,.043,.936,'a','Fate of the published manual clicks')
    note(fig,.067,.908,f'{(status>=0).sum():,} clicks  ·  {len(names)} identities  ·  {len(status):,} volumes')
    categories=[('Clicks <1 µm apart','Excluded',(status==1).sum()),
                ('Shared StarDist mask','Excluded',(status==2).sum()),
                ('Outside every mask','Scored as a miss',(status>=3).sum()),
                ('Inside a unique mask','Scored on identity',(status==0).sum())]
    for i,(label,decision,n) in enumerate(categories):
        y=.872-i*.026
        fig.text(.068,y,label,fontsize=9,va='center')
        fig.text(.30,y,f'{n:,}',fontsize=9.5,weight='bold',ha='right',va='center')
        fig.text(.32,y,decision,fontsize=8.4,va='center',color=GRAY)
    heading(fig,.527,.936,'b','Why use StarDist detections?')
    note(fig,.551,.908,f'Same base tracker on {len(paired):,} paired clicks')
    ax=fig.add_axes([.60,.795,.35,.089])
    for i,(key,color,name) in enumerate([('nv_correct',PURPLE,'NeRVE'),('sd_correct',TEAL,'StarDist')]):
        values=[100*(~paired.loc[sel,key]).mean() for sel in [split,~split]]
        bars=ax.bar(np.arange(2)+(i-.5)*.29,values,width=.265,color=color,label=name)
        ax.bar_label(bars,fmt='%.1f',fontsize=7.6,padding=2)
    ax.set_ylim(0,43)
    ax.set_ylabel('Tracking error (%)',fontsize=8.2)
    ax.set_xticks([0,1],['Potential NeRVE split','Other positions'],fontsize=8)
    ax.legend(frameon=False,fontsize=7.7,loc='upper right')
    ax.spines[['top','right']].set_visible(False)

    heading(fig,.043,.757,'c','Two identities at nearly the same position')
    heading(fig,.527,.757,'d','Two distinct clicks in one StarDist mask')
    with h5py.File(root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        raw=f['acquisition/CalciumImageSeries/data']
        positions=f['processing/CalciumActivity/NeuronCentroids']
        nv=f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data']
        pair_strip(fig,.061,['neuron_010','neuron_047'],[764,765,766],1,raw,sd,positions,status,names)
        pair_strip(fig,.545,['neuron_007','neuron_010'],[820,823,828],2,raw,sd,positions,status,names)
        note(fig,.062,.612,'010 (+), 047 (○). Across worm 1, 74 pairs came within 1 µm.')
        note(fig,.546,.612,'007 (+), 010 (○). Shared masks held 2.9% of clicks before exclusions.')
        heading(fig,.043,.587,'e','One manual click between two visible nuclei')
        midpoint_examples(fig,selected,raw,sd,nv)
        heading(fig,.588,.587,'f','Position of the click along the line')
        note(fig,.613,.562,'0% = assigned nucleus     50% = midpoint\nTriangles mark the four examples in e.')
        histograms(fig,geometry,peaks,selected)
        heading(fig,.043,.222,'g','Off-mask clicks count as errors')
        t,name=36,'neuron_045'
        pos=positions[name]['data'][t]
        assert status[t,list(names).index(name)]==3
        im,cur,orig,origin=slice_at(raw,sd,nv,t,pos)
        xy=pos[:2]-origin
        ij=tuple(np.rint(xy).astype(int))
        assert cur[ij]==0 and 0<orig[ij]<1000
        for i,title in enumerate(['Raw','StarDist','NeRVE']):
            ax=draw_crop(fig,[.061+.142*i,.073,.135,.104],im)
            ax.set_title(title,fontsize=8,pad=2)
            if i==1:
                for lab in np.unique(cur[cur>0]): outline(ax,cur,lab,GREEN)
            if i==2: outline(ax,orig,orig[ij],GOLD)
            if i: click(ax,*xy)
            if not i: ax.plot([2,2+2/SPACING_XYZ[0]],[im.shape[0]-3]*2,color='white',lw=1.5)
        note(fig,.061,.058,'045 · frame 36. NeRVE detected a nucleus at the manual click.')
    heading(fig,.527,.222,'h','Effect of excluding near-midpoint clicks')
    ax=fig.add_axes([.605,.078,.345,.095])
    chosen=scores[(scores.metric=='3D centroid line') & scores.upper_percent.isna()]
    cutoffs=chosen.lower_percent.sort_values(ascending=False).astype(int).tolist()
    vals=[100*base.accuracy]+[100*chosen.loc[chosen.lower_percent==c,'accuracy'].item() for c in cutoffs]
    ax.plot(range(len(vals)),vals,color=TEAL,linewidth=1.3,marker='o',ms=3.2)
    ax.set_xticks(range(len(vals)),['None']+[str(c) for c in cutoffs],fontsize=7.8)
    ax.set_ylabel('Accuracy (%)',fontsize=8)
    ax.set_xlabel('Exclude at or above centroid-line position (%)',fontsize=8,labelpad=2)
    ax.set_ylim(91.7,95.3)
    ax.spines[['top','right']].set_visible(False)
    note(fig,.55,.040,'Trial 59, replicate 1. All 2,511 segmentation misses remain in the score.')
    fig.savefig(args.out,dpi=300)
    plt.close(fig)


if __name__=='__main__':
    main()
