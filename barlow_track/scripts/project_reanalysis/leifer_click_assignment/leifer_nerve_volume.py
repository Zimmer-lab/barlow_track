"""Pair panel-D geometry with the volume of the original NeRVE mask at the click."""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import zarr

from leifer_supplement import RUST, SPACING, TEAL

INK = '#17232b'   # leifer_supplement's text colors before a989650 moved it to panel_style
GRAY = '#53616a'


def verify_metadata(root, native, stardist_dir):
    """Recompute volume and red-weighted centroid directly from a sample of 3D masks."""
    sd = zarr.open(str(stardist_dir/'masks.zarr'), mode='r')
    meta = pd.read_pickle(stardist_dir/'metadata.pickle')
    with h5py.File(root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb') as f:
        image = f['acquisition/CalciumImageSeries/data']
        original = f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data']
        for t in (12, 682, 765, 1315, 1466):
            for records, is_stardist in [(meta[t], True), (native[t], False)]:
                for label, cell in records.iloc[::10].iterrows():
                    start = np.asarray(cell.bbox[:3])
                    z, x, y = (slice(a,b) for a,b in zip(start, cell.bbox[3:]))
                    block = sd[t,z,x,y] if is_stardist else original[t,x,y,z].transpose(2,0,1)
                    mask = block == label
                    assert mask.sum() == cell.neuron_volume
                    if is_stardist:
                        red = image[t,x,y,z,0].transpose(2,0,1)[mask]
                        center = np.average(np.argwhere(mask) + start, weights=red, axis=0)
                        np.testing.assert_allclose(center, cell.centroids, rtol=0, atol=1e-8)


def assemble(clicks, native):
    # These are frame-specific object IDs. Use the manual neuron ID to follow time.
    voxel_counts = pd.concat({t: frame.neuron_volume for t,frame in native.items()
                              if len(frame)}, names=['t','nerve_label']).rename('voxels')
    valid = clicks.nerve_label.between(1,999)
    data = clicks.loc[valid].join(voxel_counts, on=['t','nerve_label'], validate='many_to_one')
    assert data.voxels.notna().all() and data.voxels.gt(0).all()
    data['volume_um3'] = data.voxels * np.prod(SPACING)
    by_identity = data.groupby('neuron').volume_um3
    sd = by_identity.transform('std')
    data['volume_z'] = (data.volume_um3 - by_identity.transform('mean')) / sd.where(sd>0)
    print('No within-identity variance estimate:', data.loc[data.volume_z.isna(),'neuron'].value_counts().to_dict())
    data = data.set_index(['neuron','t'], verify_integrity=True).sort_index()
    ids, times = data.index.get_level_values('neuron'), data.index.get_level_values('t')
    score = data.projection.where(data.nearest_click_um.ge(1))
    for offset, label in [(-1,'previous'),(1,'next')]:
        index = pd.MultiIndex.from_arrays([ids, times+offset], names=data.index.names)
        data[label+'_voxels'] = data.voxels.reindex(index).to_numpy()
        data[label+'_score'] = score.reindex(index).to_numpy()
    voxel_difference = data.voxels - (data.previous_voxels + data.next_voxels)/2
    data['change_z'] = voxel_difference / data.groupby(level='neuron').voxels.transform('std')
    eligible = score.notna() & data.volume_z.notna()
    return data.loc[eligible].reset_index()


def summarize(group):
    changes = group.change_z.dropna()
    return dict(clicks=len(group),identities=group.neuron.nunique(),median_z=group.volume_z.median(),
                with_both_neighbors=len(changes),median_change_z=changes.median(),
                fraction_larger_than_neighbor_mean=(changes>0).mean(),
                jumps_at_least_two_sd=int(changes.ge(2).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root','clicks','out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    projects = args.root/'wbfm_tracker_baseline'
    sd = projects/'leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist/1-segmentation'
    native = pd.read_pickle(projects/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2_nervegt/1-segmentation/metadata.pickle')
    verify_metadata(args.root,native,sd)
    clicks = pd.read_csv(args.clicks,usecols=['t','neuron','nerve_label','nearest_click_um','projection'])
    data = assemble(clicks,native)
    n_scored = (clicks.nearest_click_um.ge(1) & clicks.projection.notna()).sum()
    print('Volume coverage',len(data),'of',n_scored,'panel-D clicks')
    path = args.out
    path.parent.mkdir(parents=True,exist_ok=True)
    data.to_csv(path.with_suffix('.csv.gz'),index=False,float_format='%.8g')
    below = data.projection < 30
    isolated = data.previous_score.lt(30) & data.next_score.lt(30)
    for name, group in [('below 30',data[below]),('at least 30',data[~below]),
                        ('isolated above 30',data[~below & isolated]),
                        ('below 30 including both neighbors',data[below & isolated])]:
        print(name,summarize(group))
    r = spearmanr(data.projection,data.volume_z).statistic
    print('Spearman rho',r,'x range',data.projection.agg(['min','max']).tolist(),
          'y range',data.volume_z.agg(['min','max']).tolist())
    print(data.query("neuron=='neuron_002' and 1314<=t<=1316")[['t','projection','voxels','volume_um3','volume_z','change_z']])
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10,'text.color':INK})
    fig,ax = plt.subplots(figsize=(7,4.9))
    fig.subplots_adjust(left=.13,right=.97,top=.88,bottom=.24)
    ax.scatter(data.projection,data.volume_z,s=4,alpha=.075,linewidths=0,color=TEAL,rasterized=True)
    bins = np.arange(np.floor(data.projection.min()/5)*5,np.ceil(data.projection.max()/5)*5+5,5)
    stats = data.groupby(pd.cut(data.projection,bins,include_lowest=True),observed=True).agg(
        x=('projection','median'),y=('volume_z','median'),n=('volume_z','size'))
    stats = stats[stats.n>=50]
    ax.plot(stats.x,stats.y,'o-',ms=2.5,lw=1.6,color=INK,label='Median in 5-point bins (≥50 clicks)')
    ax.axvline(30,ls='--',color=RUST,lw=1.1,label='30% paper cutoff')
    example = data.query("neuron=='neuron_002' and t==1315").iloc[0]
    ax.scatter(example.projection,example.volume_z,s=37,facecolors='none',edgecolors=RUST,linewidths=1.3)
    ax.annotate('002, frame 1315',(example.projection,example.volume_z),xytext=(7,5),
                textcoords='offset points',fontsize=8,color=RUST)
    ax.axhline(0,color=GRAY,lw=.6,zorder=0)
    ax.spines[['top','right']].set_visible(False)
    ax.set(xlabel='StarDist centroid-line score (%)',ylabel='Original NeRVE mask volume (within-identity z-score)')
    ax.legend(loc='upper right',fontsize=8,frameon=False)
    fig.text(.13,.946,'NeRVE mask volume versus centroid-line score',fontsize=13,weight='bold')
    fig.text(.13,.075,f'{len(data):,} clicks from {data.neuron.nunique()} identities in worm 1  ·  Spearman ρ = {r:.3f}',fontsize=9)
    fig.text(.13,.030,'Each point has a centroid score and an original NeRVE mask. Clicks <1 µm apart are excluded.',fontsize=8,color=GRAY)
    fig.savefig(path.with_suffix('.pdf'),dpi=220)
    fig.savefig(path.with_suffix('.png'),dpi=190)
    plt.close(fig)


if __name__=='__main__':
    main()
