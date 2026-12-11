"""Test shared StarDist masks for two resolved intensity peaks in distinct NeRVE detections.

This is a conservative evidence screen on candidates, never a click exclusion.
"""
import argparse
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates
import zarr

from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_XY_UM, LEIFER_ZXY_UM

SCALE = LEIFER_ZXY_UM


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('root','clicks','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    args = p.parse_args()
    clicks = pd.read_csv(args.clicks)
    candidates = clicks[clicks['After review two centers']==True]
    base = args.root/'wbfm_tracker_baseline'
    sd = zarr.open(str(base/'leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist/1-segmentation/masks.zarr'),mode='r')
    orig = pd.read_pickle(base/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2_nervegt/1-segmentation/metadata.pickle')
    rows = []
    with h5py.File(args.root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        red = f['acquisition/CalciumImageSeries/data']
        nv = f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data']
        for (t,lab),group in candidates.groupby(['t','sd_label']):
            chosen = group[group.nerve_label.between(1,999)&(group.nv_center_in_sd==lab)]
            labels = chosen.nerve_label.unique()
            centers = np.stack(orig[t].loc[labels,'centroids'])
            margin = np.array([4,14,14])
            start = np.maximum(np.floor(centers.min(0)).astype(int)-margin,0)
            stop = np.minimum(np.ceil(centers.max(0)).astype(int)+margin+1,sd.shape[1:])
            z,x,y = [slice(a,b) for a,b in zip(start,stop)]
            signal = red[t,x,y,z,0].transpose(2,0,1).astype(float)
            # One lateral voxel of smoothing; sub-plane axial sigma in physical units.
            smooth = gaussian_filter(signal,LEIFER_XY_UM/SCALE)
            maxima = smooth==maximum_filter(smooth,size=(3,5,5))
            original = nv[t,x,y,z].transpose(2,0,1)
            shared = sd[t,z,x,y]==lab
            background = np.percentile(smooth,10)
            peaks = {}
            for label in labels:
                options = np.argwhere(maxima & shared & (original==label))
                if len(options):
                    peaks[label] = options[np.argmax(smooth[tuple(options.T)])]
            best = dict(peak_distance_um=np.nan,dip_fraction=np.nan)
            for a,b in combinations(peaks,2):
                u,v = peaks[a],peaks[b]
                profile = map_coordinates(smooth,np.linspace(u,v,51).T,order=1)
                level = min(profile[0],profile[-1])
                dip = (level-profile.min())/(level-background) if level>background else 0
                if np.isnan(best['dip_fraction']) or dip>best['dip_fraction']:
                    best = dict(peak_distance_um=np.linalg.norm((u-v)*SCALE),dip_fraction=dip)
            rows.append(dict(t=t,sd_label=lab,clicks=len(group),two_peak_labels=len(peaks),
                             after_screen=group['After 40% screen two centers'].eq(True).any(),**best))
    evidence = pd.DataFrame(rows)
    evidence['resolved_peaks'] = evidence.dip_fraction>=.20
    evidence.to_csv(args.out,index=False)
    print(evidence.groupby('after_screen').resolved_peaks.agg(['sum','size']))
    print(evidence[evidence.resolved_peaks].to_string(index=False))


if __name__=='__main__':
    main()
