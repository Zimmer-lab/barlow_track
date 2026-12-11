"""Measure nearest click spacing for distinct identities that claim a common StarDist mask."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import zarr
from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_XYZ_UM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    project = args.root / 'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    sd = zarr.open(str(project/'1-segmentation/masks.zarr'),mode='r')
    nerve = args.root/'wbfm_tracker_baseline/leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2_nervegt'
    nv = zarr.open(str(nerve/'1-segmentation/masks.zarr'),mode='r')
    with np.load(project/'3-tracking/manual_annotation/variants/sd_strict_status.npz',allow_pickle=True) as data:
        names, status = data['names'].astype(str), data['status']
    with h5py.File(args.root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        series = f['processing/CalciumActivity/NeuronCentroids']
        xyz = np.stack([series[n]['data'][:] for n in names],axis=1)

    def volume(t):
        ids = np.flatnonzero(status[t] != -1)
        points = xyz[t,ids]
        distances = cdist(points*LEIFER_XYZ_UM,points*LEIFER_XYZ_UM)
        np.fill_diagonal(distances,np.inf)
        sep = distances.min(axis=1)
        np.testing.assert_array_equal(sep<1,status[t,ids]==1)
        vox = np.rint(points[:,[2,0,1]]).astype(int)
        labels = sd[t][tuple(vox.T)]
        nv_labels = nv[t][tuple(vox.T)]
        same = (labels[:,None]==labels) & (labels[:,None]>0)
        np.fill_diagonal(same,False)
        distances[~same] = np.inf
        match = distances.argmin(axis=1)
        shared_um = distances[np.arange(len(ids)),match]
        shared = np.isfinite(shared_um)
        np.testing.assert_array_equal(shared & (sep>=1),status[t,ids]==2)
        return pd.DataFrame(dict(t=t,neuron=names[ids],status=status[t,ids],nearest_click_um=sep,
                                 shared_partner=np.where(shared,names[ids[match]],''),
                                 shared_um=np.where(shared,shared_um,np.nan),
                                 sd_label=labels,nerve_label=nv_labels))

    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = pd.concat(pool.map(volume,range(len(status))),ignore_index=True)
    frames.to_csv(args.out,index=False)
    # Count once per excluded click, including when two clicks name each other.
    partner = frames[['t','neuron','nerve_label']].rename(
        columns={'neuron':'shared_partner','nerve_label':'partner_label'})
    shared = frames.loc[frames.status==2].merge(partner,on=['t','shared_partner'],validate='many_to_one')
    assert len(shared) == (frames.status==2).sum()
    both = shared.nerve_label.between(1,999) & shared.partner_label.between(1,999)
    same = shared.nerve_label == shared.partner_label
    print(f'Original NeRVE detections for each shared-mask click and its closest partner: '
          f'{(both & ~same).sum()} distinct, {(both & same).sum()} same, {(~both).sum()} missing.')



if __name__=='__main__':
    main()
