"""Independent geometric checks of the Leifer distance and projection cutoffs."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_ZXY_UM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root','clicks','out'):
        parser.add_argument('--'+arg,required=True,type=Path)
    args = parser.parse_args()
    clicks = pd.read_csv(args.clicks)
    project = args.root/'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    meta = pd.read_pickle(project/'1-segmentation/metadata.pickle')
    with h5py.File(args.root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb') as f:
        g = f['processing/CalciumActivity/NeuronCentroids']
        xyz = {n:g[n]['data'][:][:,[2,0,1]] for n in clicks.neuron.unique()}
    scale = LEIFER_ZXY_UM
    groups = []
    for t,df in clicks.groupby('t'):
        rows = df.copy()
        points = np.stack([xyz[n][t] for n in rows.neuron])*scale
        d = cdist(points,points)
        np.fill_diagonal(d,np.inf)
        near = d.argmin(axis=1)
        np.testing.assert_allclose(d[np.arange(len(d)),near],rows.nearest_click_um)
        label = rows.sd_label.to_numpy()
        other = label[near]
        rows['same_mask'] = (label>0)&(label==other)
        rows['distinct_masks'] = (label>0)&(other>0)&(label!=other)
        # Reflect the measured offset about the containing centroid, then select
        # the nearest rival again. The mask and identity are fixed in this control.
        rows['reflected_projection'] = np.nan
        eligible = rows.projection.notna()
        if eligible.any():
            cells = meta[t]
            centers = np.stack(cells.centroids)*scale
            own = cells.index.get_indexer(label[eligible])
            assert (own>=0).all()
            origin = centers[own]
            offset = origin-points[eligible]
            dist = cdist(origin+offset,centers)
            dist[np.arange(len(own)),own]=np.inf
            axis = centers[dist.argmin(axis=1)]-origin
            rows.loc[eligible,'reflected_projection'] = 100*(offset*axis).sum(1)/(axis*axis).sum(1)
        groups.append(rows)
    observed = pd.concat(groups)
    out = []
    for a,b in [(0,.5),(.5,1),(1,1.5),(1.5,2),(2,3)]:
        subset = observed[(observed.nearest_click_um>=a)&(observed.nearest_click_um<b)]
        out.append(dict(measure='spacing band (um)',lower=a,upper=b,clicks=len(subset),
                        same_mask=subset.same_mask.sum(),distinct_masks=subset.distinct_masks.sum(),
                        offmask_either=(~subset.distinct_masks & ~subset.same_mask).sum()))
    eligible = observed[(observed.nearest_click_um>=1)&observed.projection.notna()]
    for cutoff in [20,25,30,35,40,45,50]:
        out.append(dict(measure='projection tail (%)',lower=cutoff,clicks=(eligible.projection>=cutoff).sum(),
                        negative_tail=(eligible.projection<=-cutoff).sum(),
                        reflected_with_new_rival=(eligible.reflected_projection>=cutoff).sum()))
    pd.DataFrame(out).to_csv(args.out,index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__=='__main__':
    main()
