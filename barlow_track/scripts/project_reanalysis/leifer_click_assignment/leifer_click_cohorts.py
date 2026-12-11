"""Audit all Leifer clicks, then score tracking on identical pre- and post-review cohorts.

Run shared_mask_spacing.py first. The diagnostic 40% screen includes clicks on
shared masks. Mask occupancy is recomputed after each set of exclusions.

Two positions per on-mask click, both in percent of a centroid separation (0% = own centroid):
`position`, along the line to the own centroid's nearest StarDist neighbour (independent of the click;
leifer_ambiguity_rules.click_geometry), which defines the percentage screens; and `projection`, along the
line to the centroid nearest the click (the supplement's axis until 2026-11-30, biased towards that
centroid by construction), kept for the image review and the diagnostics built on it.
BarlowTrack is trial 59 (five replicates, tracks on StarDist and on the NeRVE masks); the early-November
base network is kept as 'BarlowTrack base' for comparison with earlier tables.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import zarr
from scipy.spatial.distance import cdist

from score_leifer_methods import load_reference, match_native_tracks
from plot_click_midpoints import centroid_line_percent
from leifer_ambiguity_rules import click_geometry
from leifer_click_rules import (COINCIDENT_UM, CORRUPTED_VOLUMES, POSITION_CUTOFF, cohort_fates,
                                exclusion_reason)

from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_ZXY_UM

SCALE = LEIFER_ZXY_UM


def hit_matrix(points, mask):
    return mask[tuple(np.rint(points).astype(int).T)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root','scratch','spacing','geometry','reviewed','out'):
        parser.add_argument('--'+arg,required=True,type=Path)
    parser.add_argument('--mixture',type=Path,help='Optional panel D fit for cutoff sensitivity')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    base = args.root/'wbfm_tracker_baseline'
    sd = base/'leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    nv = base/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2_nervegt'
    masks = zarr.open(str(sd/'1-segmentation/masks.zarr'),mode='r')
    sm = pd.read_pickle(sd/'1-segmentation/metadata.pickle')
    nm = pd.read_pickle(nv/'1-segmentation/metadata.pickle')
    names, st, gt = load_reference(sd,'sd_strict')
    nv_names, ns, ng = load_reference(nv,'nerve_only')
    np.testing.assert_array_equal(names,nv_names)
    with h5py.File(args.root/'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb','r') as f:
        group = f['processing/CalciumActivity']
        pos = np.stack([group['NeuronCentroids'][n]['data'][:][:,[2,0,1]] for n in names],axis=1)
        nref = np.stack([group['NeuronSegmentationID'][n][:] for n in names],axis=1)
    tracks = args.scratch/'train/leifer_reseg'
    released = pd.read_hdf(tracks/'nerve_tracker/nerve_dets_tracks.h5','pred_all')
    assert released.index.equals(pd.RangeIndex(len(st)))
    projected = np.full(released.shape,np.nan)
    clicks = pd.read_csv(args.spacing)
    lookup = pd.Index(names)
    clicks['j'] = lookup.get_indexer(clicks.neuron)
    assert not clicks.duplicated(['t','j']).any() and (clicks.j>=0).all()
    raw = released.to_numpy()
    def volume(item):
        t, rows = item
        frame = rows.copy()
        frame['projection'] = np.nan
        frame['position'] = np.nan
        frame['nv_center_in_sd'] = 0
        if t not in nm or nm[t].empty:
            nref[t] = np.nan
        else:
            nref[t,~np.isin(nref[t],nm[t].index)] = np.nan
        if t not in sm or sm[t].empty:
            assert frame.sd_label.eq(0).all()
            return frame
        objs = sm[t]
        centers = np.stack(objs.centroids)
        on = frame.sd_label.gt(0)
        points = pos[t,frame.loc[on,'j']]
        own = objs.index.get_indexer(frame.loc[on,'sd_label'])
        assert (own>=0).all()
        if len(points) and len(objs)>1:
            dist = cdist(points*SCALE,centers*SCALE)
            dist[np.arange(len(points)),own] = np.inf
            diff = (centers[dist.argmin(axis=1)]-centers[own])*SCALE
            frame.loc[on,'projection'] = 100*np.sum((points-centers[own])*SCALE*diff,axis=1)/np.sum(diff*diff,axis=1)
            geo = click_geometry(points*SCALE,centers*SCALE,own)
            np.testing.assert_allclose(geo['projection_click'],frame.loc[on,'projection'],atol=1e-8)
            frame.loc[on,'position'] = geo['u_pct']
        if t not in nm or nm[t].empty:
            return frame
        native = nm[t]
        seg = masks[t]
        nv_hits = pd.Series(hit_matrix(np.stack(native.centroids),seg),index=native.index)
        frame['nv_center_in_sd'] = frame.nerve_label.map(nv_hits).fillna(0).astype(int)
        # Project released detection identities via their mask centroids. If two fall
        # in one new mask, its closest contained centroid wins; an exact tie stays empty.
        ids = np.flatnonzero(np.isin(raw[t],native.index))
        if len(ids):
            pts = np.stack(native.loc[raw[t,ids],'centroids'])
            lab = hit_matrix(pts,seg)
            for target in np.unique(lab[lab>0]):
                which = np.flatnonzero(lab==target)
                d = np.linalg.norm((pts[which]-objs.loc[target,'centroids'])*SCALE,axis=1)
                wins = which[d==d.min()]
                if len(wins)==1:
                    projected[t,ids[wins[0]]] = target
        return frame

    with ThreadPoolExecutor(max_workers=4) as pool:
        clicks = pd.concat(pool.map(volume,clicks.groupby('t',sort=True)),ignore_index=True)
    orig_geom = pd.read_csv(args.geometry)
    check = orig_geom.merge(clicks[['t','neuron','projection']],on=['t','neuron'],validate='one_to_one')
    assert len(check)==len(orig_geom)==(st==0).sum()
    np.testing.assert_allclose(check.projection,centroid_line_percent(check),atol=1e-8)
    np.testing.assert_allclose(nref[ns==0],ng[ns==0])
    nref[(nref<=0)|(nref>=1000)] = np.nan
    reviewed = pd.read_csv(args.reviewed).query("decision=='exclude'")
    clicks['reviewed'] = pd.MultiIndex.from_frame(clicks[['t','neuron']]).isin(
        pd.MultiIndex.from_frame(reviewed[['t','neuron']]))
    empty = [t for t in range(len(st)) if t not in sm or sm[t].empty]
    assert tuple(empty) == CORRUPTED_VOLUMES, empty
    clicks['corrupted_volume'] = clicks.t.isin(CORRUPTED_VOLUMES)
    close = (clicks.nearest_click_um<COINCIDENT_UM) | clicks.corrupted_volume
    # The four reviewed clicks were found on the click-nearest axis (projection >= 40%).
    assert clicks.reviewed.sum()==len(reviewed) and not (clicks.reviewed & ~(clicks.projection>=40)).any()
    middle = clicks.position>=40
    cohorts = {'All clicks':~clicks.corrupted_volume.to_numpy(),'After coincidence':~close,
               'After review':~(close|clicks.reviewed),'After 40% screen':~(close|middle)}
    cohorts.update({f'Review with spacing {um:g} um':~((clicks.nearest_click_um<um)|clicks.corrupted_volume|clicks.reviewed)
                    for um in [.5,1.5,2.]})
    cohorts.update({f'After {percent}% screen':~(close|(clicks.position>=percent))
                    for percent in [20,25,30,35,45,50]})
    paper = f'After {POSITION_CUTOFF:g}% screen'
    assert cohorts[paper].equals(exclusion_reason(clicks).eq('')), 'cohort and leifer_click_rules disagree'
    if args.mixture:
        fit = pd.read_csv(args.mixture).query("cohort=='all' and components==2 and rank==1").squeeze()
        # Corrupted volumes have no StarDist objects, hence no projection: the fit's cohort is unchanged.
        assert fit.n == clicks.loc[~close,'projection'].count() and np.isfinite(fit.upper_crossover)
        flagged = clicks.projection >= fit.upper_crossover
        assert (~close & flagged).sum() == fit.at_or_above
        cohorts['After two-component crossover (click-nearest axis)'] = ~(close | flagged)
    # Fixed identity alignment on the established, uniquely assigned reference.
    projected_file = args.out/'projected_nerve.h5'
    pd.DataFrame(projected,index=released.index,columns=released.columns).to_hdf(projected_file,'pred_all',mode='w')
    paths = [('NeRVE','NeRVE',tracks/'nerve_tracker/nerve_dets_tracks.h5'),
             ('NeRVE (transferred)','StarDist',projected_file),
             ('BarlowTrack base','NeRVE',tracks/'error_patterns/base_nervegt.h5'),
             ('BarlowTrack base','StarDist',tracks/'error_patterns/base_centroidgt.h5'),
             ('fDNC','NeRVE',args.scratch/'fdnc/leifer/fdnc_leifer_nervegt_t10+4spread_swap_mirror_rescaled_multi_tracks.h5'),
             ('fDNC','StarDist',args.scratch/'fdnc/leifer/fdnc_leifer_stardist_t10+4spread_swap_mirror_rescaled_multi_tracks.h5')]
    v2 = args.root/'config_files/round_shared_v1/tracks_v2'
    for k,suffix in enumerate(['','r1','r2','r3','r4']):
        paths += [(f'BarlowTrack trial 59 rep {k}','StarDist',v2/f'round_shared_v1_trial59{suffix}_leifer_stardist_strict.h5'),
                  (f'BarlowTrack trial 59 rep {k}','NeRVE',tracks/f't59_nervegt/leifer_nervegt_t59{suffix}.h5')]
    predictions = {(method,mask):match_native_tracks(path,ng if mask=='NeRVE' else gt,names)
                   for method,mask,path in paths}
    scores,counts = [],[]
    for key,keep in cohorts.items():
        kept = cohort_fates(clicks,keep)
        clicks[key] = kept.fate.reindex(clicks.index).fillna('Excluded')
        shared = kept[kept.fate=='Shared-mask miss']
        groups = shared.groupby(['t','sd_label'])
        both_centers = shared[(shared.nerve_label.between(1,999))&(shared.nv_center_in_sd==shared.sd_label)]
        supported = both_centers.groupby(['t','sd_label']).nerve_label.nunique()
        candidate = supported[supported>=2].index
        counts.append(dict(cohort=key,kept=len(kept),excluded=len(clicks)-len(kept),shared_clicks=len(shared),
                           shared_objects=groups.ngroups,unique=(kept.fate=='Unique mask').sum(),
                           offmask=(kept.fate=='Off-mask miss').sum(),two_native_centers=len(candidate),
                           clicks_on_candidate_objects=groups.size().reindex(candidate).sum()))
        clicks.loc[shared.index,key+' two centers'] = pd.MultiIndex.from_frame(shared[['t','sd_label']]).isin(candidate)
        loc = kept.t.to_numpy(),kept.j.to_numpy()
        for (method,mask),pred in predictions.items():
            if mask=='StarDist':
                assignable = kept.fate.eq('Unique mask')
                correct = assignable & (pred[loc]==kept.sd_label)
            else:
                labels = nref[loc]
                unique = ~pd.DataFrame({'t':loc[0],'label':labels}).duplicated(keep=False).to_numpy()
                assignable = unique & np.isfinite(labels)
                correct = assignable & (pred[loc]==labels)
            hits = int(correct.sum())
            scores.append(dict(method=method,segmentation=mask,cohort=key,correct=hits,kept=len(kept),accuracy=hits/len(kept),
                               assignable=int(assignable.sum()),ceiling=assignable.mean(),accuracy_assigned=hits/assignable.sum()))
    clicks.to_csv(args.out/'clicks.csv.gz',index=False)
    pd.DataFrame(counts).to_csv(args.out/'counts.csv',index=False)
    pd.DataFrame(scores).to_csv(args.out/'scores.csv',index=False)
    print(pd.DataFrame(counts).to_string(index=False))
    print(pd.DataFrame(scores).to_string(index=False))
    print('Centroid-transfer coverage',np.isfinite(projected).sum(),'of',np.isfinite(raw).sum())
    for title,selector in [('Coincident in raw shared masks',close & clicks.shared_um.notna()),
                           ('40% among legacy shared after coincidence',(clicks.status==2)&middle),
                           ('1 to <2 um within legacy shared masks',(clicks.status==2)&(clicks.shared_um<2)),
                           ('40% among all noncoincident clicks',~close&middle)]:
        print(title,selector.sum())


if __name__=='__main__':
    main()
