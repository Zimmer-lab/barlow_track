"""Apply the same StarDist midpoint click exclusions to released and benchmark tracks.

Each tracker keeps its native segmentation, original full-reference identity matching,
and segmentation misses. Also report results on the common retained click set.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from barlow_track.utils.utils_ground_truth import match_columns_to_gt
from plot_click_midpoints import centroid_line_percent


def load_reference(project, variant):
    path = project / '3-tracking/manual_annotation/variants' / (variant + '_status.npz')
    with np.load(path, allow_pickle=True) as s:
        return s['names'].astype(str), s['status'], s['label']


def match_native_tracks(path, gt, names):
    field = 'raw_segmentation_id'
    reference = pd.DataFrame(gt, columns=pd.MultiIndex.from_product([names, [field]]))
    predicted = pd.read_hdf(path, 'pred_all')
    assert predicted.index.is_unique and predicted.index.isin(reference.index).all()
    predicted = predicted.reindex(reference.index)
    predicted.columns = pd.MultiIndex.from_product([predicted.columns, [field]])
    matched = match_columns_to_gt(reference, predicted, field, gt_matching='gt_valid')
    return matched.xs(field, level=1, axis=1).reindex(columns=names).to_numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'scratch', 'geometry', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    args = p.parse_args()
    projects = args.root / 'wbfm_tracker_baseline'
    sd = projects / 'leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
    nv = projects / 'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2_nervegt'
    names, sd_status, sd_gt = load_reference(sd, 'sd_strict')
    nv_names, nv_status, nv_gt = load_reference(nv, 'nerve_only')
    np.testing.assert_array_equal(names, nv_names)
    geom = pd.read_csv(args.geometry)
    t = geom.t.to_numpy()
    j = pd.Index(names).get_indexer(geom.neuron)
    assert (j >= 0).all() and not geom.duplicated(['t','neuron']).any()
    np.testing.assert_array_equal(sd_gt[t,j], geom.reference)
    projection = np.full(sd_gt.shape, np.nan)
    projection[t,j] = centroid_line_percent(geom)
    assert np.array_equal(np.isfinite(projection), sd_status == 0)
    lab = args.scratch / 'train/leifer_reseg'
    fn = args.scratch / 'fdnc/leifer/fdnc_leifer_stardist_t10+4spread_swap_mirror_rescaled_multi_tracks.h5'
    tracks = [
        ('NeRVE', 'NeRVE', lab/'nerve_tracker/nerve_dets_tracks.h5'),
        ('NeRVE with extra points', 'NeRVE', lab/'nerve_tracker/nerve_ext_nervemasks_tracks.h5'),
        ('BarlowTrack base', 'NeRVE', lab/'error_patterns/base_nervegt.h5'),
        ('BarlowTrack base', 'StarDist', lab/'error_patterns/base_centroidgt.h5'),
        ('fDNC', 'StarDist', fn),
        ('BarlowTrack trial 59', 'StarDist', None),
    ]
    rows = []
    for method, masks, path in tracks:
        st, gt = (sd_status, sd_gt) if masks=='StarDist' else (nv_status, nv_gt)
        if path is None:
            pred = np.full(sd_gt.shape, np.nan)
            pred[t,j] = geom.prediction
        else:
            pred = match_native_tracks(path, gt, names)
        native = np.isin(st,[0,3,4,5])
        common = native & np.isin(sd_status,[0,3,4,5]) & np.isin(nv_status,[0,3,4,5])
        for cohort, eligible in [('native',native),('common retained',common)]:
            for cutoff, high in [(None,None)] + [(n,None) for n in [20,25,30,35,40,45,50]] + [(40,60)]:
                remove = projection >= cutoff if cutoff is not None else np.zeros(st.shape,bool)
                if high is not None:
                    remove &= projection <= high
                kept = eligible & ~remove
                assigned = kept & (st==0)
                correct = int((assigned & (gt==pred)).sum())
                rows.append(dict(method=method, masks=masks, cohort=cohort, cutoff=cutoff, upper=high,
                                 removed=int((eligible & remove).sum()), assigned=int(assigned.sum()),
                                 kept=int(kept.sum()), correct=correct, accuracy_assigned=correct/assigned.sum(),
                                 accuracy_kept=correct/kept.sum()))
    pd.DataFrame(rows).to_csv(args.out,index=False)


if __name__=='__main__':
    main()
