"""Audit a saved Leifer tracking run against the original strict StarDist assignments.

Inputs are the A2 re-export NWB, the StarDist masks.zarr, sd_strict_status.npz,
and a saved tracking HDF5 (pred_all, re-matched with gt_valid on the strict reference). Distances use the
original fractional click position and closed, anisotropic voxel boxes. Output
is one row per assigned click. All distances are in micrometres and capped at 4.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import h5py
import numpy as np
import pandas as pd
import zarr
from numba import njit


from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_ZXY_UM
from score_leifer_methods import match_native_tracks

SPACING = LEIFER_ZXY_UM  # z, x, y
CAP = 4.0


def candidate_offsets():
    extent = np.ceil(CAP / SPACING + 1).astype(int)
    offsets = np.array(list(product(*(range(-r, r + 1) for r in extent))))
    # Smallest possible distance between points in the two voxel boxes.
    lower_bound_sq = np.sum((np.maximum(abs(offsets) - 1, 0) * SPACING) ** 2, axis=1)
    order = np.argsort(lower_bound_sq)
    return offsets[order], lower_bound_sq[order]


@njit(nogil=True)
def volume_distances(seg, coords, reference, prediction, offsets, lower_bound_sq):
    distances = np.full((len(reference), 3), np.nan)
    for j in range(len(reference)):
        if np.isnan(reference[j]):
            continue
        point = coords[j]
        voxel = np.rint(point).astype(np.int64)
        assert seg[voxel[0], voxel[1], voxel[2]] == reference[j]
        is_mismatch = np.isfinite(prediction[j]) and prediction[j] != reference[j]
        surface_sq = other_sq = alternative_sq = CAP ** 2
        for i in range(len(offsets)):
            if lower_bound_sq[i] > max(surface_sq, other_sq, alternative_sq if is_mismatch else 0.):
                break
            z, x, y = voxel + offsets[i]
            label = 0  # Beyond the recorded volume is outside the mask.
            if 0 <= z < seg.shape[0] and 0 <= x < seg.shape[1] and 0 <= y < seg.shape[2]:
                label = seg[z, x, y]
            if label == reference[j]:
                continue
            dz = max(abs(point[0] - z) - .5, 0) * SPACING[0]
            dx = max(abs(point[1] - x) - .5, 0) * SPACING[1]
            dy = max(abs(point[2] - y) - .5, 0) * SPACING[2]
            dist_sq = dz * dz + dx * dx + dy * dy
            surface_sq = min(surface_sq, dist_sq)
            if label:
                other_sq = min(other_sq, dist_sq)
                if label == prediction[j]:
                    alternative_sq = min(alternative_sq, dist_sq)
        distances[j, 0] = np.sqrt(surface_sq)
        distances[j, 1] = np.sqrt(other_sq)
        if is_mismatch:
            distances[j, 2] = np.sqrt(alternative_sq)
    return distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('nwb', 'masks', 'status', 'tracks', 'out'):
        parser.add_argument('--' + arg, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with np.load(args.status, allow_pickle=True) as status:
        reference = status['label']
        names = status['names'].astype(str)
        kept = np.isin(status['status'], [0, 3, 4, 5]).sum()
    with h5py.File(args.nwb, 'r') as nwb:
        group = nwb['processing/CalciumActivity/NeuronCentroids']
        xyz = np.stack([group[name]['data'][:] for name in names], axis=1)
        coords = xyz[:, :, [2, 0, 1]].astype(float)
    times = np.arange(len(reference))
    # Identities re-matched (gt_valid) on the current strict reference: the track file's own 'gt' and
    # 'pred_matched' belong to the GT of its evaluation run, stale after the GT is rebuilt (0.25 um, 2026-12-11).
    pred = match_native_tracks(args.tracks, reference, names)  # rows = volumes 0..T-1
    embedded = pd.read_hdf(args.tracks, 'gt').reindex(index=times, columns=names).to_numpy()
    if np.array_equal(embedded, reference, equal_nan=True):  # same GT: the re-match must reproduce the file's
        np.testing.assert_array_equal(pred, pd.read_hdf(args.tracks, 'pred_matched')
                                      .reindex(index=times, columns=names).to_numpy())
    else:
        print('surface: the track file was scored on an older GT; identities re-matched on the current one')
    masks = zarr.open(args.masks, mode='r')
    offsets, bounds = candidate_offsets()

    def measure(t):
        return volume_distances(masks[t], coords[t], reference[t], pred[t], offsets, bounds)

    distances = np.empty((*reference.shape, 3))
    distances[0] = measure(0)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for t, result in enumerate(pool.map(measure, times[1:]), 1):
            distances[t] = result
    t, j = np.where(np.isfinite(reference))
    correct = reference[t, j] == pred[t, j]
    other_named = (pred[t, j, None] == reference[t]).any(axis=1) & ~correct
    frame = pd.DataFrame(dict(t=t, neuron=names[j], reference=reference[t, j],
                              prediction=pred[t, j], correct=correct,
                              prediction_is_other_assigned_neuron=other_named,
                              edge_um=distances[t, j, 0], other_mask_um=distances[t, j, 1],
                              alternative_um=distances[t, j, 2]))
    frame.to_csv(args.out, index=False)
    print(f'{correct.sum()} correct, {len(frame)} assigned, {kept} kept')
    for quantile in (.001, .01, .05, .10):
        cutoff = frame.edge_um.quantile(quantile)
        selected = frame.edge_um <= cutoff
        print(f'Edge quantile {quantile:.3f}, {cutoff:.5f} um, {selected.sum()} clicks, '
              f'{(selected & ~correct).sum()} errors, retained score '
              f'{correct[~selected].sum() / (kept - selected.sum()):.6f}')


if __name__ == '__main__':
    main()
