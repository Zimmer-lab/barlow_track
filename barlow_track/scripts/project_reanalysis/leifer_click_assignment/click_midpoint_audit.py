"""Describe strict Leifer clicks relative to two StarDist centroids and find image examples.

Input CSV is from click_surface_errors.py. The example search uses no tracking
predictions. NeRVE labels are the original detections, excluding pseudo masks.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import zarr
from scipy import ndimage
from scipy.signal import find_peaks as density_peaks
from scipy.spatial.distance import cdist

from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_XY_UM, LEIFER_ZXY_UM

SPACING = LEIFER_ZXY_UM


def geometry(clicks, metadata, positions):
    parts = []
    for t, frame in clicks.groupby('t', sort=False):
        cells = metadata[t]
        labels = cells.index.to_numpy()
        centers = np.stack(cells.centroids)
        points = np.array([positions[name][t] for name in frame.neuron])
        own = cells.index.get_indexer(frame.reference)
        assert (own >= 0).all()
        distances = cdist(points * SPACING, centers * SPACING)
        rows = np.arange(len(frame))
        a = distances[rows, own].copy()
        distances[rows, own] = np.inf
        alt = distances.argmin(axis=1)
        b = distances[rows, alt]
        mid = (centers[own] + centers[alt]) / 2
        separation = np.linalg.norm((centers[own] - centers[alt]) * SPACING, axis=1)
        predicted = cells.index.get_indexer(frame.prediction)
        wrong = frame.alternative_um.notna().to_numpy()
        assert (predicted[wrong] >= 0).all()
        pred_um = np.full(len(frame), np.nan)
        pred_mid_um = pred_um.copy()
        pred_um[wrong] = distances[rows[wrong], predicted[wrong]]
        pred_mid = (centers[own[wrong]] + centers[predicted[wrong]]) / 2
        pred_mid_um[wrong] = np.linalg.norm((points[wrong] - pred_mid) * SPACING, axis=1)
        parts.append(frame.assign(own_um=a, rival_um=b, rival=labels[alt],
                                  predicted_centroid_um=pred_um, predicted_midpoint_um=pred_mid_um,
                                  ratio=np.minimum(a, b) / np.maximum(a, b),
                                  midpoint_um=np.linalg.norm((points-mid)*SPACING, axis=1),
                                  separation_um=separation,
                                  z=points[:, 0], x=points[:, 1], y=points[:, 2]))
    return pd.concat(parts)


def find_peaks(row, sd, nv, red):
    # Work on the optical plane through the click, without axial projection.
    z, x, y = np.rint([row.z, row.x, row.y]).astype(int)
    x0, y0 = max(x-17, 0), max(y-17, 0)
    crop = np.s_[x0:x+18, y0:y+18]
    nerve = nv[z][crop]
    label = nerve[x-x0, y-y0]
    if not 0 < label < 1000:
        return
    connected, _ = ndimage.label(nerve == label)
    common = connected == connected[x-x0, y-y0]
    sd_plane = sd[z][crop]
    raw = red[z][crop].astype(float)
    smoothed = ndimage.gaussian_filter(raw, 1)
    peaks = []
    for target in (row.reference, row.rival):
        interior = sd_plane == target
        # Each peak must be a local image maximum independently of segmentation.
        local_max = smoothed == ndimage.maximum_filter(smoothed, size=5)
        allowed = common & interior & local_max
        if not allowed.any():
            return
        peak = np.unravel_index(np.argmax(np.where(allowed, smoothed, -np.inf)), common.shape)
        peaks.append(np.asarray(peak, dtype=float))
    delta = peaks[1] - peaks[0]
    length = np.linalg.norm(delta)
    if length < 5:
        return
    click = np.array([row.x-x0, row.y-y0])
    fraction = (click-peaks[0]) @ delta / length**2
    line_offset = np.linalg.norm(click - peaks[0] - fraction*delta)*SPACING[1]
    line = np.linspace(peaks[0], peaks[1], 51).T
    profile = ndimage.map_coordinates(smoothed, line, order=1)
    floor = np.percentile(smoothed, 10)
    peak_level = min(profile[0], profile[-1]) - floor
    if peak_level <= 0:
        return
    dip = (min(profile[0],profile[-1]) - profile[12:39].min()) / peak_level
    dim_at_click = (min(profile[0],profile[-1]) - ndimage.map_coordinates(
        smoothed, click[:,None], order=1)[0]) / peak_level
    return dict(nerve_label=label, peak1_x=peaks[0][0]+x0, peak1_y=peaks[0][1]+y0,
                peak2_x=peaks[1][0]+x0, peak2_y=peaks[1][1]+y0,
                peak_sep_um=length*SPACING[1], fraction=fraction,
                line_offset_um=line_offset, dip=dip, dim_at_click=dim_at_click)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('clicks','project','nwb','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--geometry-only', action='store_true')
    parser.add_argument('--review-table', type=Path, help='Write geometric candidates without tracker outputs')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    clicks = pd.read_csv(args.clicks)
    metadata = pd.read_pickle(args.project/'1-segmentation/metadata.pickle')
    with h5py.File(args.nwb, 'r') as nwb:
        series = nwb['processing/CalciumActivity/NeuronCentroids']
        positions = {name: series[name]['data'][:][:,[2,0,1]] for name in clicks.neuron.unique()}
        geom = geometry(clicks, metadata, positions)
        geom.to_csv(args.out/'geometry.csv.gz', index=False)
        close = geom[geom.alternative_um <= 1]
        ratio = np.minimum(close.own_um, close.predicted_centroid_um) / np.maximum(
            close.own_um, close.predicted_centroid_um)
        print(f'Within 1 µm of predicted mask: {len(close)}; centroid ratio >= 0.9: '
              f'{(ratio >= .9).sum()}; within 0.5 µm of their midpoint: '
              f'{(close.predicted_midpoint_um <= .5).sum()}', flush=True)
        for name, rows in [('all assigned', geom), ('wrong mask', geom[geom.alternative_um.notna()])]:
            hist, edges = np.histogram(rows.own_um, bins=160, range=(0, 4))
            centers = (edges[1:] + edges[:-1]) / 2
            for width in (.055, .1, .15, .2):
                density = ndimage.gaussian_filter1d(hist.astype(float), width / .025)
                modes, _ = density_peaks(density, prominence=.04*density.max())
                print(name, 'smoothing (µm)', width, 'modes (µm)', centers[modes].round(3))
        if args.review_table:
            review = geom[(geom.ratio >= .9) & (geom.midpoint_um <= .5) & (geom.other_mask_um <= LEIFER_XY_UM)]
            fields = ['neuron', 't', 'z', 'x', 'y', 'reference', 'rival', 'own_um', 'rival_um',
                      'ratio', 'midpoint_um', 'other_mask_um']
            review[fields].to_csv(args.review_table, index=False)
        if args.geometry_only:
            return
        sd_masks = zarr.open(str(args.project/'1-segmentation/masks.zarr'),mode='r')
        nv_masks = nwb['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data']
        image = nwb['acquisition/CalciumImageSeries/data']
        candidates = geom[(geom.other_mask_um <= LEIFER_XY_UM) & (geom.midpoint_um <= 1) &
                          (geom.ratio >= .8)]
        # Decode only volumes in which a measured candidate lies inside a real
        # NeRVE mask. Requiring both peaks in that component is a further check.
        examples = []
        for t, group in candidates.groupby('t'):
            nv = nv_masks[t].transpose(2,0,1)
            vox = np.rint(group[['z','x','y']]).astype(int).to_numpy()
            labels = nv[tuple(vox.T)]
            group = group[(labels>0) & (labels<1000)]
            if group.empty:
                continue
            sd = sd_masks[t]
            red = image[t,:,:,:,0].transpose(2,0,1)
            for row in group.itertuples(index=False):
                measurements = find_peaks(row, sd, nv, red)
                if measurements is not None:
                    examples.append(dict(t=t, neuron=row.neuron, **measurements))
            if t % 100 == 0:
                print(t, len(examples),flush=True)
        pd.DataFrame(examples).to_csv(args.out/'example_candidates.csv',index=False)


if __name__ == '__main__':
    main()
