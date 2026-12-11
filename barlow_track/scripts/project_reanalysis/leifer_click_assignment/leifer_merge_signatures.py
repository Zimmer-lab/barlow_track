"""Image signatures of merged NeRVE detections at Leifer clicks, against position towards the neighbour.

Hypothesis: clicks displaced towards a neighbouring nucleus were placed on NeRVE detections that
merged two nuclei, so the click sits between them. Every measurement uses the raw red channel, the
original NeRVE detections (labels 1-999, pseudo masks excluded) and the StarDist masks. No tracking
output is read and no comparison across time is made.

Per click, with A = the StarDist object holding the click and B = A's nearest StarDist neighbour
(the click-independent axis of leifer_ambiguity_rules.py, whose ambiguity_clicks.csv.gz is the input):

- NeRVE detection at the click voxel: its volume, its volume relative to the median NeRVE volume
  at core clicks (|u| < 20%), the click's distance to its centroid, and the share of its voxels in
  StarDist A and in B. spans_AB: at least SPAN_SHARE of its voxels in each of A and B.
- mask_dip: deepest relative intensity dip between two local maxima of the smoothed red inside the
  NeRVE detection that are at least MIN_PEAK_SEP_UM apart (0 with fewer than two such maxima).
- ab_dip: relative dip on the smoothed red along the straight line from A's centroid to B's. Along z
  (1.5 um planes) two nuclei may show no dip, so every result is also split by pair orientation
  (axial: |z| share of the A-B separation > 1/2).
- click_rel: smoothed red at the click relative to A's centroid. Dips and click_rel are relative to
  a local background (10th percentile of a box padded by BG_PAD_UM).

A dip is (lower end - minimum between) / (lower end - background): 0 = no dip, 1 = down to background.

Classes (fixed before the data are read; see the notebook entry):
  no_nerve      no NeRVE detection at the click
  merge         spans_AB and ab_dip >= DIP: one NeRVE detection over two optically separate nuclei
  span_nodip    spans_AB and ab_dip < DIP: StarDist split one nucleus, or an unresolved merge
  single        NeRVE detection not spanning both A and B

Threshold: the rate of spans_AB (merge + span_nodip) per position bin u, fitted non-decreasing
(isotonic, bins merged to >= MIN_COUNT clicks), and the boundary is the first bin whose fit reaches
half-way between the base (first bin) and the plateau (last bin). No boundary unless the raw rate of
the last bin exceeds the first (one-sided two-proportion test, p < RISE_P). Identity-resampled 95%
intervals.
Controls: the same rates on the mirrored side (u < 0), and per-neuron tail minus core rates.

    python barlow_track/scripts/project_reanalysis/leifer_click_assignment/leifer_merge_signatures.py \
        --root /lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions \
        --clicks ~/.cache/barlow_scratch/leifer_ambiguity/ambiguity_clicks.csv.gz \
        --out ~/.cache/barlow_scratch/leifer_merge --workers 4
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import zarr
from scipy import ndimage
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression

from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_ZXY_UM

SCALE = LEIFER_ZXY_UM  # um per voxel, z x y
STARDIST = 'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
NWB = 'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb'
SMOOTH_UM = .4
MIN_PEAK_SEP_UM = 1.5
PEAK_FOOTPRINT = (3, 5, 5)  # z x y voxels for local maxima
TOP_PEAKS = 5
BG_PAD_UM = 2.
SPAN_SHARE = .2
DIP = .2
CORE_PCT = 20.
MIN_COUNT = 50
LINE_SAMPLES = 101
RISE_P = 1e-3
MASK_FIELDS = ('nerve_volume_um3', 'click_to_nerve_centroid_um', 'share_a', 'share_b', 'n_stardist_20', 'mask_dip',
               'mask_peaks', 'mask_voxels')


def dip(profile, background):
    """Relative dip between the two ends of a profile (inner 80% searched)."""
    lo_end = min(profile[0], profile[-1])
    n = len(profile)
    inner = profile[n // 10: n - n // 10]
    height = lo_end - background
    if height <= 0 or len(inner) == 0:
        return 0.
    return float(np.clip((lo_end - inner.min()) / height, 0, None))


def line_profile(volume, p, q, samples=LINE_SAMPLES):
    pts = np.linspace(p, q, samples).T
    return ndimage.map_coordinates(volume, pts, order=1, mode='nearest')


def box(center_lo, center_hi, shape, pad_um):
    pad = np.ceil(pad_um / SCALE).astype(int)
    lo = np.maximum(np.floor(np.minimum(center_lo, center_hi)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(np.maximum(center_lo, center_hi)).astype(int) + pad + 1, shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def mask_dip(smooth, mask_slice, mask, background):
    """Deepest dip between distinct local maxima inside one mask (slice-local coordinates)."""
    local = smooth[mask_slice]
    peaks = (local == ndimage.maximum_filter(local, size=PEAK_FOOTPRINT)) & mask
    idx = np.argwhere(peaks)
    if len(idx) < 2:
        return 0., len(idx)
    order = np.argsort(local[tuple(idx.T)])[::-1][:TOP_PEAKS]
    idx = idx[order]
    best = 0.
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if np.linalg.norm((idx[i] - idx[j]) * SCALE) < MIN_PEAK_SEP_UM:
                continue
            best = max(best, dip(line_profile(local, idx[i], idx[j]), background))
    return best, len(idx)


def volume_features(red, nerve, sd, clicks_vox, a_lab, b_lab, a_cen, b_cen):
    """Features for the clicks of one volume; arrays are (Z, X, Y), positions in voxels (z, x, y)."""
    smooth = ndimage.gaussian_filter(red.astype(np.float32), SMOOTH_UM / SCALE)
    counts = np.bincount(nerve.ravel())
    slices = ndimage.find_objects(nerve)
    shape = np.array(red.shape)
    rows = []
    for k in range(len(clicks_vox)):
        c = clicks_vox[k]
        v = tuple(np.clip(np.rint(c).astype(int), 0, shape - 1))
        lab = int(nerve[v])
        pair_box = box(a_cen[k], b_cen[k], shape, BG_PAD_UM)
        bg = float(np.percentile(smooth[pair_box], 10))
        prof = line_profile(smooth, a_cen[k], b_cen[k])
        at_a = float(ndimage.map_coordinates(smooth, a_cen[k][:, None], order=1, mode='nearest')[0])
        at_c = float(ndimage.map_coordinates(smooth, np.asarray(c, float)[:, None], order=1, mode='nearest')[0])
        row = dict(nerve_label=lab, ab_dip=dip(prof, bg), background=bg,
                   click_rel=(at_c - bg) / (at_a - bg) if at_a > bg else np.nan,
                   **{k: np.nan for k in MASK_FIELDS})
        if 1 <= lab <= 999 and slices[lab - 1] is not None:
            sl = slices[lab - 1]
            mask = nerve[sl] == lab
            labels_in = sd[sl][mask]
            n = mask.sum()
            vox = np.argwhere(mask) + [s.start for s in sl]
            m_box = box(vox.min(0), vox.max(0), shape, BG_PAD_UM)
            m_bg = float(np.percentile(smooth[m_box], 10))
            md, npk = mask_dip(smooth, sl, mask, m_bg)
            row.update(nerve_volume_um3=counts[lab] * np.prod(SCALE),
                       click_to_nerve_centroid_um=float(np.linalg.norm((c - vox.mean(0)) * SCALE)),
                       share_a=float(np.mean(labels_in == a_lab[k])), share_b=float(np.mean(labels_in == b_lab[k])),
                       n_stardist_20=int(sum(np.mean(labels_in == L) >= SPAN_SHARE for L in np.unique(labels_in) if L)),
                       mask_dip=md, mask_peaks=npk, mask_voxels=int(n))
        rows.append(row)
    return pd.DataFrame(rows)


def classify(df):
    real = df.nerve_label.between(1, 999) & df.share_a.notna()
    spans = real & (df.share_a >= SPAN_SHARE) & (df.share_b >= SPAN_SHARE)
    cls = np.select([~real, spans & (df.ab_dip >= DIP), spans], ['no_nerve', 'merge', 'span_nodip'], 'single')
    return df.assign(spans_ab=spans, cls=cls)


def merge_sparse(n, k, edges, min_count=MIN_COUNT):
    """Merge bins from the outside in until each has min_count clicks."""
    keep, acc = [len(edges) - 1], 0
    for i in range(len(n) - 1, 0, -1):
        acc += n[i]
        if acc >= min_count:
            keep.append(i)
            acc = 0
    keep.append(0)
    cut = np.array(sorted(set(keep)))
    s = lambda x: np.add.reduceat(np.asarray(x, float), cut[:-1])
    return s(n), s(k), np.asarray(edges, float)[cut]


def halfway_boundary(u, flag, edges):
    """Isotonic rate of flag over u bins; first bin reaching half-way between base and plateau."""
    n = np.histogram(u, bins=edges)[0]
    k = np.histogram(u[flag], bins=edges)[0]
    n, k, e = merge_sparse(n, k, edges)
    ok = n > 0
    rate = np.where(ok, k / np.maximum(n, 1), np.nan)
    fit = np.full(len(n), np.nan)
    fit[ok] = IsotonicRegression(increasing=True).fit_transform(e[:-1][ok], rate[ok], sample_weight=n[ok])
    base, plateau = fit[ok][0], fit[ok][-1]
    half = (base + plateau) / 2
    hit = np.flatnonzero(ok & (fit >= half))
    # A boundary needs a real rise: raw first vs last bin, one-sided two-proportion z-test.
    (n1, k1), (n2, k2) = (n[ok][0], k[ok][0]), (n[ok][-1], k[ok][-1])
    pooled = (k1 + k2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    p_rise = float(norm.sf((k2 / n2 - k1 / n1) / se)) if se > 0 else 1.
    boundary = float(e[hit[0]]) if p_rise < RISE_P and len(hit) else np.nan
    return dict(edges=e, n=n, k=k, rate=rate, fit=fit, base=float(base), plateau=float(plateau), p_rise=p_rise,
                boundary=boundary)


def bootstrap(u, flag, groups, edges, reps, seed):
    labels, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(labels), len(labels))
        w = np.bincount(pick, minlength=len(labels))[inv]
        rows = np.repeat(np.arange(len(u)), w)
        out.append(halfway_boundary(u[rows], flag[rows], edges)['boundary'])
    out = np.array(out)
    fin = out[np.isfinite(out)]
    q = np.percentile(fin, [2.5, 50, 97.5]) if len(fin) else [np.nan] * 3
    return dict(median=float(q[1]), ci95=[float(q[0]), float(q[2])], share_without=float(np.mean(~np.isfinite(out))))


def run_chunk(args):
    root, times, clicks = args
    meta = pd.read_pickle(root / STARDIST / '1-segmentation/metadata.pickle')
    sdz = zarr.open(str(root / STARDIST / '1-segmentation/masks.zarr'), mode='r')
    parts = []
    with h5py.File(root / NWB, 'r') as f:
        img = f['acquisition/CalciumImageSeries/data']
        nvd = f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data']
        for t in times:
            rows = clicks[clicks.t == t]
            objs = meta[t]
            red = img[t, :, :, :, 0].transpose(2, 0, 1)
            nerve = nvd[t].transpose(2, 0, 1)
            sd = sdz[t]
            assert red.shape == nerve.shape == sd.shape, (t, red.shape, nerve.shape, sd.shape)
            vox = np.rint(rows[['cz', 'cx', 'cy']].to_numpy()).astype(int)
            np.testing.assert_array_equal(sd[tuple(vox.T)], rows.sd_label.to_numpy(), err_msg=f'axis order, t={t}')
            cen = lambda labs: np.stack(objs.loc[labs, 'centroids'].to_numpy()).astype(float)
            feats = volume_features(red, nerve, sd, rows[['cz', 'cx', 'cy']].to_numpy(),
                                    rows.sd_label.to_numpy(), rows.neighbour_label.to_numpy(),
                                    cen(rows.sd_label), cen(rows.neighbour_label))
            parts.append(pd.concat([rows.reset_index(drop=True), feats], axis=1))
    return pd.concat(parts, ignore_index=True)


def summarize(df, reps, seed):
    df = classify(df)
    core = df.u_pct.abs() < CORE_PCT
    ref_volume = float(df.loc[core & df.nerve_volume_um3.notna(), 'nerve_volume_um3'].median())
    df['nerve_volume_rel'] = df.nerve_volume_um3 / ref_volume
    edges = np.arange(0, 102.5, 2.5)
    u = df.u_pct.to_numpy()
    flag = df.spans_ab.to_numpy()
    res = halfway_boundary(u, flag, edges)
    out = dict(n=len(df), reference_nerve_volume_um3=ref_volume,
               halfway_spans_ab=dict(base=res['base'], plateau=res['plateau'], p_rise=res['p_rise'], boundary_pct=res['boundary'],
                                     bootstrap=bootstrap(u, flag, df.neuron.to_numpy(), edges, reps, seed)))
    for orient, keep in [('axial', df.axial_share > .5), ('lateral', df.axial_share <= .5)]:
        r = halfway_boundary(u[keep], flag[keep], edges)
        out[f'halfway_spans_ab_{orient}'] = dict(n=int(keep.sum()), base=r['base'], plateau=r['plateau'],
                                                 p_rise=r['p_rise'], boundary_pct=r['boundary'])
    signed = np.r_[-np.arange(50, 0, -5), np.arange(0, 80.1, 5)]
    bins = pd.cut(df.u_pct, signed, right=False)
    orientation = np.where(df.axial_share > .5, 'axial', 'lateral')
    table = df.groupby([orientation, bins], observed=True).agg(
        n=('cls', 'size'), spans_ab=('spans_ab', 'mean'), merge=('cls', lambda c: np.mean(c == 'merge')),
        span_nodip=('cls', lambda c: np.mean(c == 'span_nodip')), no_nerve=('cls', lambda c: np.mean(c == 'no_nerve')),
        single=('cls', lambda c: np.mean(c == 'single')), mask_dip_ge=('mask_dip', lambda x: np.mean(x >= DIP)),
        volume_rel_median=('nerve_volume_rel', 'median'), ab_dip_median=('ab_dip', 'median'),
        click_rel_median=('click_rel', 'median'), click_to_nerve_centroid_median=('click_to_nerve_centroid_um', 'median'))
    per = []
    for name, g in df.groupby('neuron'):
        c, tl = g[g.u_pct.abs() < 10], g[g.u_pct >= 30]
        if len(c) >= 20 and len(tl) >= 20:
            per.append(dict(neuron=name, core_rate=c.spans_ab.mean(), tail_rate=tl.spans_ab.mean(), n_tail=len(tl)))
    per = pd.DataFrame(per)
    if len(per):
        diff = per['tail_rate'] - per['core_rate']
        out['per_neuron_tail30_minus_core10'] = dict(neurons=len(per), mean=float(diff.mean()),
                                                     median=float(diff.median()),
                                                     share_tail_higher=float(np.mean(diff > 0)))
    out['class_counts_tail30'] = df.loc[df.u_pct >= 30, 'cls'].value_counts().to_dict()
    out['class_counts_core'] = df.loc[core, 'cls'].value_counts().to_dict()
    return df, table, per, out, res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--clicks', type=Path, required=True, help='leifer_ambiguity_rules.py ambiguity_clicks.csv.gz')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit_volumes', type=int, help='smoke runs: first N volumes with clicks')
    p.add_argument('--features', type=Path, help='reuse a saved merge_features.csv.gz instead of the image pass')
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    clicks = pd.read_csv(a.clicks, usecols=['t', 'neuron', 'sd_label', 'neighbour_label', 'u_pct', 's_um',
                                            'projection_click', 'axial_share'])
    with h5py.File(a.root / NWB, 'r') as f:
        series = f['processing/CalciumActivity/NeuronCentroids']
        pos = {n: series[n]['data'][:][:, [2, 0, 1]] for n in clicks.neuron.unique()}
    xyz = np.stack([pos[n][t] for n, t in zip(clicks.neuron, clicks.t)])
    clicks[['cz', 'cx', 'cy']] = xyz
    if a.features:
        return write(a.out, *summarize(pd.read_csv(a.features), a.bootstrap, a.seed))
    times = np.sort(clicks.t.unique())
    if a.limit_volumes:
        times = times[:a.limit_volumes]
    chunks = np.array_split(times, max(1, min(len(times), a.workers * 8)))
    with ProcessPoolExecutor(a.workers) as pool:
        parts = list(pool.map(run_chunk, [(a.root, ch, clicks[clicks.t.isin(ch)]) for ch in chunks]))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(a.out / 'merge_features.csv.gz', index=False)  # saved before summarizing: the pass is the slow part
    write(a.out, *summarize(df, a.bootstrap, a.seed))


def write(outdir, df, table, per, out, res):
    df.to_csv(outdir / 'merge_clicks.csv.gz', index=False)
    table.to_csv(outdir / 'merge_by_position.csv')
    per.to_csv(outdir / 'merge_per_neuron.csv', index=False)
    pd.DataFrame({k: res[k] for k in ('n', 'k', 'rate', 'fit')}).assign(lo=res['edges'][:-1], hi=res['edges'][1:]) \
        .to_csv(outdir / 'merge_halfway_table.csv', index=False)
    with open(outdir / 'summary.json', 'w') as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    print(table.to_string())


if __name__ == '__main__':
    main()
