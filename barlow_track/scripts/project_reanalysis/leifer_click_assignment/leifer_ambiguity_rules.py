"""Tracker-blind rules for which Leifer clicks are ambiguous between two StarDist masks.

Two rules, both computed from the manual clicks and the StarDist segmentation only. No tracking
output is read, so the cutoff cannot be tuned on tracking accuracy.

1. Mirror (empirical null), the primary rule. For each click, the signed offset u from its own
   centroid A is measured along the direction to A's nearest StarDist neighbour B, in percent of
   the A-B separation (0% = A, 100% = B). The direction comes from the segmentation alone, so,
   unlike the click-dependent rival of the supplement's projection, it does not push u positive by
   construction. If click scatter about A is symmetric, the clicks behind A (u < 0) estimate the
   ordinary scatter, and the excess of clicks at +x over -x is the population pulled towards B.
   pi(x) = 1 - n(-x) / n(+x) is the fraction of that excess in each bin. It is fitted as a
   non-decreasing function of x (isotonic regression), and the boundary is the first bin where it
   reaches 1/2: past it, most clicks are not ordinary scatter about A. With no such bin, the data
   show no ambiguity beyond symmetric scatter. Tail bins are merged from the outside in until each
   holds MIN_COUNT clicks on the + side, so a few stray far clicks cannot cross 1/2 by chance.
   95% intervals come from resampling neuron identities.
   Stratified by separation (terciles) and pair orientation (axial vs lateral), because a fixed
   percentage means a different physical distance for close and far pairs, and the z spacing is
   4.65x the xy spacing.

   Known confound: StarDist masks of touching nuclei may be clipped where they meet, shifting each
   centroid away from its neighbour, so clicks at the true nucleus centre would sit at u > 0 even
   without ambiguity. The core median of u (|u| < 20%) measures any such shift; the variant
   mirrored about that median is reported as a diagnostic, not as the rule.

2. Noise model (cross-check). Posterior that a click belongs to its own mask, against every
   centroid in the volume, under anisotropic Gaussian click scatter with equal priors. Scales:
   annotation jitter from click_jitter.py (robust and plain s.d.), and the total per-axis scatter
   of click minus own centroid (robust s.d., which also contains per-neuron offsets and centroid
   error). Reported as the clicks with posterior below 0.95 and 0.99, and as the supplement's
   projection percentiles of those clicks.

The cohort matches leifer_click_cohorts.py: on-mask clicks (sd_label > 0) at least 1 um from any
other click. With --reference_mixture (docs/paper/leifer_projection_mixture.csv), the click count
and the count at the two-component crossover must reproduce the supplement's panel D fit.

    python barlow_track/scripts/project_reanalysis/leifer_click_assignment/leifer_ambiguity_rules.py \
        --root /lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions \
        --spacing <shared_mask_spacing.py output csv> \
        --jitter ~/.cache/barlow_scratch/train/leifer_reseg/click_jitter/summary.json \
        --reference_mixture docs/paper/leifer_projection_mixture.csv --out <dir>
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.isotonic import IsotonicRegression

from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_ZXY_UM

SCALE = LEIFER_ZXY_UM  # um per voxel, z x y
STARDIST = 'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
NWB = 'leifer_reexport/Leifer_NeRVE_Worm1_reexport_A2.nwb'
CORE_PCT = 20.0
MIN_COUNT = 50
POSTERIORS = (.95, .99)


def click_geometry(points_um, centers_um, own):
    """Per-click geometry in one volume; points and centres in um, own indexes centers_um.

    Returns u along the click-independent own -> nearest-neighbour direction (um and percent of
    the separation), the perpendicular offset, the axial share of the separation, and the
    supplement's click-dependent projection (rival = centroid nearest the click, own excluded).
    """
    n = len(points_um)
    out = {k: np.full(n, np.nan) for k in ('s_um', 'u_um', 'u_pct', 'perp_um', 'axial_share',
                                           'projection_click')}
    out['neighbour'] = np.full(n, -1)
    if len(centers_um) < 2 or n == 0:
        return out
    a = centers_um[own]
    cc = cdist(centers_um, centers_um)
    np.fill_diagonal(cc, np.inf)
    nb = cc.argmin(axis=1)[own]
    axis = centers_um[nb] - a
    s = np.linalg.norm(axis, axis=1)
    offset = points_um - a
    u = np.sum(offset * axis, axis=1) / s
    out.update(s_um=s, u_um=u, u_pct=100 * u / s, neighbour=nb,
               perp_um=np.sqrt(np.maximum(np.sum(offset ** 2, axis=1) - u ** 2, 0)),
               axial_share=np.abs(axis[:, 0]) / s)
    dist = cdist(points_um, centers_um)
    dist[np.arange(n), own] = np.inf
    diff = centers_um[dist.argmin(axis=1)] - a
    out['projection_click'] = 100 * np.sum(offset * diff, axis=1) / np.sum(diff * diff, axis=1)
    return out


def own_posterior(points_um, centers_um, own, sigma_um):
    """P(click belongs to its own centroid) among all centroids, Gaussian scatter, equal priors."""
    z = (points_um[:, None, :] - centers_um[None, :, :]) / np.asarray(sigma_um)
    logp = -.5 * np.sum(z ** 2, axis=2)
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p[np.arange(len(points_um)), own] / p.sum(axis=1)


def mirror_counts(u_pct, edges):
    """Counts at +x and at the mirrored -x for bins [edges[i], edges[i+1])."""
    pos = np.histogram(u_pct, bins=edges)[0]
    neg = np.histogram(-u_pct, bins=edges)[0]
    # np.histogram closes the last bin on the right; keep the mirror exactly symmetric.
    pos[-1] -= np.sum(u_pct == edges[-1])
    neg[-1] -= np.sum(-u_pct == edges[-1])
    return pos, neg


def merge_sparse(pos, neg, edges, min_count):
    """Merge bins from the outside in until each holds at least min_count clicks on the + side.

    Without this, a far-tail bin with 2 clicks at +x and none at -x reads as 100% excess.
    """
    keep, acc = [len(edges) - 1], 0
    for i in range(len(pos) - 1, 0, -1):
        acc += pos[i]
        if acc >= min_count:
            keep.append(i)
            acc = 0
    keep.append(0)
    cut = np.array(sorted(set(keep)))
    sums = lambda x: np.add.reduceat(np.asarray(x, float), cut[:-1])
    return sums(pos), sums(neg), np.asarray(edges, float)[cut]


def mirror_boundary(pos, neg, edges, level=.5, min_count=MIN_COUNT):
    """Isotonic excess fraction per (merged) bin and the left edge of the first bin where it reaches level.

    Returns the merged edges, counts, raw excess, fitted excess and the boundary (nan if none).
    """
    pos, neg, edges = merge_sparse(pos, neg, edges, min_count)
    ok = pos > 0
    pi = np.full(len(pos), np.nan)
    pi[ok] = 1 - neg[ok] / pos[ok]
    fit = np.full(len(pos), np.nan)
    if ok.sum() >= 2:
        iso = IsotonicRegression(increasing=True, y_min=None, y_max=1., out_of_bounds='clip')
        fit[ok] = iso.fit_transform(edges[:-1][ok], pi[ok], sample_weight=pos[ok])
    hit = np.flatnonzero(ok & (fit >= level))
    return edges, pos, neg, pi, fit, (float(edges[hit[0]]) if len(hit) else np.nan)


def bootstrap_boundary(u_pct, groups, edges, reps, seed, center=0.):
    """Boundary over identity resamples (clusters = neurons): median and 95% interval, share without one."""
    labels, inverse = np.unique(groups, return_inverse=True)
    pos = np.zeros((len(labels), len(edges) - 1))
    neg = np.zeros_like(pos)
    for k in range(len(labels)):
        pos[k], neg[k] = mirror_counts(u_pct[inverse == k] - center, edges)
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
        found.append(mirror_boundary(w @ pos, w @ neg, edges)[-1])
    found = np.array(found)
    fin = found[np.isfinite(found)]
    q = np.percentile(fin, [2.5, 50, 97.5]) if len(fin) else [np.nan] * 3
    return dict(boundary_median=float(q[1]), ci95=[float(q[0]), float(q[2])],
                share_without_boundary=float(np.mean(~np.isfinite(found))), reps=reps)


def mirror_report(frame, edges, reps, seed, center=0.):
    merged, pos, neg, pi, fit, boundary = mirror_boundary(*mirror_counts(frame.u_pct.to_numpy() - center, edges),
                                                          edges)
    table = pd.DataFrame(dict(lo=merged[:-1], hi=merged[1:], n_pos=pos, n_neg=neg, excess=pi, excess_fit=fit))
    s_med = float(frame.s_um.median())
    res = dict(n=len(frame), center_pct=center, boundary_pct=boundary,
               boundary_um_at_median_separation=boundary * s_med / 100 if np.isfinite(boundary) else np.nan,
               median_separation_um=s_med,
               clicks_at_or_beyond=int((frame.u_pct - center >= boundary).sum()) if np.isfinite(boundary) else 0,
               bootstrap=bootstrap_boundary(frame.u_pct.to_numpy(), frame.neuron.to_numpy(), edges, reps, seed, center))
    return res, table


def volumes(clicks, metadata, positions):
    """Yield (t, rows, centres um, own index, click points um) for volumes with at least two objects."""
    for t, frame in clicks.groupby('t', sort=True):
        objs = metadata.get(t)
        if objs is None or len(objs) < 2:
            continue
        centers = np.stack(objs.centroids).astype(float) * SCALE
        own = objs.index.get_indexer(frame.sd_label)
        assert (own >= 0).all(), f'click mask label missing from metadata at t={t}'
        points = np.stack([positions[name][t] for name in frame.neuron]) * SCALE
        yield objs, frame, centers, own, points


def geometry_table(clicks, metadata, positions):
    parts = []
    for objs, frame, centers, own, points in volumes(clicks, metadata, positions):
        geo = click_geometry(points, centers, own)
        cols = {k: v for k, v in geo.items() if k != 'neighbour'}
        cols['neighbour_label'] = objs.index.to_numpy()[geo['neighbour']]
        cols.update({f'offset_{ax}_um': (points - centers[own])[:, i] for i, ax in enumerate('zxy')})
        parts.append(frame.assign(**cols))
    return pd.concat(parts, ignore_index=True)


def add_posteriors(geo, metadata, positions, sigmas):
    cols = {f'p_own_{name}': np.full(len(geo), np.nan) for name in sigmas}
    for _, frame, centers, own, points in volumes(geo, metadata, positions):
        for name, sigma in sigmas.items():
            cols[f'p_own_{name}'][frame.index] = own_posterior(points, centers, own, sigma)
    return geo.assign(**cols)


def robust_sd(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True, help='barlow_track_revisions folder')
    p.add_argument('--spacing', type=Path, required=True, help='shared_mask_spacing.py output')
    p.add_argument('--jitter', type=Path, help='click_jitter.py summary.json (stardist_mask entry)')
    p.add_argument('--reference_mixture', type=Path, help='docs/paper/leifer_projection_mixture.csv')
    p.add_argument('--bin_pct', type=float, default=2.5)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    clicks = pd.read_csv(a.spacing)
    clicks = clicks[(clicks.sd_label > 0) & (clicks.nearest_click_um >= 1)].copy()
    metadata = pd.read_pickle(a.root / STARDIST / '1-segmentation/metadata.pickle')
    with h5py.File(a.root / NWB, 'r') as f:
        series = f['processing/CalciumActivity/NeuronCentroids']
        positions = {n: series[n]['data'][:][:, [2, 0, 1]] for n in clicks.neuron.unique()}

    sigmas = {}
    if a.jitter:
        jit = json.load(open(a.jitter))['stardist_mask']
        sigmas['jitter_robust'] = jit['sigma_per_axis_um_zxy_robust']
        sigmas['jitter_sd'] = jit['sigma_per_axis_um_zxy_sd']
    geo = geometry_table(clicks, metadata, positions)
    geo = geo[np.isfinite(geo.u_pct)].reset_index(drop=True)
    sigmas['total_robust'] = [robust_sd(geo[f'offset_{ax}_um'].to_numpy()) for ax in 'zxy']
    geo = add_posteriors(geo, metadata, positions, sigmas)

    summary = dict(n=len(geo), sigmas_um_zxy=sigmas)
    if a.reference_mixture is not None:
        ref = pd.read_csv(a.reference_mixture).query("cohort=='all' and components==2 and rank==1").squeeze()
        at_or_above = int((geo.projection_click >= ref.upper_crossover).sum())
        summary['reproduction'] = dict(n=len(geo), reference_n=int(ref.n), at_or_above=at_or_above,
                                       reference_at_or_above=int(ref.at_or_above))
        assert len(geo) == ref.n and at_or_above == ref.at_or_above, summary['reproduction']
    summary['supplement_cutoff_counts'] = {c: int((geo.projection_click >= c).sum()) for c in (25, 30, 40)}

    hi = a.bin_pct * np.ceil(max(geo.u_pct.abs().quantile(.999), 60) / a.bin_pct)
    edges = np.arange(0, hi + a.bin_pct / 2, a.bin_pct)
    core = geo.u_pct[geo.u_pct.abs() < CORE_PCT]
    summary['core_median_u_pct'] = float(core.median())
    summary['core_median_u_um'] = float(geo.u_um[geo.u_pct.abs() < CORE_PCT].median())

    primary, table = mirror_report(geo, edges, a.bootstrap, a.seed)
    table.to_csv(a.out / 'mirror_table.csv', index=False)
    summary['mirror_primary'] = primary
    summary['mirror_core_centered'] = mirror_report(geo, edges, a.bootstrap, a.seed, center=summary['core_median_u_pct'])[0]
    terciles = pd.qcut(geo.s_um, 3, labels=['close', 'middle', 'far'])
    orient = np.where(geo.axial_share > .5, 'axial', 'lateral')
    strata = {}
    for name, keep in [*[(f'separation {k}', terciles == k) for k in ['close', 'middle', 'far']],
                       *[(f'orientation {k}', orient == k) for k in ['axial', 'lateral']]]:
        res, _ = mirror_report(geo[keep], edges, a.bootstrap, a.seed)
        res['separation_um_range'] = [float(geo.s_um[keep].min()), float(geo.s_um[keep].max())]
        strata[name] = res
    summary['mirror_strata'] = strata

    noise = {}
    for name in sigmas:
        col = geo[f'p_own_{name}']
        for level in POSTERIORS:
            low = col < level
            pc = geo.projection_click[low]
            noise[f'{name} p<{level}'] = dict(
                sigma_um_zxy=sigmas[name], clicks=int(low.sum()),
                projection_click_pct_10_50_90=np.percentile(pc, [10, 50, 90]).round(1).tolist() if low.any() else None)
    summary['noise_model'] = noise

    geo.to_csv(a.out / 'ambiguity_clicks.csv.gz', index=False)
    with open(a.out / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))
    plot(table, primary, a.out / 'mirror.pdf')


def plot(table, primary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    mid = (table.lo + table.hi) / 2
    top.step(mid, table.n_pos, where='mid', label='towards nearest neighbour (+x)')
    top.step(mid, table.n_neg, where='mid', label='away from it, mirrored (-x)')
    top.set_yscale('log')
    top.set_ylabel('Clicks per bin')
    top.legend(frameon=False)
    bottom.plot(mid, table.excess, '.', color='0.5', label='1 - n(-x)/n(+x)')
    bottom.plot(mid, table.excess_fit, '-', label='isotonic fit')
    bottom.axhline(.5, ls='--', color='k', lw=.8)
    if np.isfinite(primary['boundary_pct']):
        for ax in (top, bottom):
            ax.axvline(primary['boundary_pct'], color='C3', lw=1)
    bottom.set_ylim(-1, 1)
    bottom.set_xlabel('Position towards the nearest StarDist neighbour (% of separation)')
    bottom.set_ylabel('Excess fraction')
    bottom.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == '__main__':
    main()
