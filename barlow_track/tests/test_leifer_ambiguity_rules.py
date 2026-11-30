"""Synthetic checks for project_reanalysis/leifer_ambiguity_rules.py (no real project needed)."""
import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/project_reanalysis/leifer_click_assignment/leifer_ambiguity_rules.py'
spec = importlib.util.spec_from_file_location('leifer_ambiguity_rules', SCRIPT)
lar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lar)

EDGES = np.arange(0, 102.5, 2.5)


def lattice(rng, spacing_um=3.5, n=5):
    """Jittered 3D lattice of nucleus centres in um."""
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), -1).reshape(-1, 3) * spacing_um
    return g + rng.normal(0, .4, g.shape)


def synthetic_clicks(rng, volumes=40, sigma=.35, contaminate=0.):
    """Clicks around their own centre; a share is placed 40-60% of the way to the nearest neighbour."""
    rows = []
    for _ in range(volumes):
        c = lattice(rng)
        own = np.arange(len(c))
        pts = c + rng.normal(0, sigma, c.shape)
        if contaminate:
            d = np.linalg.norm(c[:, None] - c[None], axis=2)
            np.fill_diagonal(d, np.inf)
            nb = d.argmin(axis=1)
            moved = rng.random(len(c)) < contaminate
            f = rng.uniform(.4, .6, moved.sum())[:, None]
            pts[moved] = c[moved] + f * (c[nb[moved]] - c[moved]) + rng.normal(0, .1, (moved.sum(), 3))
        g = lar.click_geometry(pts, c, own)
        rows.append(pd.DataFrame(dict(u_pct=g['u_pct'], u_um=g['u_um'], s_um=g['s_um'],
                                      projection_click=g['projection_click'], neuron=own)))
    return pd.concat(rows, ignore_index=True)


def test_geometry_on_a_line():
    centers = np.array([[0., 0, 0], [0, 4, 0], [0, -10, 0]])
    pts = np.array([[0., 0, 0], [0, 2, 0], [0, 1, 1]])
    g = lar.click_geometry(pts, centers, np.zeros(3, int))
    np.testing.assert_allclose(g['u_pct'], [0, 50, 25])
    np.testing.assert_allclose(g['perp_um'], [0, 0, 1])
    np.testing.assert_allclose(g['s_um'], 4)
    # The supplement's projection: own -> centroid nearest the click (side lengths formula).
    own_um = np.linalg.norm(pts - centers[0], axis=1)
    rival_um = np.linalg.norm(pts - centers[1], axis=1)
    np.testing.assert_allclose(g['projection_click'], 50 * (1 + (own_um ** 2 - rival_um ** 2) / 16))


def test_symmetric_scatter_gives_no_boundary_and_click_rival_is_biased():
    df = synthetic_clicks(np.random.default_rng(0))
    pos, neg = lar.mirror_counts(df.u_pct.to_numpy(), EDGES)
    *_, boundary = lar.mirror_boundary(pos, neg, EDGES)
    assert np.isnan(boundary)
    boot = lar.bootstrap_boundary(df.u_pct.to_numpy(), df.neuron.to_numpy(), EDGES, reps=100, seed=0)
    assert boot['share_without_boundary'] > .5
    assert abs(df.u_pct.median()) < 1
    # Choosing the rival nearest the click pushes the old projection positive under the same null.
    assert df.projection_click.median() > 2


def test_contamination_near_the_midpoint_is_found():
    df = synthetic_clicks(np.random.default_rng(1), contaminate=.1)
    pos, neg = lar.mirror_counts(df.u_pct.to_numpy(), EDGES)
    _, _, _, pi, fit, boundary = lar.mirror_boundary(pos, neg, EDGES)
    assert 20 <= boundary <= 45
    assert np.all(np.diff(fit[np.isfinite(fit)]) >= -1e-12)
    boot = lar.bootstrap_boundary(df.u_pct.to_numpy(), df.neuron.to_numpy(), EDGES, reps=100, seed=0)
    assert boot['share_without_boundary'] == 0
    assert boot['ci95'][0] <= boundary <= boot['ci95'][1]


def test_own_posterior():
    centers = np.array([[0., 0, 0], [0, 4, 0], [0, 40, 0]])
    pts = np.array([[0., 0, 0], [0, 2, 0], [0, 3.9, 0]])
    p = lar.own_posterior(pts, centers, np.zeros(3, int), [.5, .3, .3])
    assert p[0] > .999
    assert p[1] == pytest.approx(.5)
    assert p[2] < .001


def test_main_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    T, names = 6, [f'neuron_{i:03d}' for i in range(125)]
    stardist = tmp_path / lar.STARDIST / '1-segmentation'
    stardist.mkdir(parents=True)
    metadata, xyz, rows = {}, np.zeros((T, len(names), 3)), []
    for t in range(T):
        c_um = lattice(rng)
        labels = np.arange(1, len(c_um) + 1) * 3
        c_vox = c_um / lar.SCALE
        metadata[t] = pd.DataFrame({'centroids': list(c_vox)}, index=labels)
        clicks_vox = (c_um + rng.normal(0, .35, c_um.shape)) / lar.SCALE
        xyz[t] = clicks_vox[:, [1, 2, 0]]  # NWB stores x, y, z
        rows.append(pd.DataFrame(dict(t=t, neuron=names, status=0, nearest_click_um=2.,
                                      sd_label=labels, nerve_label=0)))
    pd.to_pickle(metadata, stardist / 'metadata.pickle')
    nwb = tmp_path / lar.NWB
    nwb.parent.mkdir(parents=True)
    with h5py.File(nwb, 'w') as f:
        for j, n in enumerate(names):
            f.create_dataset(f'processing/CalciumActivity/NeuronCentroids/{n}/data', data=xyz[:, j])
    spacing = tmp_path / 'spacing.csv'
    pd.concat(rows).to_csv(spacing, index=False)
    jitter = tmp_path / 'jitter.json'
    jitter.write_text(json.dumps({'stardist_mask': {'sigma_per_axis_um_zxy_robust': [.35, .2, .2],
                                                    'sigma_per_axis_um_zxy_sd': [.53, .3, .3]}}))
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['x', '--root', str(tmp_path), '--spacing', str(spacing), '--jitter',
                                      str(jitter), '--bootstrap', '20', '--out', str(out)])
    lar.main()
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['n'] == T * len(names)
    assert set(summary['sigmas_um_zxy']) == {'jitter_robust', 'jitter_sd', 'total_robust'}
    np.testing.assert_allclose(summary['sigmas_um_zxy']['total_robust'], .35, rtol=.25)
    assert np.isnan(summary['mirror_primary']['boundary_pct'])
    clicks = pd.read_csv(out / 'ambiguity_clicks.csv.gz')
    assert clicks.p_own_total_robust.between(0, 1).all()
    assert (out / 'mirror.pdf').exists() and (out / 'mirror_table.csv').exists()
