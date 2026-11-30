"""Synthetic checks for project_reanalysis/leifer_merge_signatures.py (no real data needed)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/project_reanalysis/leifer_click_assignment/leifer_merge_signatures.py'
spec = importlib.util.spec_from_file_location('leifer_merge_signatures', SCRIPT)
lms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lms)

SHAPE = (12, 60, 60)


def blob(center_vox, sigma_um=.8):
    g = np.indices(SHAPE).astype(float)
    d2 = sum(((g[i] - center_vox[i]) * lms.SCALE[i] / sigma_um) ** 2 for i in range(3))
    return np.exp(-d2 / 2)


def scene(two_nuclei, nerve_merged, stardist_split):
    """Nuclei 3.5 um apart along x; returns red, nerve, stardist, centres of A and B (voxels)."""
    a, b = np.array([6., 24.5, 30.]), np.array([6., 24.5 + 3.5 / lms.SCALE[1], 30.])
    red = 1000 * blob(a) + (1000 * blob(b) if two_nuclei else 0) + 50
    if not two_nuclei:
        red = 1000 * blob((a + b) / 2, sigma_um=1.4) + 50
    g = np.indices(SHAPE)
    inside = red > 300
    mid = (a[1] + b[1]) / 2
    sd = np.where(inside, np.where(g[1] < mid, 1, 2), 0).astype(np.uint16)
    if not stardist_split:
        sd[inside] = 1
    # A merged detection covers the dimmer gap between the nuclei (lower threshold).
    nerve = (np.where(red > 200, 1, 0) if nerve_merged else
             np.where(inside, np.where(g[1] < mid, 1, 2), 0)).astype(np.uint16)
    ca = np.argwhere(sd == 1).mean(0)
    cb = np.argwhere(sd == 2).mean(0) if stardist_split else b
    return red, nerve, sd, ca, cb


def features(red, nerve, sd, ca, cb, click):
    return lms.volume_features(red, nerve, sd, np.array([click]), np.array([1]), np.array([2]),
                               np.array([ca]), np.array([cb])).iloc[0]


def frame(row):
    return lms.classify(pd.DataFrame([row])).iloc[0]


def test_merged_detection_over_two_nuclei():
    red, nerve, sd, ca, cb = scene(two_nuclei=True, nerve_merged=True, stardist_split=True)
    f = features(red, nerve, sd, ca, cb, (ca + cb) / 2)
    assert f.ab_dip > .5 and f.mask_dip > .5
    assert f.share_a > .3 and f.share_b > .3
    assert f.click_rel < .5  # the midpoint is dark
    assert frame(f).cls == 'merge'


def test_stardist_split_of_one_nucleus_has_no_dip():
    red, nerve, sd, ca, cb = scene(two_nuclei=False, nerve_merged=True, stardist_split=True)
    f = features(red, nerve, sd, ca, cb, (ca + cb) / 2)
    assert f.ab_dip < .05 and f.mask_dip < .05
    assert frame(f).cls == 'span_nodip'


def test_correct_detections_are_single():
    red, nerve, sd, ca, cb = scene(two_nuclei=True, nerve_merged=False, stardist_split=True)
    f = features(red, nerve, sd, ca, cb, ca)
    assert f.share_b == 0 and f.mask_dip < .05
    assert f.click_to_nerve_centroid_um < .3
    assert frame(f).cls == 'single'


def test_no_nerve_detection():
    red, nerve, sd, ca, cb = scene(two_nuclei=True, nerve_merged=False, stardist_split=True)
    f = features(red, np.zeros_like(nerve), sd, ca, cb, ca)
    assert frame(f).cls == 'no_nerve'


def test_halfway_boundary_on_a_step():
    rng = np.random.default_rng(0)
    u = rng.uniform(0, 80, 40000)
    flag = rng.random(len(u)) < np.where(u >= 30, .8, .1)
    res = lms.halfway_boundary(u, flag, np.arange(0, 82.5, 2.5))
    assert abs(res['base'] - .1) < .03 and abs(res['plateau'] - .8) < .05
    assert res['boundary'] == 30
    boot = lms.bootstrap(u, flag, rng.integers(0, 50, len(u)), np.arange(0, 82.5, 2.5), 50, 0)
    assert boot['ci95'] == [30, 30]


def test_halfway_boundary_flat_is_nan():
    rng = np.random.default_rng(1)
    u = rng.uniform(0, 80, 20000)
    flag = rng.random(len(u)) < .2
    assert np.isnan(lms.halfway_boundary(u, flag, np.arange(0, 82.5, 2.5))['boundary'])


def test_summarize_with_per_neuron_rows():
    """Enough clicks per neuron in core and tail to reach the per-neuron and orientation summaries."""
    rng = np.random.default_rng(3)
    n = 6000
    u = np.r_[rng.uniform(-9, 9, n // 2), rng.uniform(30, 60, n // 2)]
    tail = u >= 30
    spans = rng.random(n) < np.where(tail, .6, .05)
    df = pd.DataFrame(dict(
        neuron=rng.integers(0, 20, n), u_pct=u, axial_share=rng.random(n),
        nerve_label=np.where(rng.random(n) < .9, 5, 0), share_a=np.where(spans, .5, .9), share_b=np.where(spans, .4, 0.),
        ab_dip=rng.random(n), nerve_volume_um3=rng.uniform(15, 30, n), mask_dip=rng.random(n),
        click_rel=rng.random(n), click_to_nerve_centroid_um=rng.random(n)))
    out_df, table, per, out, res = lms.summarize(df, reps=20, seed=0)
    assert len(per) == 20 and {'core_rate', 'tail_rate'} <= set(per.columns)
    assert out['per_neuron_tail30_minus_core10']['share_tail_higher'] > .9
    assert {'halfway_spans_ab_axial', 'halfway_spans_ab_lateral'} <= set(out)
    assert 'cls' in out_df and 'nerve_volume_rel' in out_df
