"""GT neuron positions per benchmark recording, cached, and the saved tracks' per-neuron / per-frame accuracy.

Shared by t1_deformation_table.py (TEST_PLAN T1) and t2_modality_contribution.py (T2).

Positions are (T, N, 3) in (z, x, y). Z_SCALE (z / xy voxel size) converts axial steps to approximate
xy-voxel equivalents. T1 reports displacement in units of the median detection nearest-neighbour distance.

Caches (gt_positions_<lab>.npz, detection_nn_<lab>.json) store the z scale and, for the Leifer GTs, the GT
files' size and mtime (gt_sd_paper.h5, gt_sd_strict.h5); a cache that does not match is rebuilt, so a regenerated
GT is picked up.
"""
import json
import os

os.environ.setdefault('NUMBA_CACHE_DIR', os.path.expanduser('~/.cache/barlow_scratch/numba_cache'))
os.environ.setdefault('MPLCONFIGDIR', os.path.expanduser('~/.cache/barlow_scratch/mpl'))

import numpy as np
import pandas as pd

from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_XY_UM, LEIFER_Z_UM

_F = '/lisc/data/scratch/neurobiology/zimmer/fieseler'
_PAPER = f'{_F}/barlow_track_paper'
_ZIM = f'{_F}/wbfm_projects/manually_annotated/paper_data'
ROUNDS = f'{_F}/barlow_track_revisions/config_files'
_TRACKER = f'{_F}/barlow_track_revisions/wbfm_tracker_baseline'
_LEIFER_SD = f'{_TRACKER}/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'

# GT sources from the exp_results_v2.jsonl records of round_shared_v1 and round_sens_recipe_reps_samuel_185.
GT_PATHS = {
    'zimmer_1123': f'{_ZIM}/2022-11-23_worm11_updated_format/project_config.yaml',
    'zimmer_1128': f'{_ZIM}/ZIM2165_Gcamp7b_worm1-2022_11_28_updated_format/project_config.yaml',
    'zimmer_1210': f'{_ZIM}/ZIM2165_Gcamp7b_worm1-2022-12-10_updated_format/project_config.yaml',
    'flavell': f'{_PAPER}/flavell_data/images_for_charlie/flavell_data.nwb',
    'flavell_2022031603': f'{_PAPER}/flavell_data/forCharlie_2/2022-03-16-03/flavell_data.nwb',
    'flavell_2022032402': f'{_PAPER}/flavell_data/forCharlie_2/2022-03-24-02/flavell_data.nwb',
    'flavell_2022033001': f'{_PAPER}/flavell_data/forCharlie_2/2022-03-30-01/flavell_data.nwb',
    'flavell_2022033002': f'{_PAPER}/flavell_data/forCharlie_2/2022-03-30-02/flavell_data.nwb',
    'samuel': f'{_PAPER}/samuel_data/153.nwb',
    'samuel_137': f'{_PAPER}/samuel_data/137.nwb',
    'samuel_184': f'{_PAPER}/samuel_data/thresholded_segmentation/184-004.nwb',
    'samuel_185': f'{_PAPER}/samuel_data/185-005.nwb',
    'leifer_stardist_strict': f'{_LEIFER_SD}_strictgt',
    'leifer_stardist_paper': f'{_LEIFER_SD}_papergt',
}
# z / xy voxel size of each recording, for the physical motion and geometry analyses (T1, T2, Supplementary Fig. S1).
# Equal to the trained recipe's visnet_z_scale except Leifer: the network keeps 4.65 (1.5 / 0.3226, the xy size it
# was trained with), while the true anisotropy is LEIFER_Z_UM / LEIFER_XY_UM = 6.0 (leifer_units, 2026-12-11). No
# consumer here reproduces network inputs, so none needs the network's 4.65.
_LEIFER_Z_SCALE = LEIFER_Z_UM / LEIFER_XY_UM
Z_SCALE = {'zimmer_1123': 4.615, 'zimmer_1128': 4.615, 'zimmer_1210': 4.615, 'leifer_stardist_strict': _LEIFER_Z_SCALE,
           'leifer_stardist_paper': _LEIFER_Z_SCALE, 'samuel_185': 3.889,
           'samuel': 3.889, 'samuel_137': 3.889, 'samuel_184': 3.889, 'flavell': 1.0, 'flavell_2022031603': 1.0,
           'flavell_2022032402': 1.0, 'flavell_2022033001': 1.0, 'flavell_2022033002': 1.0}
# Volumes per second from paper Table 1.
VPS = {'zimmer_1123': 3.5, 'zimmer_1128': 3.5, 'zimmer_1210': 3.5, 'leifer_stardist_strict': 6.0,
       'leifer_stardist_paper': 6.0, 'samuel_185': 10.0,
       'samuel': 10.0, 'samuel_137': 10.0, 'samuel_184': 10.0, 'flavell': 1.7, 'flavell_2022031603': 1.7,
       'flavell_2022032402': 1.7, 'flavell_2022033001': 1.7, 'flavell_2022033002': 1.7}
TUNING = ['zimmer_1123', 'zimmer_1210', 'flavell_2022032402', 'flavell_2022033002', 'samuel_137', 'samuel_184']


# Segmentation that holds every detection of the recording (the objects the tracker sees). Default: the GT source
# itself (Zimmer projects; Flavell NWBs, evaluated with nwb_objects all; Samuel NWBs, whose segmentation holds only GT
# neurons). Both Leifer GT variants use the original StarDist detections. For Samuel 185, the project converted
# from its NWB already has the mask centroids in metadata, so detection_nn can use them without reading volumes.
DET_PATHS = dict(GT_PATHS, leifer_stardist_strict=f'{_LEIFER_SD}/project_config.yaml',
                 leifer_stardist_paper=f'{_LEIFER_SD}/project_config.yaml',
                 samuel_185=f'{_TRACKER}/samuel_185/185-005/project_config.yaml')
# GT files regenerated in place (2026-12-11 Leifer voxel-size fix): their size and mtime are part of the cache key.
GT_FILES = {'leifer_stardist_paper': f'{_LEIFER_SD}_papergt/3-tracking/manual_annotation/gt_sd_paper.h5',
            # the final tracks _load_project_gt reads from the _strictgt project
            'leifer_stardist_strict': f'{_LEIFER_SD}_strictgt/3-tracking/manual_annotation/gt_sd_strict.h5'}



def centroid_volume_index(series):
    """Volume indices of one NWB NeuronCentroids SpatialSeries (an h5py group), for both storage forms.

    Older exports store explicit timestamps that are volume indices. wbfm exports from fix/nwb-units-metadata on
    store rate + starting_time in seconds (volume i at i / rate) and no timestamps dataset.
    """
    if 'timestamps' in series:
        return series['timestamps'][:].astype(int)
    start = series['starting_time']
    rate = float(start.attrs['rate'])
    first = int(round(float(start[()]) * rate))
    return first + np.arange(series['data'].shape[0])

def _cache_key(lab):
    key = dict(z_scale=Z_SCALE[lab])
    if lab in GT_FILES:
        st = os.stat(GT_FILES[lab])
        key.update(gt=GT_FILES[lab], size=st.st_size, mtime_ns=st.st_mtime_ns)
    return json.dumps(key, sort_keys=True)


def _key_ok(lab, stored, key):
    # Caches written before keys existed are trusted only off Leifer: only Leifer's z scale and GT changed since.
    return stored == key if stored is not None else not lab.startswith('leifer')


def cache_is_current(lab, cache_dir):
    """True if both T1 caches of lab in cache_dir match the current z scale and GT file."""
    with open(os.path.join(cache_dir, f'detection_nn_{lab}.json')) as f:
        z = json.load(f).get('z_scale')
    with np.load(os.path.join(cache_dir, f'gt_positions_{lab}.npz'), allow_pickle=False) as d:
        stored = str(d['cache_key']) if 'cache_key' in d.files else None
    return _key_ok(lab, z, Z_SCALE[lab]) and _key_ok(lab, stored, _cache_key(lab))


def detection_nn(lab, cache_dir, every=10):
    """Median within-frame NN distance over ALL segmented detections (z-scaled), and mean detections per frame.

    The unit for deformation: the GT annotates a subset of neurons on Zimmer (61-131) and Leifer (79), so the
    GT-only NN distance is inflated there and would understate their deformation. Cached as json.
    """
    fn = os.path.join(cache_dir, f'detection_nn_{lab}.json')
    if os.path.exists(fn):
        out = json.load(open(fn))
        if _key_ok(lab, out.get('z_scale'), Z_SCALE[lab]):
            return out
    from scipy.spatial import cKDTree
    if lab == 'samuel_185':
        # The converted NWB project stores one zxy centroid per mask in each frame's table.
        # Reading the tables directly avoids opening either the images or the segmentation.
        project = os.path.dirname(DET_PATHS[lab])
        frames = pd.read_pickle(os.path.join(project, '1-segmentation/metadata.pickle'))
        n_frames = max(frames) + 1

        def centroids(t):
            points = np.asarray(frames[t]['centroids'].tolist(), dtype=float)
            return points.mean(-1) if points.ndim == 3 else points  # multi-channel centroids as in wbfm
    else:
        from wbfm.utils.projects.finished_project_data import ProjectData
        from barlow_track.utils.volume_data import get_centroids_for_volume
        p = ProjectData.load_final_project_data(DET_PATHS[lab], allow_hybrid_loading=True, verbose=0)
        n_frames = p.num_frames
        if p.segmentation_metadata is not None:
            centroids = lambda t: get_centroids_for_volume(p, t)[0]  # noqa: E731
        else:
            from skimage.measure import regionprops
            centroids = lambda t: [r.centroid for r in regionprops(np.asarray(p.raw_segmentation[t]))]  # noqa: E731
    d, counts = [], []
    for t in range(0, n_frames, every):
        zxy = np.asarray(centroids(t), dtype=float).reshape(-1, 3)
        zxy = zxy[np.isfinite(zxy).all(1)]
        counts.append(len(zxy))
        if len(zxy) < 3:
            continue
        zxy[:, 0] *= Z_SCALE[lab]
        d.append(cKDTree(zxy).query(zxy, 2)[0][:, 1])
    out = dict(nn_det=float(np.median(np.concatenate(d))), detections_per_frame=float(np.mean(counts)),
               source=DET_PATHS[lab], every=every, z_scale=Z_SCALE[lab])
    json.dump(out, open(fn, 'w'))
    return out


def load_positions(lab, cache_dir):
    """(pos (T, N, 3) z-scaled zxy, names, frame index (T,) int), cached as npz in cache_dir."""
    os.makedirs(cache_dir, exist_ok=True)
    fn = os.path.join(cache_dir, f'gt_positions_{lab}.npz')
    key = _cache_key(lab)  # before reading the GT: a file rewritten during the read leaves a stale key, not a bad cache
    if os.path.exists(fn):
        d = np.load(fn, allow_pickle=False)
        if _key_ok(lab, str(d['cache_key']) if 'cache_key' in d.files else None, key):
            return d['pos'], list(d['names']), d['index']
    if lab == 'samuel_185':
        # Same named xyz SpatialSeries that wbfm's load_per_neuron_position reads.
        # Opening only this NWB group avoids materializing the segmentation.
        import h5py
        with h5py.File(GT_PATHS[lab], 'r') as f:
            series = f['processing/CalciumActivity/NeuronCentroids']
            names = sorted(series)
            index = centroid_volume_index(series[names[0]])
            pos = np.stack([series[n]['data'][:] for n in names], axis=1)[..., [2, 0, 1]].astype(float)
    else:
        if lab == 'leifer_stardist_paper':
            df = pd.read_hdf(GT_FILES[lab])
        else:
            from barlow_track.scripts.eval_accuracy import _load_project_gt
            df = _load_project_gt(GT_PATHS[lab])
        names = [str(n) for n in df.columns.get_level_values(0).unique()]
        pos = np.stack([df.loc[:, [(n, c) for n in names]].to_numpy(dtype=float) for c in ('z', 'x', 'y')], -1)
        index = np.asarray(df.index, dtype=float).astype(int)
    pos[..., 0] *= Z_SCALE[lab]
    np.savez(fn, pos=pos, names=np.array(names), index=index, cache_key=np.array(key))
    return pos, names, index


def nn_distance(pos, every=10):
    """Median within-frame nearest-neighbour distance over every `every`-th frame."""
    out = []
    for t in range(0, len(pos), every):
        p = pos[t][np.isfinite(pos[t]).all(1)]
        if len(p) < 3:
            continue
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        out.append(d.min(1))
    return float(np.median(np.concatenate(out)))


def similarity_fit(a, b):
    """Residuals of b against the best similarity transform of a onto b (Umeyama), rotation angle (deg), scale."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / A.var(0).sum()
    res = b - (scale * A @ R.T + mb)
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return res, angle, scale


def track_accuracy(h5_path):
    """Per-neuron and per-frame accuracy of one saved track file, as calculate_accuracy computes them.

    Returns (correct, valid) boolean DataFrames (frames x GT neurons), indexed by int frame.
    """
    gt = pd.read_hdf(h5_path, 'gt')
    pr = pd.read_hdf(h5_path, 'pred_matched').reindex(index=gt.index, columns=gt.columns)
    valid = gt.notna()
    correct = valid & (gt == pr)
    idx = np.asarray(gt.index, dtype=float).astype(int)
    valid.index = idx
    correct.index = idx
    return correct, valid


def aligned(pos, names, index, valid):
    """Positions reindexed onto a track file's frames and neurons: (T', N', 3), plus the coverage check.

    coverage = fraction of the track file's GT-valid entries that have a finite position; should be ~1.
    """
    df_idx = {t: i for i, t in enumerate(index)}
    col = {n: j for j, n in enumerate(names)}
    rows = [df_idx.get(t, -1) for t in valid.index]
    cols = [col.get(str(n), -1) for n in valid.columns]
    out = np.full((len(rows), len(cols), 3), np.nan)
    for i, r in enumerate(rows):
        if r < 0:
            continue
        ok = [j for j, c in enumerate(cols) if c >= 0]
        out[i, ok] = pos[r, [cols[j] for j in ok]]
    fin = np.isfinite(out).all(-1)
    v = valid.to_numpy()
    coverage = float((fin & v).sum() / max(v.sum(), 1))
    return out, coverage
