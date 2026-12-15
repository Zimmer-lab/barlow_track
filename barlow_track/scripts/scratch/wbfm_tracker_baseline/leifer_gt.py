"""Live Leifer paper GT and full-points scoring for both wbfm trackers."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LABEL = 'leifer_stardist_paper'


def current_path(path):
    """Refuse old voxel-size backups, including symlinks to them."""
    path = Path(path)
    if '.xy0p3226' in str(path) or '.xy0p3226' in str(path.resolve()):
        raise ValueError(f'Refusing Leifer GT backup: {path}')
    return path


def inputs():
    from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
    spec = DATASETS[LABEL]
    root = current_path(spec['gt'])
    cfg = current_path(root / '3-tracking/tracking_config.yaml')
    with cfg.open() as f:
        rel = yaml.safe_load(f)['final_3d_tracks_df']
    table = current_path(root / rel)
    if table.resolve() != current_path(root / '3-tracking/manual_annotation/gt_sd_paper.h5').resolve():
        raise ValueError(f'{cfg}: expected the current gt_sd_paper.h5, got {rel}')
    variants = Path(spec['project']) / '3-tracking/manual_annotation/variants'
    return table, current_path(variants / 'sd_paper_status.npz'), current_path(variants / 'sd_strict_status.npz')


def fingerprints():
    """The benchmark's gt_sha plus both status files, which also determine full points."""
    from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
    from barlow_track.utils.utils_ground_truth import gt_fingerprint
    table, paper, strict = inputs()
    spec = DATASETS[LABEL]
    sha = gt_fingerprint(spec['gt']) if spec.get('fingerprint_gt') else None
    if not sha:
        raise FileNotFoundError(f'Cannot fingerprint the current Leifer GT at {table}')
    return dict(gt_sha=sha, status_sha=hashlib.sha1(paper.read_bytes() + strict.read_bytes()).hexdigest())


def _status(path, gt):
    with np.load(path, allow_pickle=True) as f:
        labels, status = f['label'], f['status']
        codes = json.loads(str(f['codes']))
        if (labels.shape != gt.shape or status.shape != gt.shape
                or not np.array_equal(f['names'].astype(str), gt.columns)
                or not np.array_equal(np.isfinite(labels), status == codes['assigned'])):
            raise ValueError(f'{path}: inconsistent Leifer names, shape or assigned masks')
    return labels, status, codes


def full_points(predictions, gt):
    """Assign identities on strict GT, then count unique paper-mask hits over all kept clicks."""
    from barlow_track.scripts.paper_scripts.revision.leifer_full_points import score_leifer_methods
    table, paper, strict = inputs()
    labels, status, codes = _status(paper, gt)
    if (not np.array_equal(gt.index, np.arange(len(gt)))
            or not np.array_equal(gt.to_numpy(), labels, equal_nan=True)):
        raise ValueError(f'{table} and {paper} disagree on the paper mask matrix')
    ref, raw, base = _status(strict, gt)
    both = np.isfinite(ref) & np.isfinite(labels)
    # Corrupted volumes take precedence over coincident clicks in the paper status.
    valid = status != codes['excluded_corrupted_volume']
    if (not np.array_equal(status == codes['no_click'], raw == base['no_click'])
            or not np.array_equal(status[valid] == codes['excluded_coincident'],
                                  raw[valid] == base['excluded_coincident'])
            or not np.array_equal(ref[both], labels[both])):
        raise ValueError(f'{paper} and {strict} disagree on clicks or mask assignments')
    kept = np.isin(status, [codes['assigned'], codes['excluded_merge'], codes['missed_no_mask']])
    matched = score_leifer_methods().match_native_tracks(predictions, ref, gt.columns)
    correct = int(np.count_nonzero(np.isfinite(labels) & (matched == labels)))
    count = int(kept.sum())
    return dict(full_points=100 * correct / count, full_points_correct=correct, full_points_kept=count,
                full_points_paper_status=str(paper), full_points_strict_status=str(strict))
