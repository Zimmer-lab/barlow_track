"""Trace fidelity of trial 59 BarlowTrack and the paired five-template fDNC baseline.

Run as a module from the repository root. The default analysis writes tables and four whole figures.
Use --panels_dir docs/paper/panels/supp_trace_fidelity to render the six panels of the BarlowTrack
agreement figure directly from the completed CSVs in --out. Add --overlay-panels-root docs/paper/panels
to a full analysis to also render both sets of overlay panels from the selected traces.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd
import yaml
import zarr

from barlow_track.scripts.paper_scripts.revision import leifer_full_points as leifer
from barlow_track.scripts.paper_scripts.revision.gt_positions import ROUNDS, VPS

RECORDINGS = {
    'zimmer_1128': 'Zimmer · 1128, worm 1',
    # Paper Leifer GT (leifer_click_rules.py); same StarDist project and masks as leifer_stardist_strict.
    'leifer_stardist_paper': 'Leifer · NeRVE worm 1',
    'samuel': 'Samuel · 153',
    'flavell': 'Flavell · 2022-03-31-01 (GFP)',
}
SOURCE_TABLES = Path(__file__).with_name('trace_sources')
# Strict-label Leifer GT as the _strictgt project holds it (regenerated with the strict status npz)
LEIFER_STRICT_GT = leifer.SD.with_name(leifer.SD.name + '_strictgt') / '3-tracking/manual_annotation/gt_sd_strict.h5'
DEFAULT_ROUND = Path(ROUNDS) / 'round_shared_v1'
OVERVIEW_SECONDS = 120
DETAIL_SECONDS = 8
RANK_MARKERS = {'Median': 'o', '10th percentile': '^'}


def track_files(round_dir, recording):
    pattern = re.compile(rf'round_shared_v1_trial59(?:r(\d+))?_{recording}')
    files = {}
    for path in (round_dir / 'tracks_v2').glob('*.h5'):
        match = pattern.fullmatch(path.stem)
        if match:
            files[int(match.group(1) or 0)] = path
    if 0 not in files:
        raise FileNotFoundError(f'Missing original trial 59 for {recording}')
    return dict(sorted(files.items()))


def sources(record):
    cfg_path = Path(record['train_config']['project_path'])
    cfg = yaml.safe_load(cfg_path.read_text())
    root = cfg_path.parent
    sub = cfg['subfolder_configs']
    pre = yaml.safe_load((root / sub['preprocessing']).read_text())
    info = dict(background=float(pre['reset_background_per_pixel']), configuration=str(cfg_path))
    if record['source'] == 'nwb':
        suffix = 'Untracked' if record['nwb_objects'] == 'all' else ''
        info.update(nwb=record['gt'], masks=f'processing/CalciumActivity/CalciumSeriesSegmentation{suffix}/data',
                    images='acquisition/CalciumImageSeries/data')
    else:
        seg = yaml.safe_load((root / sub['segmentation']).read_text())
        info['masks'] = str(root / seg['output_masks'])
        for channel in ('green', 'red'):
            key = 'preprocessed_' + channel
            info[channel] = str(root / (cfg.get(key) or pre[key + '_fname']))
    return info


def integrate_frames(span, source):
    """Return area and both integrated channels indexed by (frame, positive mask label)."""
    rows = []
    with ExitStack() as stack:
        if 'nwb' in source:
            f = stack.enter_context(h5py.File(source['nwb'], 'r'))
            masks, images = f[source['masks']], f[source['images']]
        else:
            masks = zarr.open(source['masks'], mode='r')
            channels = [zarr.open(stack.enter_context(zarr.ZipStore(source[c], mode='r')), mode='r')
                        for c in ('red', 'green')]
        for t in span:
            mask = masks[t]
            if 'nwb' in source:
                red, green = (images[t, ..., i] for i in (0, 1))
            else:
                red, green = (z[t] for z in channels)
            if red.shape != mask.shape or green.shape != mask.shape:
                raise ValueError(f'Image/mask shape mismatch at {t}')
            pixels = np.flatnonzero(mask)
            labels = mask.ravel()[pixels].astype(np.intp)
            area = np.bincount(labels)
            ids = np.flatnonzero(area)
            green_sum = np.bincount(labels, green.ravel()[pixels])
            red_sum = np.bincount(labels, red.ravel()[pixels])
            rows.append(np.column_stack((np.full(len(ids), t), ids, area[ids], green_sum[ids], red_sum[ids])))
    return np.concatenate(rows)


def extract(source, frames, workers):
    spans = [frames[i:i+40] for i in range(0, len(frames), 40)]
    with ProcessPoolExecutor(workers) as pool:
        values = np.concatenate(list(pool.map(partial(integrate_frames, source=source), spans)))
    return pd.DataFrame(values.astype('int64'), columns=['frame', 'mask', 'area', 'green', 'red'])



def channel_correct(values):
    """wbfm's per-channel exponential division, including its failed-fit fallback."""
    from wbfm.utils.external.bleach_correction import detrend_exponential_lmfit
    finite = values[np.isfinite(values)]
    if len(finite) < 2 or np.ptp(finite) == 0:
        return values.copy(), 'insufficient' if len(finite) < 2 else 'constant'
    corrected, (_, _, fitted) = detrend_exponential_lmfit(pd.Series(values.copy()), restore_mean_value=True)
    return np.asarray(corrected), 'fitted' if fitted else 'fallback'


def make_trace(area, green, red, background):
    from wbfm.utils.visualization.filtering_traces import remove_outliers_using_std, filter_rolling_mean
    observed = np.isfinite(area) & (area > 0) & np.isfinite(green) & np.isfinite(red)
    with np.errstate(divide='ignore', invalid='ignore'):
        raw = np.divide(green, red, out=np.full_like(green, np.nan), where=observed & (red != 0))
    g, gfit = channel_correct(green - area * background)
    r, rfit = channel_correct(red - area * background)
    ratio = np.divide(g, r, out=np.full_like(g, np.nan), where=observed & np.isfinite(r) & (r != 0))
    valid = observed & np.isfinite(ratio)
    baseline = np.median(ratio[valid]) if valid.any() else np.nan
    processed = np.full_like(g, np.nan)
    flat = valid.any() and np.ptp(ratio[valid]) == 0
    if baseline != 0 and np.isfinite(baseline):
        scaled = pd.Series((ratio - baseline) / baseline)
        clean = remove_outliers_using_std(scaled, std_factor=5)
        smoothed = filter_rolling_mean(clean, window=3).to_numpy()
        # A rolling mean can create values at missing masks and rejected samples.
        keep = valid & np.isfinite(clean)
        processed[keep] = smoothed[keep]
    return dict(observed=observed, processed=processed, raw=raw, constant_ratio=flat, zero_baseline=baseline == 0,
                green_fit=gfit, red_fit=rfit)


def traces_for_track(objects, labels, background):
    ids = labels.to_numpy(dtype=float)
    if (np.isfinite(ids) & ((ids <= 0) | (ids != np.floor(ids)))).any():
        raise ValueError('Expected positive frame-local integer mask IDs')
    keys = pd.MultiIndex.from_arrays([np.repeat(labels.index, labels.shape[1]), ids.ravel()],
                                     names=['frame', 'mask'])
    values = objects.reindex(keys).to_numpy().reshape(*ids.shape, 3)
    if not np.array_equal(np.isfinite(ids), np.isfinite(values[:, :, 0])):
        raise ValueError('An assigned frame-local ID is absent from the segmentation')
    return {name: make_trace(*values[:, j].T, background) for j, name in enumerate(labels)}


def correlation(a, b, different, undefined_reason=None):
    from barlow_track.scripts.project_reanalysis.traces.compare_traces import _r
    shared = np.isfinite(a) & np.isfinite(b)
    n = int(shared.sum())
    if n < 10:
        status = undefined_reason or 'insufficient_overlap'
        r = np.nan
    elif np.ptp(a[shared]) == 0 or np.ptp(b[shared]) == 0:
        r, status = np.nan, 'constant'
    else:
        r, count = _r(a, b)
        if not np.isfinite(r) or count != n:
            raise ValueError('Nonfinite correlation for a varying trace')
        status = 'evaluable'
    return dict(r=r, n=n, n_different=int((different & shared).sum()), status=status)


def reference_snr(raw):
    """Single-volume noise estimate from successive observed samples of the raw ratio."""
    finite = np.isfinite(raw)
    adjacent = finite[1:] & finite[:-1]
    if adjacent.sum() < 10:
        return np.nan
    noise = 1.4826 * np.median(np.abs(np.diff(raw)[adjacent])) / np.sqrt(2)
    # Winsorize the amplitude estimate so one intensity spike cannot select a neuron.
    low, high = np.percentile(raw[finite], [5, 95])
    return np.std(np.clip(raw[finite], low, high)) / noise if noise > 0 else np.nan


def zimmer_identities(config):
    path = Path(config).parent / '3-tracking/manual_annotation/manual_annotation.xlsx'
    ids = pd.read_excel(path).set_index('Neuron ID')
    primary = ids.loc[(ids.Certainty >= 2) & ids.ID1.notna() & ids.ID2.isna(), 'ID1']
    return primary[~primary.duplicated(keep=False)].to_dict()


def samuel_identities(nwb, names):
    from scipy.spatial.distance import cdist
    published = pd.read_csv(SOURCE_TABLES / 'samuel_153_viewer_centroids.csv')
    with h5py.File(nwb, 'r') as f:
        group = f['processing/CalciumActivity/NeuronCentroids']
        xyz = np.array([group[name]['data'][4] for name in names])
    # The viewer's static annotation image corresponds to zero-based NWB frame 4.
    # Its coordinates are one-based XYZ voxel coordinates scaled by (3, 3, 8).
    distance = cdist((xyz + 1) * [3, 3, 8], published[['x','y','z']])
    i, j = np.where(distance < .001)
    if len(i) != 95 or len(np.unique(i)) != len(i) or len(np.unique(j)) != len(j):
        raise ValueError('Samuel viewer-to-NWB centroid match failed')
    return {names[a]: published.neuron_id[b] for a, b in zip(i,j)
            if not re.fullmatch(r'Q\d+', published.neuron_id[b])}


def behavior_intervals(recording, config, nframes):
    """Half-open spans on the volume time axis; never extend over a missing annotation."""
    if recording == 'zimmer_1128':
        cfg = yaml.safe_load(Path(config).read_text())
        folder = Path(cfg['red_bigtiff_fname']).parent.parent
        path, = folder.glob('*Ch0-BH/beh_annotation_manual_corrected_timeseries.csv')
        labels = pd.read_csv(path).set_index('Volume', verify_integrity=True)
        acquisition = yaml.safe_load((folder / 'config.yaml').read_text())
        stride = acquisition['num_z_planes'] + acquisition['num_flyback_planes_discarded']
        start = cfg['dataset_params']['bigtiff_start_volume']
        # wbfm WormFullVideoPosture.subsample_indices takes the middle exposure.
        indices = (start + np.arange(nframes)) * stride + stride // 2
        states = labels.loc[indices, 'Description']
        backward = states.eq('Rev').to_numpy()
    elif recording in ('leifer_stardist_paper', 'leifer_stardist_strict'):
        from scipy.io import loadmat
        root = Path(config).parents[4] / 'barlow_track_paper/leifer_data/Nguyen2017NeuronTracking/worm1'
        data = loadmat(root / 'hiResData.mat', squeeze_me=True, struct_as_record=False)['dataAll']
        ends = pd.Series(data.frameTime).groupby(data.stackIdx).last().loc[1:nframes]
        np.testing.assert_array_equal(ends.index, np.arange(1, nframes+1))
        end_ms = np.rint(1000*ends.to_numpy()).astype(int)
        heat = loadmat(root / 'outputFiles/heatData.mat', squeeze_me=True,
                       variable_names=['hasPointsTime', 'ethoTrack'])
        times = np.rint(1000*heat['hasPointsTime']).astype(int)
        # The first published time is the end of stack 3. Check EVERY timestamp
        # against the acquisition clock, including gaps, before applying any label.
        absolute = times + end_ms[2]
        indices = np.searchsorted(end_ms, absolute)
        np.testing.assert_array_equal(end_ms[indices], absolute)
        if not np.all(np.diff(indices) > 0):
            raise ValueError('Leifer behavior timestamps must identify distinct, ordered volumes')
        backward = np.zeros(nframes, dtype=bool)
        backward[indices] = heat['ethoTrack'] == -1
    elif recording == 'samuel':
        bouts = pd.read_csv(SOURCE_TABLES / 'samuel_153_ventral_contact.csv')
        # Susoy et al. report one-based inclusive volumes. No label for the final GT frame.
        return list(zip(bouts.first_volume - 1, bouts.last_volume))
    else:
        return []
    changes = np.diff(np.r_[0, backward, 0].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def checked_accuracy(gt, matched, rec):
    """Reproduce eval_accuracy's integer counts and its exact floating-point formula."""
    from barlow_track.utils.utils_ground_truth import calculate_accuracy
    stats = calculate_accuracy(gt, matched)
    actual = (stats['total_ground_truth'], stats['total_misses'], stats['total_mismatches'], stats['accuracy'])
    expected = (rec['total'], rec['misses'], rec['mismatches'], rec['accuracy'])
    if actual != expected:
        raise ValueError(f"{rec['tag']}: (total, misses, mismatches, accuracy) {actual} != {expected}")
    return stats['accuracy']


def leifer_reference():
    """Leifer paper-label reference (frames x GT neurons, StarDist mask IDs) from the current GT files.

    Not the 'gt' embedded in saved track files: those are not regenerated when the GT is (2026-12-11 voxel-size fix),
    so they go stale. gt_sd_paper.h5 and the fate table's Unique-mask clicks are both rewritten by the GT pipeline; they
    must agree cell for cell, so a half-regenerated GT fails here.
    """
    gt = pd.read_hdf(leifer.PAPER_GT).xs('raw_segmentation_id', axis=1, level=1).astype(float)
    gt.columns.name = None
    unique = leifer.kept_clicks()
    unique = unique[unique.fate == 'Unique mask'].set_index(['t', 'neuron'], verify_integrity=True)
    pd.testing.assert_series_equal(gt.stack().sort_index(), unique.sd_label.astype(float).sort_index(),
                                   check_names=False, check_exact=True)
    return gt


def leifer_strict_reference(gt):
    """Full strict Leifer GT (identity matching for the published score), from the current strict status npz.

    Replaces fdnc_dir/leifer_stardist_strict_scored_gt.h5: fdnc_track_and_score.py wrote that copy of the strict GT
    (identical to sd_strict_status.npz 'label' as of 2026-11-24) and it is not rewritten when the GT is regenerated.
    """
    strict = leifer_strict_gt()
    pd.testing.assert_index_equal(strict.columns, gt.columns)
    return strict


def leifer_strict_gt():
    """Full strict Leifer GT (frames x GT neurons, StarDist mask IDs) from the current strict status npz.

    Cross-checked cell for cell against the _strictgt project's gt_sd_strict.h5, which the GT pipeline rewrites from
    the same npz, so a half-regenerated strict GT fails here. Never the 'gt' embedded in saved track files.
    """
    names, _, label = leifer.score_leifer_methods().load_reference(leifer.SD, 'sd_strict')
    project = pd.read_hdf(LEIFER_STRICT_GT).xs('raw_segmentation_id', axis=1, level=1).astype(float)
    project.columns.name = None
    strict = pd.DataFrame(label.astype(float), index=project.index, columns=names)
    pd.testing.assert_frame_equal(strict, project, check_exact=True)
    return strict


def leifer_barlow_matched(path, gt, rec):
    """Re-match a saved Leifer track (pred_all) on the current reference with the record's gt_matching, as
    eval_accuracy did (gt_valid for the paper label, nandist for the strict label's v2 records).

    The file's own 'gt' and 'pred_matched', and the jsonl record, belong to the GT of the evaluation run and are stale
    after a GT regeneration. While the embedded GT still equals the current one, they are compared (this proves the
    re-match reproduces eval_accuracy); otherwise the accuracy is recomputed and cannot be checked against the record.
    """
    from barlow_track.utils.utils_ground_truth import calculate_accuracy
    col = 'raw_segmentation_id'
    pred = pd.read_hdf(path, 'pred_all')
    if not pred.index.equals(gt.index) or not pred.columns.is_unique:
        raise ValueError(f'Invalid track table in {path}')
    pred.columns = pd.MultiIndex.from_product([pred.columns, [col]])
    matched = match_fdnc(gt, pred, col, rec['gt_matching']).reindex_like(gt)
    if pd.read_hdf(path, 'gt').equals(gt):
        embedded = pd.read_hdf(path, 'pred_matched').reindex(columns=gt.columns)
        pd.testing.assert_frame_equal(matched, embedded, check_exact=True, check_names=False)
        return matched, checked_accuracy(gt, matched, rec)
    print(f'{path.name}: embedded GT is not the current Leifer reference; re-matched, record not checked', flush=True)
    return matched, calculate_accuracy(gt, matched)['accuracy']


def barlow_tracks(files, records, gt, source):
    for rep, path in files.items():
        rec = records[path.stem]
        if rec['labelprop'] != 'v2' or rec['cluster'] != 'labelprop' or sources(rec) != source:
            raise ValueError(f'Inconsistent evaluation inputs for {path}')
        if rec['lab'] == leifer.LABEL:
            if rec['gt_matching'] != 'gt_valid':
                raise ValueError(f'Expected gt_valid matching for {path}')
            matched, accuracy = leifer_barlow_matched(path, gt, rec)
            yield rep+1, path.stem, rec['train_config']['seed'], accuracy, matched
            continue
        pd.testing.assert_frame_equal(pd.read_hdf(path, 'gt'), gt, check_exact=True)
        matched = pd.read_hdf(path, 'pred_matched')
        if not matched.index.equals(gt.index) or not matched.columns.is_unique:
            raise ValueError(f'Invalid matched identity table in {path}')
        matched = matched.reindex(columns=gt.columns)
        accuracy = checked_accuracy(gt, matched, rec)
        yield rep+1, path.stem, rec['train_config']['seed'], accuracy, matched


def match_fdnc(ref, pred, col, rule):
    from barlow_track.utils.utils_ground_truth import match_columns_to_gt
    ref = ref.copy()
    ref.columns = pd.MultiIndex.from_product([ref.columns, [col]])
    matched = match_columns_to_gt(ref, pred, col, gt_matching=rule).xs(col, axis=1, level=1)
    return matched.drop(columns='unmatched_neuron', errors='ignore')


def paper_fdnc_track(gt, strict, pred, col, vote_h5):
    """Match the vote on the trace GT and independently reproduce the supplement's full-points score."""
    pd.testing.assert_index_equal(strict.index, gt.index)
    pd.testing.assert_index_equal(strict.columns, gt.columns)
    kept = leifer.kept_clicks()  # gt == its Unique-mask clicks, checked in leifer_reference()
    unique = kept[kept.fate == 'Unique mask']

    # Table 2 fixes identities on the full strict reference before applying the paper exclusions.
    # Count exact mask hits on the verified unique clicks. Off-mask and shared clicks stay in 'kept'.
    published_match = match_fdnc(strict, pred, col, 'gt_valid').reindex_like(gt)
    published_correct = int(gt.eq(published_match).sum().sum())
    scores = pd.read_csv(leifer.REPO / 'docs/paper/leifer_click_cohort_scores.csv')
    row = scores.set_index(['method', 'segmentation', 'cohort'], verify_integrity=True).loc[
        ('fDNC', 'StarDist', 'After 30% screen')]
    np.testing.assert_array_equal([published_correct, len(kept), len(unique)],
                                  [row.correct, row.kept, row.assignable], err_msg='fDNC published Leifer score')

    matched = match_fdnc(gt, pred, col, 'gt_valid').reindex_like(gt)
    correct = int(gt.eq(matched).sum().sum())
    # Independent reference: gt_valid on the original fDNC StarDist vote's mask-ID HDF5 (pred_all)
    # against the paper GT. The paired pickle above encodes the same vote in detection indices.
    # Until the 2026-12-11 GT regeneration this was the hardcoded 87,641 (of 104,235 unique-mask clicks; quoted
    # in docs/paper/trace_fidelity/caption.md); it is now recomputed on the current reference.
    independent = leifer.score_leifer_methods().match_native_tracks(str(vote_h5), gt.to_numpy(), gt.columns.to_numpy())
    np.testing.assert_equal(correct, int((independent == gt.to_numpy()).sum()),
                            err_msg='fDNC matched on the Leifer paper GT')
    return correct / len(unique), matched


def fdnc_track(directory, recording, baseline, gt, embedding):
    """Recover the benchmark's whole-recording identity assignment in frame-local mask IDs."""
    dataset = leifer.STRICT if recording == leifer.LABEL else recording
    rec = baseline['fdnc_record']
    if (not baseline['checks']['all_identical'] or rec['dataset'] != dataset
            or rec['variant'] != 'multi' or rec['gt_matching'] != 'nandist'):
        raise ValueError(f'Unexpected fDNC benchmark record for {recording}')
    # Leifer: the strict GT from the current status npz, not the fDNC run's copy (stale after a GT regeneration)
    scored = (leifer_strict_reference(gt) if recording == leifer.LABEL
              else pd.read_hdf(directory / (dataset + '_scored_gt.h5'), 'gt'))
    path = rec['reused_from'] or directory / (rec['tag'] + '_df.pickle')
    pred = pd.read_pickle(path).xs('raw_neuron_ind_in_list', axis=1, level=1)
    if not pred.index.equals(scored.index):
        raise ValueError(f'fDNC track and reference frames differ for {recording}')
    col = rec['match_col']
    if col == 'raw_segmentation_id':
        with np.load(embedding, allow_pickle=True) as archive:
            objects = pd.DataFrame(archive['lin_to_t_seg'].item().values(), columns=['frame','raw_ind','mask'])
        mapping = objects.set_index(['frame','raw_ind'], verify_integrity=True)['mask']
        keys = pd.MultiIndex.from_arrays([np.repeat(pred.index, pred.shape[1]), pred.to_numpy().ravel()])
        labels = mapping.reindex(keys).to_numpy().reshape(pred.shape)
        np.testing.assert_array_equal(np.isfinite(labels), pred.notna().to_numpy())
        pred = pd.DataFrame(labels, index=pred.index, columns=pred.columns)
    # Flavell and Samuel benchmark predictions already carry the NWB mask labels.
    pred.columns = pd.MultiIndex.from_product([pred.columns, [col]])
    if recording == leifer.LABEL:
        vote_h5 = Path(str(path).replace('_df.pickle', '_tracks.h5'))  # same vote, mask IDs (pred_all)
        if not vote_h5.exists():
            raise FileNotFoundError(vote_h5)
        accuracy, matched = paper_fdnc_track(gt, scored, pred, col, vote_h5)
    else:
        pd.testing.assert_frame_equal(scored.loc[gt.index], gt, check_index_type=False, check_exact=True)
        if scored.loc[scored.index.difference(gt.index)].notna().any().any():
            raise ValueError('Extra fDNC reference observations outside the compared recording')
        matched = match_fdnc(scored, pred, col, rec['gt_matching']).reindex_like(gt)
        accuracy = checked_accuracy(gt, matched, rec)
    return 1, rec['tag'], None, accuracy, matched


def analyze(recording, runs, gt, objects, source):
    lookup = objects.set_index(['frame', 'mask'], verify_integrity=True)[['area', 'green', 'red']]
    reference = traces_for_track(lookup, gt, source['background'])
    identities = {}
    if recording == 'zimmer_1128':
        identities = zimmer_identities(source['configuration'])
    elif recording == 'samuel':
        identities = samuel_identities(source['nwb'], gt.columns)
    snr = {name: reference_snr(trace['raw']) for name, trace in reference.items()}
    rows, examples = [], {}
    for rep, tag, seed, _, matched in runs:
        prediction = traces_for_track(lookup, matched, source['background'])
        for name, ref in reference.items():
            pred = prediction[name]
            shared = ref['observed'] & pred['observed']
            different = shared & gt[name].ne(matched[name]).to_numpy()
            same = shared & ~different
            np.testing.assert_array_equal(ref['raw'][same], pred['raw'][same],
                                          err_msg=f'{tag}, {name}: same-mask ratio differs')
            nref = int(ref['observed'].sum())
            n_correct = int(same.sum())
            row = dict(recording=recording, replicate=rep, track_tag=tag, training_seed=seed, neuron=name,
                       anatomical_id=identities.get(name), reference_snr=snr[name],
                       n_ref_assigned=gt[name].count(), n_pred_assigned=matched[name].count(),
                       n_ref=nref, n_pred=int(pred['observed'].sum()), n_shared=int(shared.sum()),
                       n_different_masks=int(different.sum()), n_correct_masks=n_correct,
                       mask_accuracy=n_correct/nref if nref else np.nan,
                       coverage=shared.sum()/nref if nref else np.nan)
            for signal in ('processed', 'raw'):
                undefined = None
                if signal == 'processed' and shared.sum() >= 10:
                    if ref['zero_baseline'] or pred['zero_baseline']:
                        undefined = 'zero_baseline'
                    if ref['constant_ratio'] or pred['constant_ratio']:
                        undefined = 'constant'
                result = correlation(ref[signal], pred[signal], different, undefined)
                row.update({signal+'_'+key: val for key, val in result.items()})
            for side, trace in [('ref', ref), ('pred', pred)]:
                for channel in ['green_fit', 'red_fit']:
                    row[side+'_'+channel] = trace[channel]
            rows.append(row)
        if rep == 1:
            first = pd.DataFrame(rows).dropna(subset=['raw_r']).sort_values(
                ['raw_r', 'neuron']).reset_index(drop=True)
            selected = {}
            for key, q in [('Median', .5), ('10th percentile', .1)]:
                dist = (first.raw_r - first.raw_r.quantile(q)).abs()
                ties = first.index[dist == dist.min()].to_numpy()
                nearest = ties[np.argmin(np.abs(ties - q*(len(first)-1)))]
                selected[key] = first.loc[nearest]
            ranked = first.sort_values(['reference_snr','neuron'], ascending=[False,True]).dropna(subset=['reference_snr'])
            ranked = ranked[~ranked.neuron.isin([r.neuron for r in selected.values()])]
            if recording == 'zimmer_1128':
                # One member per anatomical class shown in the manuscript's Fig. 4b/e/h.
                classes = ranked.anatomical_id.str.extract(r'^(AVA|BAG|RME|RID)[LRVD]?$', expand=False)
                ranked = ranked.assign(cell_class=classes).dropna(subset=['cell_class']).drop_duplicates('cell_class')
                ranked = ranked.head(3)
            elif recording == 'samuel':
                ranked = ranked.dropna(subset=['anatomical_id']).head(2)
            elif recording == 'flavell':
                ranked = ranked.iloc[:0]
            else:
                ranked = ranked.head(2)
            for i, (_, row) in enumerate(ranked.iterrows(), 1):
                selected[f'High SNR {i}'] = row
            for key, row in selected.items():
                name = row.neuron
                examples[key] = (row, reference[name]['raw'], prediction[name]['raw'],
                                 gt[name].ne(matched[name]).to_numpy())
        print(f'Analyzed {tag}', flush=True)
    result = pd.DataFrame(rows)
    result['example'] = ''
    for key, (row, *_) in examples.items():
        result.loc[(result.replicate == 1) & (result.neuron == row.neuron), 'example'] = key
    return result, examples


def summarize(df):
    rows = []
    for (recording, rep, tag), group in df.groupby(['recording', 'replicate', 'track_tag'], sort=False):
        row = dict(recording=recording, replicate=rep, track_tag=tag, training_seed=group.training_seed.iloc[0],
                   n_reference_ids=len(group),
                   mask_accuracy=group.n_correct_masks.sum() / group.n_ref.sum(),
                   coverage_median=group.coverage.median(), coverage_q25=group.coverage.quantile(.25),
                   coverage_q75=group.coverage.quantile(.75), coverage_pooled=group.n_shared.sum()/group.n_ref.sum())
        for signal in ('processed', 'raw'):
            r = group[signal+'_r'].dropna()
            status = group[signal+'_status']
            metrics = dict(median=r.median(), q25=r.quantile(.25), q75=r.quantile(.75),
                           n_below_0_9=(r < .9).sum(), n_evaluable=len(r),
                           n_constant=(status == 'constant').sum(), n_zero_baseline=(status == 'zero_baseline').sum(),
                           n_insufficient_overlap=(status == 'insufficient_overlap').sum())
            if len(r) + sum(metrics['n_'+k] for k in ['constant','zero_baseline','insufficient_overlap']) != len(group):
                raise ValueError('Incomplete exclusion accounting')
            row.update({signal+'_'+k: v for k, v in metrics.items()})
        rows.append(row)
    return pd.DataFrame(rows)



def disagreement_window(ref, pred, different, time):
    shared = (time <= OVERVIEW_SECONDS) & np.isfinite(ref) & np.isfinite(pred)
    if not shared.any():
        raise ValueError('No observed pair in the displayed interval for the detail example')
    candidates = shared & different
    if not candidates.any():
        candidates = shared
    peak = time[np.argmax(np.where(candidates, np.abs(ref - pred), -np.inf))]
    start = int(np.clip(round(peak - DETAIL_SECONDS / 2), 0, OVERVIEW_SECONDS - DETAIL_SECONDS))
    return start, start + DETAIL_SECONDS


def agreement_rank_floor(tables):
    """Keep the original common range for the BarlowTrack and fDNC rank plots."""
    return np.floor(min(d.loc[d.replicate == 1, 'raw_r'].min() for d in tables) * 5) / 5


def draw_rank(ax, recording_rows, landmarks, rank_floor, ink, threshold_color, show_ylabel):
    neurons = recording_rows.dropna(subset=['raw_r']).sort_values(['raw_r', 'neuron']).reset_index(drop=True)
    ranks = np.linspace(0, 100, len(neurons))
    ax.axhline(.9, color=threshold_color, lw=.7, ls=(0, (2, 3)), zorder=0)
    ax.plot(ranks, neurons.raw_r, lw=.8, color=ink, marker='.', markersize=2)
    for key, marker in RANK_MARKERS.items():
        k = neurons.index[neurons.neuron == landmarks[key]].item()
        ax.plot(ranks[k], neurons.raw_r[k], marker=marker, markersize=5.8, color=ink,
                markerfacecolor=ink if marker == 'o' else 'white', clip_on=False)
    ax.set(xlim=(-2, 102), ylim=(rank_floor-.025, 1.035), xticks=[0, 50, 100])
    if show_ylabel:
        ax.set_ylabel('Pearson r')
    else:
        ax.tick_params(labelleft=False)
    ax.spines['left'].set_visible(show_ylabel)


def rank_legend_handles(ink):
    from matplotlib.lines import Line2D

    return [Line2D([], [], marker=m, ls='', color=ink, markerfacecolor=ink if m == 'o' else 'white', label=key)
            for key, m in RANK_MARKERS.items()]


def draw_replicate_medians(ax, group, i, ink, marker_size=4.1, edge_width=.85):
    offsets = np.linspace(-.29, .29, len(group))
    for k, (med, offset) in enumerate(zip(group.raw_median, offsets)):
        ax.plot(med, i+offset, marker='o', ms=marker_size, color=ink, mew=edge_width,
                markerfacecolor=ink if k == 0 else 'white', zorder=3)


def format_summary_axis(ax, short, xlabel, grid_color):
    from matplotlib.ticker import MaxNLocator

    ax.set(yticks=range(4), yticklabels=short, ylim=(3.6, -.6), xlabel=xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    ax.grid(axis='x', color=grid_color, lw=.6)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)


def draw_agreement_table(table, first_summary, ink, fontsize, note_size):
    table.axis('off')
    xs = [0, .23, .41, .63, .81, .99]
    headers = ['Lab', 'Median r', 'Q1–Q3', 'r < 0.9 / N', 'Coverage', 'Excl.']
    for k, (x, label) in enumerate(zip(xs, headers)):
        table.text(x, .89, label, fontsize=fontsize, ha='left' if k == 0 else 'right', weight='bold')
    table.axhline(.825, color=ink, lw=.7)
    for i, (name, title) in enumerate(RECORDINGS.items()):
        s = first_summary.loc[name]
        cells = [title.split(' ·')[0], f'{s.raw_median:.3f}', f'{s.raw_q25:.3f}–{s.raw_q75:.3f}',
                 f'{s.raw_n_below_0_9} / {s.raw_n_evaluable}', f'{100*s.coverage_median:.1f}%',
                 f'{s.raw_n_constant}/{s.raw_n_insufficient_overlap}']
        y = .68 - i*.19
        for k, (x, value) in enumerate(zip(xs, cells)):
            table.text(x, y, value, fontsize=fontsize, ha='left' if k == 0 else 'right')
    table.text(0, -.11, 'Coverage = median across neurons.  Excl. = constant / overlap < 10.', fontsize=note_size)


REFERENCE_COLOR, PREDICTION_COLOR = '#285a78', '#b74b22'
BACKWARD_COLOR, CONTACT_COLOR, ZOOM_COLOR = '#dedede', '#cce6db', '#7853a2'


def overlay_styles(reference_width=1.35, prediction_width=.85):
    return [dict(color=REFERENCE_COLOR, lw=reference_width),
            dict(color=PREDICTION_COLOR, lw=prediction_width, ls=(0, (3.0, 2.1)))]


def overlay_legend(method, styles):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], **style) for style in styles]
    handles += [Patch(fc=c, ec='none') for c in (BACKWARD_COLOR, CONTACT_COLOR)]
    return handles, ['Reference', method, 'Backward crawling (Zimmer, Leifer)', 'Ventral contact (Samuel)']


def draw_overlay_rows(fig, grid, recording, rows, behavior, window, styles):
    """Draw the same samples, gaps, behavior spans and detail bounds in either layout."""
    from matplotlib.ticker import FixedLocator, MaxNLocator
    rate = VPS[recording]
    t = np.arange(len(rows['10th percentile'][1])) / rate
    if t[-1] < OVERVIEW_SECONDS:
        raise ValueError(f'{recording} ends before the common display interval')
    order = [key for key in rows if key.startswith('High SNR')] + ['Median', '10th percentile']
    for k, key in enumerate(order):
        row, ref, pred, _ = rows[key]
        axes = []
        last = k == len(rows) - 1
        for j, (xmin, xmax) in enumerate([(0, OVERVIEW_SECONDS), window]):
            # One adjacent sample at each boundary preserves segments crossing the edge.
            view = slice(max(0, np.searchsorted(t, xmin) - 1), np.searchsorted(t, xmax, side='right') + 1)
            ax = fig.add_subplot(grid[k, j])
            axes.append(ax)
            xv = t[view]
            for start, end in behavior:
                left, right = (start - .5) / rate, (end - .5) / rate
                if right >= xv[0] and left <= xv[-1]:
                    ax.axvspan(left, right, color=CONTACT_COLOR if recording == 'samuel' else BACKWARD_COLOR,
                               lw=0, zorder=-2)
            for y, style in zip([ref, pred], styles):
                v = y[view]
                ax.plot(xv, v, **style)
                finite = np.isfinite(v)
                isolated = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
                ax.plot(xv[isolated], v[isolated], '.', ms=2, color=style['color'])
            ax.set_xlim(xmin, xmax)
            ax.margins(y=.12)
            if j == 0:
                ax.axvspan(*window, facecolor=ZOOM_COLOR, alpha=.14, lw=0, zorder=-1)
                for bound in window:
                    ax.axvline(bound, color=ZOOM_COLOR, lw=.95)
                if k == 0 or last:
                    edge = 1 if k == 0 else 0
                    ax.plot(window, [edge, edge], transform=ax.get_xaxis_transform(),
                            color=ZOOM_COLOR, lw=1.4, clip_on=False)
            lo, hi = ax.get_ylim()
            ticks = MaxNLocator(nbins=3, steps=[1, 2, 5, 10]).tick_values(lo, hi)
            inside = ticks[(ticks > lo + .04 * (hi - lo)) & (ticks < hi - .04 * (hi - lo))]
            if len(inside) >= 2:
                inside = inside[[0, -1]]
            ax.yaxis.set_major_locator(FixedLocator(inside))
            ax.tick_params(axis='y', pad=2, length=2)
            ax.tick_params(axis='x', bottom=last, labelbottom=last, pad=2)
            ax.spines['bottom'].set_visible(last)
            ax.set_xticks([0, 30, 60, 90, 120] if j == 0 else [xmin, (xmin + xmax) // 2, xmax])

        identity = f'{row.anatomical_id}  ·  {row.neuron}' if pd.notna(row.anatomical_id) else str(row.neuron)
        selection = {'Median': 'median', '10th percentile': '10th pct.'}.get(key)
        if selection:
            identity += f'  ({selection})'
        values = (f'{row.raw_r:.3f}', f'{100*row.mask_accuracy:.1f}%', f'{100*row.coverage:.1f}%')
        yield identity, values, axes[0], axes[1]


def plot_figures(method, df, summary, examples, behavior, out, windows, rank_floor, bt_first):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'svg.fonttype': 'none',
                         'svg.hashsalt': 'barlowtrack-trace-fidelity', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.linewidth': .65, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'axes.edgecolor': '#555e64', 'text.color': '#17252c', 'axes.labelcolor': '#17252c'})
    ink = '#244451'
    names = list(RECORDINGS)
    short = [RECORDINGS[n].split(' ·')[0] for n in names]

    def save(fig, key):
        fig.savefig(out / (key + '.svg'), metadata={'Date': None})
        fig.savefig(out / (key + '.png'), dpi=240)
        plt.close(fig)

    def panel_heading(fig, letter, title, x, y, gap=.03):
        fig.text(x, y, letter, fontsize=14, weight='bold', va='baseline')
        fig.text(x+gap, y, title, fontsize=10, weight='bold', va='baseline')

    is_barlow = method == 'BarlowTrack'
    basename = 'figure_' + method.lower()
    fig = plt.figure(figsize=(9.6, 10.6))
    fig.text(.025, .973, f'{method} fluorescence traces against reference tracks', fontsize=13, weight='bold', va='top')
    styles = overlay_styles()
    fig.legend(*overlay_legend(method, styles),
               loc='upper left', bbox_to_anchor=(.018,.954), ncol=4, frameon=False,
               handlelength=2.6, columnspacing=2)
    blocks = fig.add_gridspec(len(names), 1, left=.248, right=.982, top=.888, bottom=.051,
                               hspace=.46, height_ratios=[len(examples[name]) for name in names])
    for i, name in enumerate(names):
        rows = examples[name]
        grid = blocks[i].subgridspec(len(rows), 2, width_ratios=[3.6, 1], hspace=.05, wspace=.16)
        traces = draw_overlay_rows(fig, grid, name, rows, behavior[name], windows[name], styles)
        for k, (identity, values, overview, detail) in enumerate(traces):
            for ax in (overview, detail):
                ax.tick_params(axis='y', labelsize=6.5)
                ax.spines['left'].set_color('#bac2c6')
            box = overview.get_position()
            if k == 0:
                panel_heading(fig, 'abcd'[i], RECORDINGS[name], .025, box.y1+.009)
                xmin, xmax = windows[name]
                fig.text(detail.get_position().x0, box.y1+.009, f'Detail   {xmin}–{xmax} s',
                         fontsize=8.5, color=ZOOM_COLOR, weight='bold')
            yc = (box.y1 + box.y0)/2
            fig.text(.025, yc+.009, identity, fontsize=8.2, weight='bold', va='center')
            for x, value in zip((.025, .099, .169), values):
                fig.text(x, yc-.007, value, fontsize=7.6, va='center')
    fig.text(.612,.012,'Elapsed time (s)', ha='center', fontsize=9)
    for x, label in zip((.025, .099, .169), ('Pearson r', 'Accuracy', 'Coverage')):
        fig.text(x, .916, label, weight='bold', fontsize=8, color=ink)
    fig.text(.248, .916, 'Raw green/red ratio   ·   first 120 s', weight='bold', fontsize=8.5, color=ink)
    save(fig, basename + '_overlays')

    fig = plt.figure(figsize=(9.4, 5.3))
    fig.text(.025, .973, f'{method} raw-ratio agreement across neurons', fontsize=13, weight='bold', va='top')
    first = df[df.replicate == 1]
    first_summary = summary[summary.replicate == 1].set_index('recording')
    grid = fig.add_gridspec(1, 4, left=.075, right=.984, bottom=.565, top=.822, wspace=.18)
    for j, name in enumerate(names):
        ax = fig.add_subplot(grid[0,j])
        landmarks = {key: examples[name][key][0].neuron for key in RANK_MARKERS}
        draw_rank(ax, first[first.recording == name], landmarks, rank_floor, ink, '#777', j == 0)
        box = ax.get_position()
        panel_heading(fig, 'abcd'[j], short[j]+(' (GFP)' if name=='flavell' else ''), box.x0, box.y1+.02)
    fig.text(.526,.476,'Neuron percentile within full recording' + (' · first replicate' if is_barlow else ''), ha='center', fontsize=9)
    fig.legend(handles=rank_legend_handles(ink), loc='upper right',
               bbox_to_anchor=(.994,.93), ncol=2, frameon=False, handlelength=1)
    ax = fig.add_axes([.108, .102 if is_barlow else .145, .273, .263 if is_barlow else .22])
    panel_heading(fig, 'e', 'Median of each replicate' if is_barlow else 'Correct mask assignments', .027, .391)
    for i,name in enumerate(names):
        group = summary[summary.recording == name].sort_values('replicate')
        if is_barlow:
            draw_replicate_medians(ax, group, i, ink)
        else:
            values = [100*group.mask_accuracy.item(), 100*bt_first.loc[name, 'mask_accuracy']]
            ax.plot(values,[i,i], color='#aab6bc', lw=1)
            ax.plot(values[0], i, 'o', color=PREDICTION_COLOR, ms=4, label='fDNC' if i==0 else None)
            ax.plot(values[1], i, 'o', color=ink, mfc='white', ms=4, label='BarlowTrack' if i==0 else None)
    if not is_barlow:
        fig.legend(*ax.get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(.108, .004),
                   ncol=2, frameon=False, fontsize=7.5, handlelength=1, borderaxespad=0)
    format_summary_axis(ax, short, 'Median Pearson r' if is_barlow else 'Observed reference frames correct (%)',
                        '#dce2e5')

    table = fig.add_axes([.437,.087,.548,.277])
    panel_heading(fig, 'f', 'First replicate' if is_barlow else 'Five-template vote', .437, .391)
    draw_agreement_table(table, first_summary, ink, fontsize=8, note_size=7.4)
    save(fig, basename + '_agreement')


def overlay_panels(method, examples, behavior, windows, panels_root):
    """Write one final-size panel per recording, using the full analysis's selected rows and windows."""
    from matplotlib import rc_context
    from barlow_track.scripts.paper_scripts.revision import panel_style as ps
    directory = panels_root / f'supp_trace_overlays_{method.lower()}'
    width = ps.WIDTH_MM['full']
    columns = (1, 15, 29)
    styles = overlay_styles(1.0, .7)
    # Keep panel_style local so the following method's whole figures retain their original style.
    with rc_context():
        for letter, (name, title) in zip('abcd', RECORDINGS.items()):
            rows = examples[name]
            height = 15 + 11 * len(rows)
            fig = ps.panel_figure(width, height)
            fig.text(4.5 / width, 1 - 2.7 / height, title, weight='bold')
            if letter == 'a':
                fig.legend(*overlay_legend(method, styles), loc='upper right', bbox_to_anchor=(.995, 1 - .9 / height),
                           borderaxespad=0, borderpad=0, ncol=4, frameon=False, handlelength=2,
                           handletextpad=.45, columnspacing=1.1, fontsize=ps.FONT)
            for x, label in zip(columns, ('Pearson r', 'Accuracy', 'Coverage')):
                fig.text(x / width, 1 - 8 / height, label, weight='bold')
            # GridSpec expresses the 10 mm gutter as a fraction of the mean axis width (56.5 mm).
            grid = fig.add_gridspec(len(rows), 2, left=48 / width, right=171 / width, top=1 - 10 / height,
                                    bottom=5 / height, width_ratios=[83, 30], wspace=10 / 56.5, hspace=.15)
            traces = draw_overlay_rows(fig, grid, name, rows, behavior[name], windows[name], styles)
            for k, (identity, values, overview, detail) in enumerate(traces):
                box = overview.get_position()
                if k == 0:
                    fig.text(box.x0, 1 - 8 / height, 'Raw green/red ratio  ·  elapsed time 0–120 s', weight='bold')
                    start, end = windows[name]
                    fig.text(detail.get_position().x0, 1 - 8 / height, f'Detail  {start}–{end} s',
                             weight='bold', color=ZOOM_COLOR)
                center = (box.y0 + box.y1) / 2
                fig.text(columns[0] / width, center + 1.7 / height, identity, weight='bold', va='center')
                for x, value in zip(columns, values):
                    fig.text(x / width, center - 1.7 / height, value, va='center')
            ps.save_panel(fig, directory, f'{letter}_overlays_{name}', tight=False)


def agreement_panels(tables_dir, panels_dir):
    """Render the BarlowTrack agreement panels from the original analysis outputs."""
    from barlow_track.scripts.paper_scripts.revision import panel_style as ps

    # Round-trip the saved correlations exactly, including ties at the top of the rank plots.
    neurons = pd.read_csv(tables_dir / 'per_neuron.csv', float_precision='round_trip')
    fdnc = pd.read_csv(tables_dir / 'fdnc_per_neuron.csv', usecols=['replicate', 'raw_r'],
                       float_precision='round_trip')
    summary = pd.read_csv(tables_dir / 'per_replicate.csv', float_precision='round_trip')
    rank_floor = agreement_rank_floor([neurons, fdnc])
    first = neurons[neurons.replicate == 1]

    def panel(width, height, title):
        fig = ps.panel_figure(width, height)
        # Leave the top-left 4 mm clear for the assembler's letter.
        fig.text(4.5 / width, 1 - 2.7 / height, title, weight='bold')
        return fig

    for letter, (name, title) in zip('abcd', RECORDINGS.items()):
        # The first panel has an extra 8 mm for its labelled y-axis. The four plots have equal sizes.
        width = 48 if letter == 'a' else 40
        fig = panel(width, 46, title)
        ax = fig.add_axes([(width - 36) / width, 9.5 / 46, 33.5 / width, 30 / 46])
        rows = first[first.recording == name]
        landmarks = rows.dropna(subset=['example']).set_index('example').neuron
        draw_rank(ax, rows, landmarks, rank_floor, ps.INK, ps.INK2, letter == 'a')
        ax.set_xlabel('Neuron percentile')
        if letter == 'a':
            ax.legend(handles=rank_legend_handles(ps.INK), loc='lower right', frameon=False, handlelength=1)
        ps.save_panel(fig, panels_dir, f'{letter}_rank_{name}', tight=False)

    fig = panel(64, 54, 'Median of each training replicate')
    ax = fig.add_axes([12 / 64, 9.5 / 54, 49.5 / 64, 39.5 / 54])
    for i, name in enumerate(RECORDINGS):
        group = summary[summary.recording == name].sort_values('replicate')
        draw_replicate_medians(ax, group, i, ps.INK, marker_size=2.8, edge_width=.6)
    format_summary_axis(ax, [title.split(' ·')[0] for title in RECORDINGS.values()], 'Median Pearson r', ps.GRID)
    ps.save_panel(fig, panels_dir, 'e_replicate_medians', tight=False)

    fig = panel(108, 54, 'First training replicate')
    table = fig.add_axes([1 / 108, 10 / 54, 106 / 108, 37 / 54])
    draw_agreement_table(table, summary[summary.replicate == 1].set_index('recording'), ps.INK,
                         fontsize=ps.FONT, note_size=ps.FONT)
    ps.save_panel(fig, panels_dir, 'f_first_replicate', tight=False)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-dir', type=Path, default=DEFAULT_ROUND)
    parser.add_argument('--fdnc-dir', type=Path, default=Path('/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/fdnc_local_runs/r1m2_trial59'))
    parser.add_argument('--out', type=Path, default=Path('docs/paper/trace_fidelity'),
                        help='Analysis output directory. With --panels_dir, read the completed CSVs from here.')
    parser.add_argument('--cache', type=Path, help='Optional reusable directory for per-mask intensities')
    parser.add_argument('--workers', type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extract-only', action='store_true')
    mode.add_argument('--check-gt', action='store_true',
                      help='Verify both trackers on all four references without opening images or fluorescence caches.')
    mode.add_argument('--panels_dir', type=Path, metavar='DIR',
                      help='Only render BarlowTrack agreement panels from the saved tables into DIR.')
    mode.add_argument('--overlay-panels-root', type=Path, metavar='DIR',
                      help='During the full analysis, also write both overlay panel sets under DIR.')
    return parser.parse_args()


def main():
    args = arguments()
    if args.panels_dir is not None:
        agreement_panels(args.out, args.panels_dir)
        return
    with (args.round_dir / 'exp_results_v2.jsonl').open() as fh:
        records = {rec['tag']: rec for rec in map(json.loads, fh)}
    if args.extract_only and not args.cache:
        raise ValueError('--extract-only requires --cache')
    if args.cache and not args.check_gt:
        args.cache.mkdir(parents=True, exist_ok=True)
    methods = ('BarlowTrack', 'fDNC')
    results = {m: [] for m in methods}
    all_examples = {m: {} for m in methods}
    behavior, windows = {}, {}
    if not args.extract_only:
        paired = json.loads((args.fdnc_dir / 'paired_table_details.json').read_text())['recordings']
        paired[leifer.LABEL] = paired[leifer.STRICT]  # Same detections and vote, different scoring reference.
    if args.check_gt:
        print('recording\tassigned\tBT1\tBT2\tBT3\tBT4\tBT5\tfDNC', flush=True)
    for recording in RECORDINGS:
        files = track_files(args.round_dir, recording)
        if args.check_gt and set(files) != set(range(5)):
            raise ValueError(f'{recording}: expected five trial 59 replicates, got {sorted(files)}')
        rec = records[files[0].stem]
        source = sources(rec)
        # Leifer: the current GT files, never the (possibly stale) GT embedded in the track files
        gt = leifer_reference() if recording == leifer.LABEL else pd.read_hdf(files[0], 'gt')
        frames = gt.index.to_numpy(dtype='int64')
        np.testing.assert_array_equal(gt.index, np.arange(len(gt)))
        if not args.extract_only:
            runs = {'BarlowTrack': list(barlow_tracks(files, records, gt, source)),
                    'fDNC': [fdnc_track(args.fdnc_dir, recording, paired[recording], gt, rec['emb_path'])]}
            if args.check_gt:
                accuracies = [f'{run[3]:.9f}' for method in methods for run in runs[method]]
                print(recording, gt.count().sum(), *accuracies, sep='\t', flush=True)
                continue
        cache = args.cache / (recording + '.h5') if args.cache else None
        if cache and cache.exists():
            with pd.HDFStore(cache, 'r') as store:
                if json.loads(store.get_storer('objects').attrs.source) != source:
                    raise ValueError(f'Stale cache {cache}')
                objects = store['objects']
        else:
            print('Extracting', recording, len(frames), 'volumes', flush=True)
            objects = extract(source, frames, args.workers)
            if cache:
                tmp = cache.with_suffix('.tmp')
                with pd.HDFStore(tmp, 'w', complevel=1) as store:
                    store.put('objects', objects)
                    store.get_storer('objects').attrs.source = json.dumps(source)
                tmp.replace(cache)
        print(recording, len(objects), 'frame-local masks', flush=True)
        if not args.extract_only:
            behavior[recording] = behavior_intervals(recording, source['configuration'], len(gt))
            for method in methods:
                result, examples = analyze(recording, runs[method], gt, objects, source)
                results[method].append(result)
                all_examples[method][recording] = examples
            _, ref, pred, different = all_examples['BarlowTrack'][recording]['10th percentile']
            windows[recording] = disagreement_window(ref, pred, different, frames / VPS[recording])
    if args.extract_only or args.check_gt:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    data = {m: pd.concat(results[m], ignore_index=True) for m in methods}
    summaries = {m: summarize(data[m]) for m in methods}
    rank_floor = agreement_rank_floor(data.values())
    bt_first = summaries['BarlowTrack'].query('replicate == 1').set_index('recording')
    for method in methods:
        prefix = '' if method == 'BarlowTrack' else 'fdnc_'
        data[method].to_csv(args.out / (prefix + 'per_neuron.csv'), index=False)
        summaries[method].to_csv(args.out / (prefix + 'per_replicate.csv'), index=False)
        plot_figures(method, data[method], summaries[method], all_examples[method],
                     behavior, args.out, windows, rank_floor, bt_first)
        if args.overlay_panels_root is not None:
            overlay_panels(method, all_examples[method], behavior, windows, args.overlay_panels_root)


if __name__ == '__main__':
    main()
