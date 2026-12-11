"""Experiment: untrained image-only vs position-fusion tracking accuracy.

Compares, with IDENTICAL backbone weights (paper untrained checkpoints):
  A) image-only backbone embeddings (paper baseline)
  B) backbone + random KeypointEncoder position fusion (new)

Pipeline per dataset: batched embed all frames -> SVD50 -> WormClusterTracker
-> label_propagation (paper mode) -> df -> rename_columns_using_matching vs GT
-> calculate_accuracy.

Two frame sources (--source):
  project: crops via segmentation metadata (standard path; needs
      1-segmentation/metadata.pickle in the working copy).
  nwb: crops centered on GT xyz read straight from a GT NWB's red_data
      (for datasets whose segmentation is gone, e.g. leifer: its analyzed
      project's metadata.pickle no longer exists on disk, but the NWB
      carries both the volume and GT xyz). Works for any lab whose GT is
      an NWB with red_data + final_tracks (flavell, leifer, samuel).

Usage (wbfm env):
  python eval_accuracy.py --lab zimmer --max_frames 50   # quick signal
  python eval_accuracy.py --lab zimmer                   # full run
  python eval_accuracy.py --lab leifer --source nwb --mode attention
Results appended as JSON lines to /tmp/claude/exp_results.jsonl
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict
from types import SimpleNamespace

# Headless NWB loads keep the segmentation lazy (wbfm reads one volume at a time instead of the
# whole array: 35 GB for the Leifer re-export, 7 GB for Flavell, on every ProjectData load).
# Ignored by wbfm versions without the flag; set WBFM_NWB_LAZY_SEGMENTATION=0 to turn it off.
os.environ.setdefault('WBFM_NWB_LAZY_SEGMENTATION', '1')

import numpy as np
import torch

from barlow_track.utils.labelprop_recipes import LABELPROP_RECIPES

# global (HDBSCAN) clustering variants: name -> (labels_from, exclusivity) of track_using_global_clusterer
GLOBAL_CLUSTER = {'global': ('hard', None), 'global_soft': ('soft', None),
                  'global_excl_hard': ('hard', 'hungarian'), 'global_excl': ('soft', 'hungarian')}

RESULTS = '/tmp/claude/exp_results.jsonl'

# CUDA torch.quantile rejects inputs above its internal size cap
# ("quantile() input tensor is too large"); stay 2x under with a
# deterministic stride-subsample (percentiles over millions of voxels
# are unaffected). Full-frame xy=64 crop stacks exceed the cap.
_QUANTILE_MAX_ELEMENTS = 1 << 23

LABS = {
    'zimmer': dict(
        project='/tmp/claude/eval_projects/zimmer/project_config.yaml',
        gt='/lisc/data/scratch/neurobiology/zimmer/fieseler/wbfm_projects/manually_annotated/paper_data/ZIM2165_Gcamp7b_worm1-2022_11_28_updated_format/project_config.yaml',
        weights='/lisc/data/scratch/neurobiology/zimmer/wbfm/TrainedBarlow/untrained_zimmer/trial_0/resnet50.pth',
    ),
    'flavell': dict(
        project='/tmp/claude/eval_projects/flavell/project_config.yaml',
        gt='/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_paper/flavell_data/images_for_charlie/flavell_data.nwb',
        weights='/lisc/data/scratch/neurobiology/zimmer/wbfm/TrainedBarlow/untrained_flavell/trial_0/resnet50.pth',
    ),
    'leifer': dict(
        project='/tmp/claude/eval_projects/leifer/project_config.yaml',
        gt='/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_paper/leifer_data/Leifer_NeRVE_Worm1.nwb',
        weights='/lisc/data/scratch/neurobiology/zimmer/wbfm/TrainedBarlow/untrained_leifer/trial_0/resnet50.pth',
    ),
    'samuel': dict(
        project='/tmp/claude/eval_projects/samuel/project_config.yaml',
        gt='/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_paper/samuel_data/153.nwb',
        weights='/lisc/data/scratch/neurobiology/zimmer/wbfm/TrainedBarlow/untrained_samuel/trial_0/resnet50.pth',
    ),
}


def log_result(rec, results_path=None):
    from barlow_track.utils.utils_ground_truth import append_record
    append_record(results_path or RESULTS, rec)  # locked: a benchmark may be deduplicating
    print(json.dumps(rec, indent=1))


def _normalize_frame(emb, center, l2):
    """Per-frame descriptor normalization (eval-time collapse diagnostic).

    center: subtract the per-frame mean (removes a shared volume-mean
    component c_i ~= m + r_i). l2: row-wise unit-norm. Applied in that
    order when both are set; each is a no-op on empty input.
    """
    emb = np.asarray(emb, dtype=np.float64)
    if emb.size == 0:
        return emb
    if center:
        emb = emb - emb.mean(axis=0, keepdims=True)
    if l2:
        n = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(n, 1e-12)
    return emb


def _trained_stage_emb(tmodel, crops, kpts, stage, device, chunk=32):
    """One frame of trained-model descriptors at the requested stage.

    backbone: tmodel.backbone(crops); fused: fused_descriptors (fallback
    backbone); contextual: contextual_descriptors (fallback fused, then
    backbone); projected: post-projector space via embed_with_position /
    embed; auto: best available (legacy behavior).

    NOTE: fused/contextual/projected-with-position run as a single
    full-volume forward (no chunking). KENC/GNN use InstanceNorm over N and
    attention softmax runs over N keys, so per-32 chunking is inexact (same
    blast radius as track_using_barlow.embed_volumes_with_position). The
    backbone-only path is per-sample (GroupNorm) and stays chunked to bound
    3D-conv memory. chunk is kept for back-compat and only applies there.
    """
    import torch as _torch

    def _cat_nokpts(fn):
        return _torch.cat([fn(crops[j:j + chunk].to(device)).cpu()
                           for j in range(0, len(crops), chunk)], 0)

    has_ctx = hasattr(tmodel, 'contextual_descriptors')
    has_fused = hasattr(tmodel, 'fused_descriptors')
    has_pos_embed = hasattr(tmodel, 'embed_with_position')
    if stage == 'auto':
        if has_ctx:
            stage = 'contextual'
        elif has_fused:
            stage = 'fused'
        else:
            stage = 'backbone'
    if stage == 'backbone':
        return _cat_nokpts(tmodel.backbone).numpy()
    _crops_d, _kpts_d = crops.to(device), kpts.to(device) if kpts is not None else None
    with _torch.no_grad():
        if stage == 'fused':
            if has_fused:
                return tmodel.fused_descriptors(_crops_d, _kpts_d).cpu().numpy()
            return _cat_nokpts(tmodel.backbone).numpy()
        if stage == 'contextual':
            if has_ctx:
                return tmodel.contextual_descriptors(_crops_d, _kpts_d).cpu().numpy()
            if has_fused:
                return tmodel.fused_descriptors(_crops_d, _kpts_d).cpu().numpy()
            return _cat_nokpts(tmodel.backbone).numpy()
        if stage == 'projected':
            if has_pos_embed:
                return tmodel.embed_with_position(_crops_d, _kpts_d).cpu().numpy()
            if hasattr(tmodel, 'embed'):
                return tmodel.embed(_crops_d).cpu().numpy()
            proj = tmodel.projector(tmodel.backbone(_crops_d)).cpu()
            return proj.numpy()
    raise ValueError(f"Unknown descriptor_stage '{stage}'")


def _slide_window(mean, dim, target):
    """data_loading.get_3d_crop_using_bbox_or_centroid's window: slid back inside the
    volume, so a crop near an edge is off-centre rather than zero-padded."""
    if dim <= target:
        return 0, dim  # whole axis; the caller zero-pads before it
    start = max(0, min(mean - target // 2, dim - target))
    return start, start + target


def _centroid_boxes(zxy, target_sz, vol_shape, round_centroids=True, crop_window='pad'):
    """Integer (z0, z1, x0, x1, y0, y1) boxes replicating
    data_loading.get_3d_crop_using_bbox_or_centroid (centroid input).

    round_centroids mirrors the 3-value branch (int(np.round)); False mirrors
    the 6-value branch with duplicated centroids (int((c + c) / 2), i.e.
    truncation). The project path uses duplicated centroids, the NWB path
    plain ones.

    crop_window 'slide' matches the CPU crop and training since 726c913;
    'pad' (default, kept so recorded scores reproduce) is the older clip and
    zero-pad window, which differs for objects within half a crop of an edge.
    """
    tz, tx, ty = int(target_sz[0]), int(target_sz[1]), int(target_sz[2])
    Z, X, Y = (int(s) for s in vol_shape)
    if crop_window not in ('pad', 'slide'):
        raise ValueError(f"Unknown crop_window '{crop_window}'; use 'pad' or 'slide'")
    boxes = []
    for z, x, y in np.asarray(zxy, dtype=float):
        if round_centroids:
            zm, xm, ym = int(round(z)), int(round(x)), int(round(y))
        else:
            zm, xm, ym = int(z), int(x), int(y)
        if crop_window == 'slide':
            z0, z1 = _slide_window(zm, Z, tz)
            x0, x1 = _slide_window(xm, X, tx)
            y0, y1 = _slide_window(ym, Y, ty)
            boxes.append((z0, z1, x0, x1, y0, y1))
            continue
        z0 = min(max(zm - tz // 2, 0), Z); z1 = min(max(zm + tz // 2, 0), Z)
        if z1 - z0 > tz:
            z1 = z0 + tz
        x0 = min(max(xm - tx // 2, 0), X); x1 = min(max(xm + tx // 2, 0), X)
        if x1 - x0 > tx:
            x1 = x0 + tx
        y0 = min(max(ym - ty // 2, 0), Y); y1 = min(max(ym + ty // 2, 0), Y)
        if y1 - y0 > ty:
            y1 = y0 + ty
        boxes.append((z0, z1, x0, x1, y0, y1))
    return boxes


def _extract_crops_gpu(vol_t, zxy, target_sz, round_centroids=True, crop_window='pad'):
    """GPU replica of volume_data.extract_crops: centroid boxes, pad-before zeros.

    vol_t: (Z, X, Y) tensor already on the target device. Returns
    (N, tz, tx, ty) on the same device. Bit-identical to the numpy path only with
    crop_window 'slide' (see _centroid_boxes); only the slicing device differs.
    """
    tz, tx, ty = int(target_sz[0]), int(target_sz[1]), int(target_sz[2])
    out = torch.zeros((len(zxy), tz, tx, ty), dtype=vol_t.dtype, device=vol_t.device)
    for i, (z0, z1, x0, x1, y0, y1) in enumerate(
            _centroid_boxes(zxy, target_sz, vol_t.shape, round_centroids, crop_window)):
        crop = vol_t[z0:z1, x0:x1, y0:y1]
        if crop.numel():
            dz, dx, dy = tz - crop.shape[0], tx - crop.shape[1], ty - crop.shape[2]
            out[i, dz:, dx:, dy:] = crop
    return out


def _rescale_gpu(x, lo_pct=5.0, hi_pct=99.5):
    """GPU replica of tio RescaleIntensity(percentiles=(lo, hi)).

    Global cutoffs over the whole stack (as tio does), linear rescale,
    clipped to [0, 1]. Quantiles computed in float64 to match np.percentile.
    Full-frame xy=64 crop stacks exceed the CUDA torch.quantile input-size
    cap ("quantile() input tensor is too large"), so deterministically
    stride-subsample to _QUANTILE_MAX_ELEMENTS first: percentile estimates
    over millions of voxels are unaffected.
    """
    with torch.no_grad():
        flat = x.detach().double().reshape(-1)
        n = flat.numel()
        if n > _QUANTILE_MAX_ELEMENTS:
            stride = (n + _QUANTILE_MAX_ELEMENTS - 1) // _QUANTILE_MAX_ELEMENTS
            flat = flat[::stride]
        q = torch.quantile(flat,
                           torch.tensor([lo_pct / 100.0, hi_pct / 100.0],
                                        dtype=torch.float64, device=x.device))
        lo, hi = q[0].to(x.dtype), q[1].to(x.dtype)
        denom = (hi - lo).clamp_min(1e-12)
        return ((x - lo) / denom).clamp_(0, 1)


def _embed_frame(mode, crops, kpts, models, tmodel, args, device, chunk=32):
    """Embed one frame's crops under the requested mode (no grad)."""
    paper_model, fmodel, amodel, pmodel = (models['paper'], models['fmodel'],
                                          models['amodel'], models['pmodel'])
    if mode == 'image':
        # Backbone-only: per-sample ops, chunking is exact.
        return torch.cat([paper_model.backbone(crops[j:j + chunk].to(device)).cpu()
                          for j in range(0, len(crops), chunk)], 0).numpy()
    if mode == 'trained':
        return _trained_stage_emb(tmodel, crops, kpts, args.descriptor_stage, device, chunk)
    # Position-family descriptors (pre-projector): same dim as backbone.
    # 'position': plain add-fusion (fuse_norm diagnostic optional).
    # 'attention': layernorm fusion + intra-volume self-attention.
    # 'posonly': pure geometry benchmark.
    # Full-volume forward (no chunking): InstanceNorm stats + attention
    # softmax both run over N; see _trained_stage_emb.
    cj, kj = crops.to(device), kpts.to(device)
    with torch.no_grad():
        if mode == 'attention':
            d = amodel.contextual_descriptors(cj, kj)
        elif mode == 'posonly':
            d = pmodel.fused_descriptors(cj, kj)
        else:
            d = fmodel.fused_descriptors(cj, kj)
        if args.fuse_norm:
            # scale-matched diagnostic: unit-norm each branch, then add
            v = fmodel.backbone(cj)
            p = fmodel.encode_position(kj)
            d = (v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)
                 + p / p.norm(dim=1, keepdim=True).clamp_min(1e-6))
    return d.cpu().numpy()


def _iter_project_frames(project_data, target_sz, normalizer, frame_list, device=None,
                         crop_window='pad', round_centers=False):
    """Yield per-frame dicts (crops, kpts, meta) from segmentation crops.

    meta: list of (raw_ind, seg) aligned with crops rows. Frames with < 2
    detections are skipped (no relative geometry; matches legacy filter).
    With a CUDA device, the volume is transferred once per frame and crops +
    intensity normalization happen on the GPU (numerically identical to CPU
    with crop_window 'slide'; see _centroid_boxes). round_centers crops around
    the rounded centroid as training does; the default truncates it.
    """
    from barlow_track.utils.data_loading import get_bbox_data_for_volume_with_label
    from barlow_track.utils.volume_data import VolumeCoordsDataset, load_volume
    use_gpu = device is not None and device.type == 'cuda'
    for t in frame_list:
        vol = load_volume(project_data, t)
        dat_d, seg2name, _ = get_bbox_data_for_volume_with_label(
            project_data, t, target_sz=target_sz, include_untracked=True,
            skip_crops=use_gpu, round_centroids=round_centers)
        names = sorted(dat_d)
        if len(names) < 2:
            continue
        name_to_seg = {}
        for n in names:
            # get_bbox_data_for_volume_with_label renames a repeated name '<name>_dupNN'; it is the same
            # segmentation object as <name> (as in track_using_barlow)
            base = re.sub(r'_dup\d+$', '', n)
            if base in seg2name.values():
                name_to_seg[n] = int([k for k, v in seg2name.items() if v == base][0])
            else:
                name_to_seg[n] = int(base.split('_')[-1])  # untracked_time_{t}_{ind}_{seg}
        if use_gpu:
            zxy = np.array([dat_d[n] for n in names], dtype=np.float32)
            vol_t = torch.from_numpy(np.ascontiguousarray(vol)).to(device, dtype=torch.float32)
            crops = _rescale_gpu(
                _extract_crops_gpu(vol_t, zxy, target_sz, round_centroids=round_centers,
                                   crop_window=crop_window)).unsqueeze(1)
        else:
            crops = torch.from_numpy(np.stack([dat_d[n] for n in names]).astype(np.float32))
            crops = normalizer(crops).unsqueeze(1).float()
            zxy = np.array([[r['z'], r['x'], r['y']] for r in
                            _rows_for_names(project_data, t, names, name_to_seg)], dtype=np.float32)
        kpts = VolumeCoordsDataset._normalize(torch.from_numpy(zxy), vol.shape)
        meta = []
        for n in names:
            seg = name_to_seg[n]
            try:
                raw_ind = int(project_data.segmentation_metadata.mask_index_to_i_in_array(t, seg))
            except (FileNotFoundError, IndexError, KeyError):
                # Do NOT substitute the mask/segmentation id: it lives in a
                # different ID space than the array index and would misjoin
                # (or IndexError) in add_metadata_to_df_raw_ind, which
                # skips NaN raw_ind gracefully (counts as a miss).
                raw_ind = np.nan
            meta.append((raw_ind, seg))
        yield dict(t=t, crops=crops, kpts=kpts, meta=meta)


def _ensure_ind_level(df_gt):
    """Expose segmentation ids as 'raw_neuron_ind_in_list' when missing.

    Some NWBs (e.g. flavell) only carry raw_segmentation_id. The tracker
    output always uses a 'raw_neuron_ind_in_list' level, so expose the
    segmentation ids under that standard name to keep matching working.
    """
    import pandas as pd
    level1 = set(df_gt.columns.get_level_values(1).unique())
    if 'raw_neuron_ind_in_list' not in level1:
        if 'raw_segmentation_id' not in level1:
            raise ValueError(f"GT final_tracks has no usable neuron-id column; level1={sorted(level1)}")
        ids = df_gt.loc[:, (slice(None), 'raw_segmentation_id')]
        ids.columns = pd.MultiIndex.from_arrays(
            [ids.columns.get_level_values(0),
             ['raw_neuron_ind_in_list'] * len(ids.columns)])
        df_gt = pd.concat([df_gt, ids], axis=1)
    return df_gt


def _load_nwb_arrays(nwb_project):
    """Vectorized GT access for an NWB project (per-cell iloc is ~50ms).

    Column j of every array is neurons[j]. Each field is selected by neuron
    name: df.loc[:, (slice(None), field)] returns a field's columns in frame
    order, and in flavell_data.nwb the id fields come in a different neuron
    order than x/y/z, which labelled each crop with another neuron's ids
    (issue i261026-1; fixed here, records carry nwb_arrays='by_name').
    """
    df_gt = _ensure_ind_level(nwb_project.final_tracks)
    neurons = list(df_gt.columns.get_level_values(0).unique())

    def field(name):
        return df_gt.loc[:, [(n, name) for n in neurons]].values.astype(float)

    return dict(df_gt=df_gt, neurons=neurons, gx=field('x'), gy=field('y'), gz=field('z'),
                gr=field('raw_neuron_ind_in_list'), gs=field('raw_segmentation_id'))


def _nwb_all_objects(nwb_project, arrays, frame_list, tol=0.5, gt_mapping='centroid'):
    """Every detection of an NWB's raw_segmentation, and the GT neurons among them.

    Returns ({t: (labels (M,), centroids (M, 3) zxy)}, gt_label (T, n_gt)):
    gt_label[t, j] is the mask label whose regionprops centroid is GT neuron
    j's position at t (within tol voxels), NaN when none is. On the Flavell NWB
    each GT position is exactly one label's centroid, and that label equals
    the GT's raw_segmentation_id and raw_neuron_ind_in_list, so this mapping
    reproduces the NWB ids while checking them against the masks. Two GT
    neurons on one label are both left unmapped.

    gt_mapping 'segmentation_id' takes the label from the GT's own
    raw_segmentation_id instead (when that label exists in the frame's masks),
    for NWBs whose GT positions are manual clicks rather than mask centroids
    (the Leifer re-export).
    """
    from skimage.measure import regionprops
    if getattr(nwb_project, 'raw_segmentation', None) is None:
        raise ValueError("--nwb_objects all needs the NWB's raw_segmentation (every detection); "
                         "this NWB has none, use --nwb_objects gt")
    gx, gy, gz = arrays['gx'], arrays['gy'], arrays['gz']
    objects = {}
    gt_label = np.full(gx.shape, np.nan)
    n_gt = n_unmapped = n_shared = 0
    for t in frame_list:
        props = regionprops(np.asarray(nwb_project.raw_segmentation[t]))
        labels = np.array([r.label for r in props], dtype=int)
        cen = np.array([r.centroid for r in props], dtype=float).reshape(-1, 3)
        objects[t] = (labels, cen)
        js = np.flatnonzero(np.isfinite(gx[t]) & np.isfinite(gy[t]) & np.isfinite(gz[t]))
        n_gt += len(js)
        if not len(js) or not len(labels):
            n_unmapped += len(js)
            continue
        if gt_mapping == 'segmentation_id':
            ids = arrays['gs'][t, js]
            k = np.searchsorted(labels, np.nan_to_num(ids, nan=-1).astype(int)).clip(0, len(labels) - 1)
            ok = np.isfinite(ids) & (labels[k] == ids)
        else:
            g = np.stack([gz[t, js], gx[t, js], gy[t, js]], 1)
            d = np.sqrt(((g[:, None] - cen[None]) ** 2).sum(-1))
            k = d.argmin(1)
            ok = d[np.arange(len(js)), k] <= tol
        vals, counts = np.unique(k[ok], return_counts=True)
        shared = np.isin(k, vals[counts > 1]) & ok
        n_shared += int(shared.sum())
        ok &= ~shared
        n_unmapped += int((~ok).sum())
        gt_label[t, js[ok]] = labels[k[ok]]
    n_obj = sum(len(v[0]) for v in objects.values())
    print(f"[nwb_objects all] {n_obj} detections in {len(objects)} frames; {n_gt} GT positions, "
          f"{n_unmapped} not on a detection centroid (incl. {n_shared} sharing one), left out of the GT",
          flush=True)
    return objects, gt_label


def _iter_nwb_frames(nwb_project, arrays, target_sz, normalizer, frame_list, device=None,
                     crop_window='pad', objects=None):
    """Yield per-frame dicts (crops, kpts, meta) cropped around GT xyz.

    Same dict schema as _iter_project_frames; meta entries are
    (raw_neuron_ind_in_list, raw_segmentation_id) from the NWB directly.
    With a CUDA device, crops + intensity normalization happen on the GPU.
    With objects (_nwb_all_objects), crops every detection at its centroid
    instead, and meta is (label, label).
    """
    from barlow_track.utils.data_loading import get_3d_crop_using_bbox_or_centroid
    from barlow_track.utils.volume_data import VolumeCoordsDataset
    use_gpu = device is not None and device.type == 'cuda'
    gx, gy, gz, gr, gs = arrays['gx'], arrays['gy'], arrays['gz'], arrays['gr'], arrays['gs']
    for t in frame_list:
        vol = np.asarray(nwb_project.red_data[t, ...], dtype=np.float32)
        sz = np.array([1, *vol.shape])
        zxy_l, meta_l = [], []
        if objects is not None:
            labels, cen = objects.get(t, (np.zeros(0, dtype=int), np.zeros((0, 3))))
            zxy_l = [list(map(float, c)) for c in cen]
            meta_l = [(int(lab), int(lab)) for lab in labels]
        fin = np.isfinite(gx[t]) & np.isfinite(gy[t]) & np.isfinite(gz[t]) \
            & np.isfinite(gr[t]) & np.isfinite(gs[t])
        for j in (np.flatnonzero(fin) if objects is None else []):
            z, x, y = float(gz[t, j]), float(gx[t, j]), float(gy[t, j])
            zxy_l.append([z, x, y])
            meta_l.append((int(gr[t, j]), int(gs[t, j])))
        if len(zxy_l) < 2:
            continue
        zxy = np.array(zxy_l, dtype=np.float32)
        if use_gpu:
            vol_t = torch.from_numpy(np.ascontiguousarray(vol)).to(device)
            crops = _rescale_gpu(_extract_crops_gpu(vol_t, zxy, target_sz,
                                                    crop_window=crop_window)).unsqueeze(1)
        else:
            crops_l = [get_3d_crop_using_bbox_or_centroid([z, x, y], sz, target_sz, vol)[0]
                       for z, x, y in zxy_l]
            crops = normalizer(torch.from_numpy(np.stack(crops_l))).unsqueeze(1).float()
        kpts = VolumeCoordsDataset._normalize(
            torch.from_numpy(zxy), vol.shape)
        yield dict(t=t, crops=crops, kpts=kpts, meta=meta_l)


def resolve_track_device(args, embed_device):
    """Torch device for label propagation, or None to keep it on the CPU.

    The tracker takes None as "CPU backup". Full-video kNN graphs carry
    100k-200k nodes and every propagation step allocates dense (N x classes)
    matrices plus sparse-matmul temporaries, so propagating on a 12 GB GPU
    OOMs partway into a video -- which in a sweep means a wasted trial. CPU
    propagation is also the configuration that produced every measured
    full-video number in the exp_results*.jsonl files.
    """
    requested = getattr(args, 'track_device', None) or 'embed_device'
    if requested == 'embed_device':
        return embed_device if embed_device.type == 'cuda' else None
    dev = torch.device(requested)
    if dev.type != 'cuda':
        return None
    if not torch.cuda.is_available():
        print(f"--track_device {requested} requested but CUDA is unavailable; tracking on CPU",
              flush=True)
        return None
    return dev


def _parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--lab', default=None, choices=list(LABS),
                    help='dataset entry used for the default project/NWB/weights paths and as the '
                         'record label. Required unless --mode trained is combined with --weights '
                         'plus explicit --project/--nwb and --gt (as the in-sweep objective does)')
    ap.add_argument('--source', choices=['project', 'nwb'], default='project',
                    help="frame data source: 'project' crops via segmentation metadata; "
                         "'nwb' crops around GT xyz from the GT NWB itself (use for leifer, "
                         "whose segmentation metadata is gone)")
    ap.add_argument('--nwb', default=None,
                    help='override NWB path for --source nwb (default: the lab GT entry)')
    ap.add_argument('--max_frames', type=int, default=None)
    ap.add_argument('--mode', choices=['image', 'position', 'posonly', 'attention', 'trained', 'both'], default='both')
    ap.add_argument('--weights', default=None, help='trained checkpoint for mode=trained (load_barlow_model)')
    ap.add_argument('--cluster', choices=['labelprop'] + sorted(GLOBAL_CLUSTER), default='labelprop',
                    help="'labelprop' (default); 'global' = HDBSCAN on a UMAP of the SVD, hard labels. Exclusivity "
                         "ablation (R2.3), crossing which objects get a label with per-time exclusivity: "
                         "'global_soft' labels every object by HDBSCAN soft membership (noise included), "
                         "'global_excl_hard' adds label propagation's per-time Hungarian step on the objects "
                         "HDBSCAN labelled, 'global_excl' adds it on every object's soft membership")
    ap.add_argument('--duplicate_rule', choices=['first', 'confidence'], default='first',
                    help="global clustering without exclusivity: which object of a cluster repeated within a volume "
                         "the track keeps: 'first' (default, historical) or 'confidence' (the most confident, as "
                         "label propagation does with its final step off)")
    ap.add_argument('--hdbscan_min_cluster_size', type=float, default=None,
                    help='global clustering: HDBSCAN min_cluster_size, a fraction of the frames if < 1 '
                         '(default: the tracker default, 0.5)')
    ap.add_argument('--hdbscan_min_samples', type=float, default=None,
                    help='global clustering: HDBSCAN min_samples, a fraction of the frames if < 1 '
                         '(default: the tracker default, 0.02)')
    ap.add_argument('--num_seeds', type=int, default=None,
                    help='label propagation seed volumes (default: 25 with --labelprop legacy, as every '
                         'recorded score; the recipe\'s own number otherwise)')
    ap.add_argument('--labelprop', choices=sorted(LABELPROP_RECIPES), default='legacy',
                    help="label propagation recipe (utils/labelprop_recipes.py), with its SVD dimension: "
                         "'legacy' (default, every recorded score: 50 components, random seed volumes, "
                         "uniform kNN edges, greedy per-run uniqueness) or 'v2' (150 components, "
                         "stratified seed volumes, Gaussian kNN edges, Hungarian per-run uniqueness; the "
                         "library tracker's default since 2026-11-07); v2_noE2 / v2_noE3 / v2_noexcl are the "
                         "per-time exclusivity ablations of v2")
    ap.add_argument('--seed', type=int, default=0,
                    help='single seed for every random step: head init, SVD, seed times, kNN graph')
    ap.add_argument('--skip_embed', action='store_true',
                    help='reuse saved embeddings from a previous run instead of re-embedding')
    ap.add_argument('--fuse_norm', action='store_true',
                    help='L2-normalize visual and position descriptors before adding (scale-matched fusion)')
    ap.add_argument('--descriptor_stage', choices=['auto', 'backbone', 'fused', 'contextual', 'projected'],
                    default='auto',
                    help='trained-model descriptor to evaluate (auto=best available: contextual>fused>backbone, legacy behavior)')
    ap.add_argument('--center_per_volume', action='store_true',
                    help='subtract the per-frame descriptor mean before saving embeddings')
    ap.add_argument('--l2_per_volume', action='store_true',
                    help='row-wise L2-normalize descriptors before saving embeddings')
    ap.add_argument('--svd', choices=['scaled', 'whiten'], default='scaled',
                    help="SVD before tracking (the --labelprop recipe's number of components): "
                         "'scaled' (default, every recorded score) keeps U*S; 'whiten' keeps U, as "
                         "production tracking (track_using_barlow._robust_svd) did on real videos "
                         "before the v2 recipe")
    ap.add_argument('--gt_matching', choices=['nandist', 'gt_valid'], default='nandist',
                    help="track-to-GT column matching: 'nandist' (default, every recorded score) "
                         "also counts a prediction where the GT is NaN as a disagreement; "
                         "'gt_valid' maximizes agreement on the frames that are scored")
    ap.add_argument('--device', default='cpu',
                    help="torch device for embedding (use 'cuda' on a GPU node)")
    ap.add_argument('--crop_window', choices=['pad', 'slide'], default='pad',
                    help="GPU crops near a volume edge: 'slide' matches training and the CPU "
                         "path; 'pad' (default) is the older clip-and-zero-pad window")
    ap.add_argument('--nwb_objects', choices=['gt', 'all'], default='gt',
                    help="source nwb: 'all' embeds and tracks every detection of the NWB's "
                         "raw_segmentation, as the project source does; 'gt' (default, kept so "
                         "recorded scores reproduce) gives the tracker only the GT neurons")
    ap.add_argument('--nwb_gt_mapping', choices=['centroid', 'segmentation_id'], default='centroid',
                    help="with --nwb_objects all: which mask a GT neuron is: 'centroid' (default) "
                         "the mask whose centroid is within 0.5 voxel of the GT position; "
                         "'segmentation_id' the GT's own raw_segmentation_id (GT positions that "
                         "are manual clicks, e.g. leifer_reexport)")
    ap.add_argument('--round_crop_centers', action='store_true',
                    help='project source: crop around the rounded centroid, as training does, '
                         'instead of the truncated one (default, kept so recorded scores reproduce); '
                         'the NWB source always rounds')
    ap.add_argument('--track_device', choices=['embed_device', 'cpu', 'cuda'],
                    default='embed_device',
                    help='device for label propagation / tracking. Full-video kNN graphs have '
                         '100k-200k nodes and each propagation step allocates dense (N x classes) '
                         'matrices, so on a small GPU this OOMs mid-video; use --track_device cpu '
                         'to embed on the GPU but track on the CPU (what the in-sweep accuracy '
                         'objective does, and how every measured full-video number was produced)')
    ap.add_argument('--project', default=None,
                    help="override working-copy project for --source project (default: the lab entry)")
    ap.add_argument('--gt', default=None,
                    help='override the ground truth used for scoring (default: the lab entry\'s gt). '
                         'Pass the same path as --project to score a checkpoint on its own training '
                         'project instead of on a held-out dataset')
    ap.add_argument('--results_jsonl', default=None,
                    help='where to append result records (default: /tmp/claude/exp_results.jsonl)')
    ap.add_argument('--emb_dir', default=None,
                    help='where to cache embeddings (default: /tmp/claude)')
    ap.add_argument('--tag', default=None,
                    help='label recorded with each result and added to embedding cache filenames '
                         '(use e.g. the trial name so caches from different checkpoints do not collide)')
    ap.add_argument('--emb_tag', default=None,
                    help='embedding cache filename tag, if not --tag: cells that score the same checkpoint '
                         'on the same frames against different GTs share one cache (with --skip_embed)')
    ap.add_argument('--save_tracks', default=None,
                    help='h5 to write the scored tracks to (keys gt, pred_matched, pred_all: one column per neuron '
                         'or predicted track, values in the matched ID space), for error analysis; one mode only')
    ap.add_argument('--visnet_z_scale', type=float, default=None,
                    help="mode=trained: replace the checkpoint's ViSNet z_scale (z / xy voxel size of its "
                         "training recording) by this recording's, for a network scored on another "
                         "recording; the embedding cache file gets a _zs<value> suffix")
    args = ap.parse_args(argv)
    _resolve_labelprop(args)
    _check_args(args)
    return args


def _resolve_labelprop(args):
    """Fill args.labelprop (default legacy) and the number of seed volumes it implies."""
    from barlow_track.utils.labelprop_recipes import eval_num_seeds, labelprop_recipe
    args.labelprop = getattr(args, 'labelprop', None) or 'legacy'
    labelprop_recipe(args.labelprop)  # unknown name -> ValueError here, before any embedding
    args.num_seeds = eval_num_seeds(args.labelprop, getattr(args, 'num_seeds', None))


def _check_args(args):
    """Fail with an actionable message when paths cannot be resolved.

    --mode trained is self-contained: it needs a checkpoint, a frame source and
    a ground truth, all of which can be given explicitly (that is how the
    in-sweep objective calls it), so --lab is not needed. Every other mode
    evaluates the lab's reference weights, which requires a --lab.
    """
    spec = LABS.get(args.lab, {}) if args.lab else {}
    if getattr(args, 'save_tracks', None) and args.mode == 'both':
        raise SystemExit('--save_tracks writes one mode\'s tracks; pick --mode image or position')
    if args.mode == 'trained':
        if not args.weights:
            raise SystemExit('--mode trained requires --weights')
        if args.source == 'nwb':
            # run_eval reads the frames from args.nwb or, failing that, the GT NWB
            missing = not (args.nwb or args.gt or spec.get('gt'))
        else:
            missing = not (args.project or spec.get('project'))
        if missing or not (args.gt or spec.get('gt')):
            raise SystemExit(
                '--mode trained needs an explicit frame source and ground truth when --lab is '
                'not given: pass --project + --gt (source project) or --nwb + --gt (source nwb)')
    elif not spec:
        raise SystemExit(f'--mode {args.mode} requires --lab (one of {list(LABS)}), because it '
                         f'evaluates that lab\'s reference weights')


def run_eval(args):
    """Embed + track + score as described by ``args``; returns the records.

    Importable counterpart of the CLI (see evaluate_trained_checkpoint). One
    record per mode, also appended to ``args.results_jsonl``.
    """
    import warnings
    warnings.filterwarnings('ignore')
    # One seed for everything. seed_all covers the parts that still read global
    # streams (random head init below, sklearn's SVD); the tracker and the kNN
    # graph get the seed explicitly (see barlow_track/utils/utils_seeding.py).
    from barlow_track.utils.utils_seeding import seed_all
    seed_all(args.seed)

    from wbfm.utils.projects.finished_project_data import ProjectData
    from barlow_track.utils.barlow import load_barlow_model
    from barlow_track.utils.barlow_superglue import BarlowWithPosition
    from barlow_track.utils.utils_tracking import WormClusterTracker
    from barlow_track.utils.utils_ground_truth import calculate_accuracy, gt_fingerprint
    from wbfm.utils.neuron_matching.utils_candidate_matches import rename_columns_using_matching
    import torchio as tio

    spec = LABS.get(args.lab, {}) if args.lab else {}
    t0 = time.time()
    gt_path = args.gt or spec.get('gt')
    nwb_path = args.nwb or gt_path
    if args.source == 'nwb' and not str(nwb_path).endswith('.nwb'):
        raise ValueError(f"--source nwb needs an NWB file, got {nwb_path!r} (pass --nwb)")
    # Embedding source: working-copy project, or the GT NWB itself.
    project_path = args.project or spec.get('project')
    src_data = ProjectData.load_final_project_data(
        nwb_path if args.source == 'nwb' else project_path,
        allow_hybrid_loading=True, verbose=0)
    device = torch.device(args.device)
    tmodel, targs, t_target_sz = None, None, None
    if args.weights:
        _, tmodel, targs = load_barlow_model(args.weights)
        tmodel = tmodel.to(device).eval()
        t_target_sz = np.array(getattr(targs, 'target_sz', [targs.target_sz_z, targs.target_sz_xy, targs.target_sz_xy]))
        if (getattr(targs, 'pooled_recordings', None) and getattr(targs, 'position_encoder', None) == 'visnet'
                and getattr(args, 'visnet_z_scale', None) is None):
            # A pooled network trained with each recording's own z_scale and saved none (None =
            # voxel units), so without the target's value every recording would embed wrongly
            raise ValueError(f"{args.weights} was trained on several recordings (pooled), each with its own "
                             f"ViSNet z_scale: pass the evaluated recording's --visnet_z_scale")
        if getattr(args, 'visnet_z_scale', None) is not None:
            from barlow_track.utils.barlow_superglue import set_visnet_z_scale
            n_enc = set_visnet_z_scale(tmodel, args.visnet_z_scale)
            print(f"[{args.lab}] visnet_z_scale {getattr(targs, 'visnet_z_scale', None)} -> {args.visnet_z_scale} "
                  f"({n_enc} encoder{'s' if n_enc != 1 else ''})", flush=True)
    if args.mode == 'trained':
        # The checkpoint carries its own architecture; the lab reference
        # weights are unused here, so don't load them (also avoids stale-arch
        # migration warnings for legacy reference checkpoints).
        paper_model, margs = None, targs
        target_sz = t_target_sz
    else:
        gpu, paper_model, margs = load_barlow_model(spec['weights'])
        paper_model = paper_model.to(device).eval()
        if args.source == 'nwb':
            # Old leifer-script convention: fixed crop size unless a trained
            # checkpoint dictates its own target.
            target_sz = np.array([8, 64, 64])
        else:
            target_sz = np.array(getattr(margs, 'target_sz', [margs.target_sz_z, margs.target_sz_xy, margs.target_sz_xy]))
    print(f"[{args.lab}/{args.source}] model target {list(target_sz)}, emb {margs.embedding_dim}", flush=True)

    # Fusion/attention models sharing the SAME backbone weights (isolates new components).
    # NOTE (measurement confound): only the backbone weights are loaded here;
    # KENC/GNN/projector heads are RANDOMLY INITIALIZED, and fmodel (add/none)
    # differs from amodel (concat/layernorm) in BOTH fusion type and norm. So
    # cross-mode position-family numbers compare untrained heads with a double
    # confound -- do not draw architecture conclusions from them. The
    # trustworthy trained-model comparison is --mode trained (with
    # --descriptor_stage backbone/fused/contextual/projected), which embeds
    # with the checkpoint's own heads and args.
    from barlow_track.utils.siamese import ResidualEncoder3D
    fargs = SimpleNamespace(embedding_dim=margs.embedding_dim, projector=margs.projector,
                            projector_final=margs.projector_final, lambd=0.0051, lambd_obj=0.67,
                            fusion='add', fusion_norm='none', keypoint_encoder_layers=[32, 64])
    fmodel = amodel = pmodel = None
    if args.mode != 'trained':
        fmodel = BarlowWithPosition(fargs, backbone=ResidualEncoder3D,
                                    in_channels=1, num_levels=2, f_maps=4, crop_sz=target_sz).to(device).eval()
        fmodel.backbone.load_state_dict(paper_model.backbone.state_dict())
    from barlow_track.utils.barlow_superglue import BarlowVolumeAttention
    aargs = SimpleNamespace(embedding_dim=margs.embedding_dim, projector=margs.projector,
                            projector_final=margs.projector_final, lambd=0.0051, lambd_obj=0.67,
                            fusion='concat', fusion_norm='layernorm', keypoint_encoder_layers=[32, 64],
                            self_layers=2)
    if args.mode != 'trained':
        amodel = BarlowVolumeAttention(aargs, backbone=ResidualEncoder3D,
                                       in_channels=1, num_levels=2, f_maps=4, crop_sz=target_sz).to(device).eval()
        amodel.backbone.load_state_dict(paper_model.backbone.state_dict())
        # NOTE: 'attention' now means the concat default; 'position' keeps legacy add-fusion.
        pmodel = BarlowWithPosition(
        SimpleNamespace(embedding_dim=margs.embedding_dim, projector=margs.projector,
                        projector_final=margs.projector_final, lambd=0.0051, lambd_obj=0.67,
                        fusion='position_only', fusion_norm='layernorm',
                        keypoint_encoder_layers=[32, 64]),
        backbone=ResidualEncoder3D, in_channels=1, num_levels=2, f_maps=4,
        crop_sz=target_sz).to(device).eval()
    models = dict(paper=paper_model, fmodel=fmodel, amodel=amodel, pmodel=pmodel)

    normalizer = tio.RescaleIntensity(percentiles=(5, 99.5))  # in sync with training
    n_frames = src_data.num_frames if args.max_frames is None else min(args.max_frames, src_data.num_frames)
    frame_list = list(range(n_frames))
    _round_centers = bool(getattr(args, 'round_crop_centers', False)) and args.source != 'nwb'
    nwb_all = args.source == 'nwb' and getattr(args, 'nwb_objects', 'gt') == 'all'
    if args.source == 'nwb':
        arrays = _load_nwb_arrays(src_data)
        nwb_objects, nwb_gt_label = _nwb_all_objects(
            src_data, arrays, frame_list, gt_mapping=getattr(args, 'nwb_gt_mapping', 'centroid')
        ) if nwb_all else (None, None)
        frame_iter_fn = lambda: _iter_nwb_frames(src_data, arrays, target_sz, normalizer, frame_list,
                                                device=device, crop_window=args.crop_window,
                                                objects=nwb_objects)
    else:
        frame_iter_fn = lambda: _iter_project_frames(src_data, target_sz, normalizer, frame_list,
                                                     device=device, crop_window=args.crop_window,
                                                     round_centers=_round_centers)

    modes = ['image', 'position'] if args.mode == 'both' else [args.mode]
    records = []
    for mode in modes:
        suffix = f"{mode}_stage{args.descriptor_stage}" if mode == 'trained' and args.descriptor_stage != 'auto' else mode
        if args.fuse_norm and mode == 'position':
            suffix += "_norm"
        if args.center_per_volume:
            suffix += "_centered"
        if args.l2_per_volume:
            suffix += "_l2"
        slide_at = None  # where a GPU run's "_slide" sits in the name (see the CPU cache reuse below)
        if getattr(args, 'crop_window', 'pad') == 'slide':
            if device.type == 'cuda':
                suffix += "_slide"
            else:
                slide_at = len(suffix)
        if _round_centers:
            suffix += "_round"
        if nwb_all:
            suffix += "_allobj"
        if mode == 'trained' and getattr(args, 'visnet_z_scale', None) is not None:
            # another z stretch is another embedding of the same checkpoint and data
            suffix += f"_zs{float(args.visnet_z_scale):g}"
        emb_dir = args.emb_dir or '/tmp/claude'
        os.makedirs(emb_dir, exist_ok=True)
        emb_tag = getattr(args, 'emb_tag', None) or args.tag
        tag_suffix = f"_{emb_tag}" if emb_tag else ""
        emb_path = os.path.join(emb_dir, f'emb_{args.lab}_{suffix}{tag_suffix}.npz')
        cache_key = _embedding_cache_key(args)
        # A CPU run asked for the sliding crop window reads the GPU's "_slide" cache when it has none of its own:
        # the CPU crop path is that same sliding window (CPU and GPU embeddings of one checkpoint agree row for
        # row, median relative difference ~1e-4, 2026-11-16), but only GPU runs put "_slide" in the file name, so
        # every CPU re-tracking job re-embedded the whole video (2026-11-11). The checkpoint / data key is checked
        # as for any cache; a fresh CPU embedding is still saved under the CPU name.
        emb_save_path = emb_path  # a new embedding is always saved under this run's own name
        if slide_at is not None and args.skip_embed and not os.path.exists(emb_path):
            gpu_path = os.path.join(emb_dir, f'emb_{args.lab}_{suffix[:slide_at]}_slide{suffix[slide_at:]}'
                                             f'{tag_suffix}.npz')
            if os.path.exists(gpu_path):
                print(f"[{args.lab}/{mode}] CPU run: reading the GPU embedding cache {gpu_path}", flush=True)
                emb_path = gpu_path
        # An explicit cache file to read (rescore of a recorded cell under another label: the file name carries the
        # old label). Still validated by the cache key; a fresh embedding is saved under this run's own name.
        emb_file = getattr(args, 'emb_file', None)
        if emb_file and args.skip_embed and os.path.exists(emb_file):
            emb_path = emb_file
        if args.skip_embed and os.path.exists(emb_path):
            cached = _load_cached_embeddings(emb_path, expected_n_frames=n_frames, expected_key=cache_key)
            if cached is not None:
                X, time_to_lin, lin_to_t_seg, n_frames = cached
                did_embed = False
            else:
                did_embed = True
        else:
            did_embed = True
        if did_embed:
            emb_path = emb_save_path  # never overwrite the GPU cache that was read but rejected
            t1 = time.time()
            X_parts, time_to_lin, lin_to_t_seg = [], defaultdict(list), {}
            i_lin = 0
            for fr in frame_iter_fn():
                t, crops, meta = fr['t'], fr['crops'], fr['meta']
                # Keypoints for every non-image mode (trained models use them iff
                # the checkpoint actually contains a position branch).
                kpts = fr['kpts'] if mode != 'image' else None
                with torch.no_grad():
                    emb = _embed_frame(mode, crops, kpts, models, tmodel, args, device)
                if args.center_per_volume or args.l2_per_volume:
                    emb = _normalize_frame(emb, args.center_per_volume, args.l2_per_volume)
                X_parts.append(emb)
                for (raw_ind, seg) in meta:
                    time_to_lin[t].append(i_lin)
                    lin_to_t_seg[i_lin] = (t, raw_ind, seg)
                    i_lin += 1
        if did_embed:
            X = np.vstack(X_parts)
            print(f"[{args.lab}/{mode}] embedded {n_frames} frames, {X.shape} in {time.time()-t1:.0f}s", flush=True)
            _save_embeddings(emb_path, X=X, time_to_lin=dict(time_to_lin),
                             lin_to_t_seg=lin_to_t_seg, n_frames=n_frames, cache_key=cache_key)
            # Fail here with the trial tag, not pages later inside sklearn:
            # non-finite embeddings mean a poisoned/NaN checkpoint.
            n_bad = int(np.isnan(X).sum())
            if n_bad:
                bad_rows = np.where(np.isnan(X).any(axis=1))[0]
                raise ValueError(
                    f"[{args.tag}] {n_bad} NaN entries in {len(bad_rows)} embedding rows "
                    f"(rows {bad_rows[0]}-{bad_rows[-1]}); refusing to track a NaN "
                    f"checkpoint (weights: {args.weights})")

        from sklearn.decomposition import TruncatedSVD
        from barlow_track.utils.labelprop_recipes import labelprop_recipe
        svd_dim = labelprop_recipe(getattr(args, 'labelprop', 'legacy'))['svd_dim']
        svd = TruncatedSVD(n_components=min(svd_dim, X.shape[1] - 1), random_state=args.seed)
        Xs = svd.fit_transform(X)
        if getattr(args, 'svd', 'scaled') == 'whiten':
            Xs = Xs / svd.singular_values_  # U, as production tracking on real videos
        opt_db = {k: v for k, v in (('min_cluster_size', getattr(args, 'hdbscan_min_cluster_size', None)),
                                     ('min_samples', getattr(args, 'hdbscan_min_samples', None))) if v is not None}
        tracker = WormClusterTracker(Xs, dict(time_to_lin), linear_ind_to_t_and_seg_id=lin_to_t_seg,
                                     seed=args.seed, opt_db=opt_db or None)
        t2 = time.time()
        # Label propagation is the paper's final clustering step (global mode
        # only for quick debugging).
        if args.cluster == 'labelprop':
            df_pred = tracker.track_using_label_propagation_clusterer(
                num_seeds=args.num_seeds, device=resolve_track_device(args, device),
                recipe=getattr(args, 'labelprop', 'legacy'))
        else:
            labels_from, exclusivity = GLOBAL_CLUSTER[args.cluster]
            df_pred = tracker.track_using_global_clusterer(
                labels_from=labels_from, exclusivity=exclusivity,
                duplicate_rule=getattr(args, 'duplicate_rule', 'first'))
        print(f"[{args.lab}/{mode}] tracked in {time.time()-t2:.0f}s; df {df_pred.shape}", flush=True)
        # GT-free self-consistency of the label-propagation run (agreement of the per-seed runs with
        # their consensus), recorded beside the accuracy; the shared sweep can optimize it
        from barlow_track.utils.utils_consistency import tracker_consistency
        consistency = tracker_consistency(tracker, lin_to_t_seg, n_frames)
        if consistency is not None:
            print(f"[{args.lab}/{mode}] consistency: agree_mean {consistency['agree_mean']:.4f}, "
                  f"conf_mean {consistency['conf_mean']:.4f}", flush=True)

        if args.source == 'nwb':
            # GT ids come straight from the NWB; match on neuron index, no
            # segmentation-metadata join (GT lacks seg ids at match time).
            # Mirror the project path's finished-neuron semantics when the
            # source exposes them; otherwise fall back to full final_tracks.
            df_gt = arrays['df_gt']
            gt_filter = 'full final_tracks'
            try:
                _df_fin, _ = src_data.get_final_tracks_only_finished_neurons()
            except Exception:
                _df_fin = None
            if _df_fin is not None and not _df_fin.empty:
                df_gt = _ensure_ind_level(_df_fin)
                gt_filter = 'finished neurons'
            if nwb_all:
                # Predictions carry mask labels; put the GT in the same ID space.
                df_gt = df_gt.copy()
                if len(df_gt) != len(nwb_gt_label):
                    raise ValueError(f"GT has {len(df_gt)} frames, the NWB arrays {len(nwb_gt_label)}")
                for n in df_gt.columns.get_level_values(0).unique():
                    df_gt[(n, 'raw_neuron_ind_in_list')] = nwb_gt_label[:, arrays['neurons'].index(n)]
                gt_filter += ', mapped to mask labels'
            print(f"[{args.lab}/nwb] GT: {len(df_gt.columns.get_level_values(0).unique())} neurons "
                  f"({gt_filter}), {len(df_gt)} frames", flush=True)
            match_col = 'raw_neuron_ind_in_list'
        else:
            from wbfm.utils.projects.utils_redo_steps import add_metadata_to_df_raw_ind
            df_pred = add_metadata_to_df_raw_ind(df_pred, src_data.segmentation_metadata)
            # Accuracy vs GT on raw_segmentation_id level (paper recipe)
            df_gt = _load_project_gt(gt_path, project_data=src_data, project_path=project_path)
            print(f"[{args.lab}/project] GT: {len(df_gt.columns.get_level_values(0).unique())} neurons, "
                  f"{len(df_gt)} frames; pred: {len(df_pred)} frames", flush=True)
            match_col = 'raw_segmentation_id'
        from barlow_track.utils.utils_ground_truth import (pad_with_nan_rows, align_gt_pred_time_index,
                                                           match_columns_to_gt)
        # Restrict GT to the actually-evaluated time range (e.g. --max_frames):
        # without this, every unevaluated GT frame counts as a miss and
        # accuracy scales as ~(n_frames / total_frames) * true_accuracy.
        df_gt, df_pred = align_gt_pred_time_index(df_gt, df_pred)
        max_len = max(len(df_gt), len(df_pred))
        df_pred = pad_with_nan_rows(df_pred, max_len)
        df_gt = pad_with_nan_rows(df_gt, max_len)
        df_pred_r = match_columns_to_gt(df_gt, df_pred, match_col,
                                        gt_matching=getattr(args, 'gt_matching', 'nandist'))
        if 'unmatched_neuron' in df_pred_r.columns.get_level_values(0):
            # Defensive: wbfm drops these when pred has more columns than GT,
            # but a residual duplicate label would crash reindex below.
            df_pred_r = df_pred_r.drop(columns='unmatched_neuron')
        col_gt = df_gt.loc[:, (slice(None), match_col)].droplevel(1, axis=1)
        col_pr = df_pred_r.loc[:, (slice(None), match_col)].droplevel(1, axis=1)
        stats = calculate_accuracy(col_gt, col_pr)
        if getattr(args, 'save_tracks', None):
            col_all = df_pred.loc[:, (slice(None), match_col)].droplevel(1, axis=1)
            for key, df in (('gt', col_gt), ('pred_matched', col_pr), ('pred_all', col_all)):
                df.astype(float).to_hdf(args.save_tracks, key=key, mode='w' if key == 'gt' else 'a')
            print(f"[{args.lab}/{mode}] tracks written to {args.save_tracks}", flush=True)
        _fusion = {'image': None, 'position': 'add', 'attention': 'concat',
                   'posonly': 'position_only', 'trained': getattr(targs, 'fusion', None) if targs else None}.get(mode)
        train_config = None
        if mode == 'trained' and args.weights:
            # Record the exact training setup alongside the result: the
            # train_config.yaml saved next to the checkpoint (plain
            # yaml.safe_load types, so the record stays JSON-serializable).
            cfg_path = os.path.join(os.path.dirname(os.path.abspath(args.weights)),
                                    'train_config.yaml')
            if os.path.isfile(cfg_path):
                import yaml
                with open(cfg_path) as f:
                    train_config = yaml.safe_load(f)
        rec = dict(lab=args.lab, mode=mode, seed=args.seed, n_frames=n_frames,
                   max_frames=getattr(args, 'max_frames', None),
                   source=args.source,
                   project=project_path if args.source == 'project' else None,
                   gt=gt_path,
                   tag=args.tag, weights=os.path.abspath(args.weights) if args.weights else None,
                   train_config=train_config,
                   cluster=args.cluster, num_seeds=args.num_seeds,
                   label_duplicates=getattr(tracker, 'label_duplicates', None),
                   hdbscan=(dict(tracker.opt_db, prediction_data=None) if args.cluster != 'labelprop' else None),
                   duplicate_rule=(getattr(args, 'duplicate_rule', 'first') if args.cluster != 'labelprop' else None),
                   labelprop=getattr(args, 'labelprop', 'legacy'),
                   fuse_norm=bool(args.fuse_norm and mode == 'position'),
                   fusion=_fusion,
                   head_init='trained' if mode == 'trained' else 'random-backbone-only',
                   descriptor_stage=args.descriptor_stage if mode == 'trained' else None,
                   center_per_volume=bool(args.center_per_volume),
                   l2_per_volume=bool(args.l2_per_volume),
                   partial_load=getattr(tmodel, 'partial_load', None) if mode == 'trained' else None,
                   svd=getattr(args, 'svd', 'scaled'),
                   gt_matching=getattr(args, 'gt_matching', 'nandist'),
                   gt_sha=(gt_fingerprint(gt_path) if args.source == 'project' and gt_path else None),
                   crop_window=(getattr(args, 'crop_window', 'pad') if device.type == 'cuda' else 'cpu'),
                   crop_center='trunc' if args.source != 'nwb' and not _round_centers else 'round',
                   visnet_z_scale=((args.visnet_z_scale if getattr(args, 'visnet_z_scale', None) is not None
                                    else getattr(targs, 'visnet_z_scale', None)) if mode == 'trained' and targs
                                   else None),
                   visnet_z_scale_override=(getattr(args, 'visnet_z_scale', None) is not None
                                            if mode == 'trained' else None),
                   nwb_objects=(getattr(args, 'nwb_objects', 'gt') if args.source == 'nwb' else None),
                   nwb_gt_mapping=(getattr(args, 'nwb_gt_mapping', 'centroid') if nwb_all else None),
                   nwb_arrays=('by_name' if args.source == 'nwb' else None),
                   emb_path=os.path.abspath(emb_path),
                   consistency=consistency,
                   accuracy=float(stats['accuracy']),
                   misses=int(stats['total_misses']),
                   mismatches=int(stats['total_mismatches']),
                   total=int(stats['total_ground_truth']),
                   minutes=(time.time() - t0) / 60)
        # Callers that own the record's context (the in-sweep objective adds the
        # trial's losses and objective name) append their own keys here. Refuse
        # to overwrite: a silent clobber would corrupt a field the eval owns.
        for k, v in (getattr(args, 'extra_record', None) or {}).items():
            if k in rec:
                raise ValueError(f"extra_record key {k!r} would overwrite the eval's own record field")
            rec[k] = v
        log_result(rec, args.results_jsonl)
        records.append(rec)
    return records


# Bump when a code change alters the embeddings of an unchanged checkpoint and data;
# caches stored without the field count as version 1.
EMBEDDING_CACHE_VERSION = 1


def _embedding_cache_key(args):
    """What a cache must have been embedded from to be reused: the checkpoint's
    content (sha1, so a copied checkpoint still hits), the data source and the
    data it read (one lab label can name two projects), and the code version.
    The file name only carries lab, mode, tag and the embedding settings, which a
    retrain into the same trial folder keeps."""
    import hashlib
    key = dict(source=args.source, version=EMBEDDING_CACHE_VERSION)
    data = getattr(args, 'nwb', None) if args.source == 'nwb' else getattr(args, 'project', None)
    if data:
        data = os.path.normpath(os.path.abspath(data))
        key['data'] = os.path.dirname(data) if os.path.basename(data) == 'project_config.yaml' else data
    weights = getattr(args, 'weights', None)
    if weights and os.path.isfile(weights):
        h = hashlib.sha1()
        with open(weights, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        key['weights_sha1'] = h.hexdigest()
    return json.dumps(key, sort_keys=True)


def _cache_keys_agree(stored, expected):
    """Keys agree when every field both carry is equal; a field the stored key lacks
    (written before it was keyed) is not compared, except version (missing = 1)."""
    try:
        stored_d, expected_d = json.loads(stored), json.loads(expected)
    except (TypeError, ValueError):
        return stored == expected
    stored_d.setdefault('version', 1)
    return all(stored_d[k] == v for k, v in expected_d.items() if k in stored_d)


def _load_cached_embeddings(emb_path, expected_n_frames=None, expected_key=None):
    """Read a cached embedding stack, or None if it cannot be reused.

    A cache written by a killed run can be truncated (npz is a zip), and a
    cached run can cover a different number of frames than the one requested
    now (e.g. --max_frames changed between attempts). Both cases re-embed
    instead of crashing or silently tracking the wrong frames. So does a cache
    whose stored key (_embedding_cache_key) differs from expected_key; caches
    written before keys were stored are reused as before.
    """
    if not os.path.exists(emb_path):
        return None
    try:
        with np.load(emb_path, allow_pickle=True) as d:
            X = d['X']
            time_to_lin = d['time_to_lin'].item()
            lin_to_t_seg = d['lin_to_t_seg'].item()
            # Older leifer-script caches lack n_frames; fall back to frame count.
            n_frames = int(d['n_frames']) if 'n_frames' in d else len(time_to_lin)
            cache_key = str(d['cache_key']) if 'cache_key' in d else None
    except Exception as e:
        print(f"ignoring unusable embedding cache {emb_path} ({e}); re-embedding", flush=True)
        return None
    if X.size == 0:
        print(f"ignoring empty embedding cache {emb_path}; re-embedding", flush=True)
        return None
    if expected_n_frames is not None and n_frames != int(expected_n_frames):
        print(f"ignoring embedding cache {emb_path}: covers {n_frames} frames, "
              f"this run evaluates {expected_n_frames}; re-embedding", flush=True)
        return None
    if expected_key is not None and cache_key is not None and not _cache_keys_agree(cache_key, expected_key):
        print(f"ignoring embedding cache {emb_path}: embedded from {cache_key}, this run "
              f"needs {expected_key}; re-embedding", flush=True)
        return None
    print(f"[{os.path.basename(emb_path)}] loaded saved embeddings {X.shape}", flush=True)
    return X, time_to_lin, lin_to_t_seg, n_frames


def _save_embeddings(emb_path, **arrays):
    """np.savez, but atomic: a killed job must not leave a half-written cache.

    A fixed temp name (not per-pid) so repeated kills cannot accumulate stale
    100s-of-MB temporaries; os.replace then publishes the finished file.
    """
    tmp = f"{emb_path}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, emb_path)


def _same_path(a, b):
    return a is not None and b is not None and os.path.realpath(str(a)) == os.path.realpath(str(b))


def _load_project_gt(gt_path, project_data=None, project_path=None):
    """Ground-truth tracks of a project: its finished neurons, else all final_tracks.

    project_data / project_path: an already-loaded ProjectData and the path it was loaded from. When
    gt_path is that same path, it is reused instead of opened again (opening an NWB-backed project
    builds the whole pynwb object tree, about 2 min for a Zimmer recording)."""
    if project_data is not None and _same_path(gt_path, project_path):
        gt_data = project_data
    else:
        from wbfm.utils.projects.finished_project_data import ProjectData
        gt_data = ProjectData.load_final_project_data(gt_path, allow_hybrid_loading=True, verbose=0)
    df_gt = gt_data.get_final_tracks_only_finished_neurons()[0]
    if df_gt is None or df_gt.empty:
        df_gt = gt_data.final_tracks
    return df_gt


def preflight_trained_eval(project, gt=None, source='project'):
    """Check, cheaply and up front, that evaluate_trained_checkpoint can score `project`.

    The hyperparameter sweep calls this before submitting anything: inside a
    trial, a missing project or ground truth only surfaces after hours of
    training, and then identically in every trial. Raises ValueError with the
    reason; returns a one-line summary of the ground truth otherwise. Uses the
    same path resolution and GT selection as run_eval.
    """
    gt = gt if gt is not None else project
    if source == 'nwb':
        if not str(gt).endswith('.nwb'):
            raise ValueError(f"source 'nwb' needs an NWB file as ground truth, got {gt!r}")
        if not os.path.isfile(gt):
            raise ValueError(f"NWB ground truth not found: {gt}")
        return f"NWB ground truth {gt}"
    try:
        df_gt = _load_project_gt(gt)
    except Exception as e:
        raise ValueError(f"Could not load the ground-truth project {gt}: {e}") from e
    if df_gt is None or df_gt.empty:
        raise ValueError(f"Project {gt} has no ground-truth tracks (no finished neurons and "
                         f"no final_tracks), so tracking accuracy cannot be measured")
    if gt != project:
        from wbfm.utils.projects.finished_project_data import ProjectData
        try:
            ProjectData.load_final_project_data(project, allow_hybrid_loading=True, verbose=0)
        except Exception as e:
            raise ValueError(f"Could not load the project to embed, {project}: {e}") from e
    n_neurons = len(df_gt.columns.get_level_values(0).unique())
    return f"ground truth {gt}: {n_neurons} neurons, {len(df_gt)} frames"


def evaluate_trained_checkpoint(weights, project, tag, *, results_jsonl, emb_dir,
                                lab=None, gt=None, source='project', device=None,
                                cluster='labelprop', num_seeds=None, seed=0, labelprop='legacy',
                                descriptor_stage='auto', max_frames=None,
                                center_per_volume=False, l2_per_volume=False,
                                track_device='cpu', skip_embed=True, extra_record=None,
                                crop_window='pad', round_crop_centers=False, nwb_objects='gt',
                                svd='scaled', gt_matching='nandist', nwb_gt_mapping='centroid',
                                save_tracks=None, visnet_z_scale=None, hdbscan_min_cluster_size=None,
                                hdbscan_min_samples=None, duplicate_rule='first', emb_file=None):
    """Track one trained checkpoint on `project` and return its accuracy record.

    Programmatic entry point used by the hyperparameter sweep's in-job
    objective (same GPU, same Slurm allocation as the training that produced
    `weights`). `gt` defaults to `project`, i.e. the checkpoint is scored against its own
    training dataset -- the sweep must never touch a held-out dataset to score
    a trial. `track_device` defaults to 'cpu' because full-video label
    propagation does not fit next to a trained model on one GPU; embedding
    still runs on the GPU. The record is also appended to `results_jsonl` and
    the embeddings are cached in `emb_dir`, exactly as a CLI run of
    eval_accuracy.py would, so the standard benchmark runner recognizes (and
    skips) this cell.
    """
    import torch
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args = SimpleNamespace(
        lab=lab, source=source, nwb=None, project=project, gt=gt if gt is not None else project,
        max_frames=max_frames, mode='trained', weights=weights, cluster=cluster,
        num_seeds=num_seeds, seed=seed, skip_embed=skip_embed, fuse_norm=False,
        descriptor_stage=descriptor_stage, center_per_volume=center_per_volume,
        l2_per_volume=l2_per_volume, device=device, track_device=track_device,
        results_jsonl=results_jsonl, emb_dir=emb_dir, tag=tag, extra_record=extra_record,
        crop_window=crop_window, round_crop_centers=round_crop_centers, nwb_objects=nwb_objects,
        svd=svd, gt_matching=gt_matching, nwb_gt_mapping=nwb_gt_mapping, labelprop=labelprop,
        save_tracks=save_tracks, visnet_z_scale=visnet_z_scale,
        hdbscan_min_cluster_size=hdbscan_min_cluster_size, hdbscan_min_samples=hdbscan_min_samples,
        duplicate_rule=duplicate_rule, emb_file=emb_file)
    _resolve_labelprop(args)
    _check_args(args)
    return run_eval(args)[-1]


def main():
    run_eval(_parse_args())


def _rows_for_names(project_data, t, names, name_to_seg):
    from barlow_track.utils.data_loading import _single_time_metadata
    row_data, col_names = _single_time_metadata(project_data, t)
    import pandas as pd
    mdata = pd.DataFrame(dict(zip(col_names, row_data)))
    out = []
    for n in names:
        seg = name_to_seg[n]
        row = mdata[mdata['raw_segmentation_id'] == seg].iloc[0]
        out.append(row)
    return out


if __name__ == '__main__':
    main()
