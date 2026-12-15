"""Frame descriptors shared by evaluation and the wbfm tracklet pipeline."""


def trained_stage_embeddings(tmodel, crops, kpts, stage, device, chunk=32):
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
