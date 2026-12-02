import pytest

from barlow_track.scripts.scratch.gt_free_proxy.rescore_round import cell_kwargs, relabel_cell

SD = '/data/leifer_stardist'
DATASETS = {
    'leifer_stardist_strict': dict(source='project', project=SD, gt=SD + '_strictgt'),
    'leifer_stardist_paper': dict(source='project', project=SD, gt=SD + '_papergt', gt_matching='gt_valid'),
    'other': dict(source='project', project='/data/other', gt='/data/other_gt'),
}


def _rec(**kw):
    rec = dict(lab='leifer_stardist_strict', source='project', project=SD + '/project_config.yaml',
               gt=SD + '_strictgt', tag='round_shared_v1_trial59r2_leifer_stardist_strict', weights='/w.pth',
               accuracy=0.94, seed=0, svd='scaled', gt_matching='nandist', crop_window='slide', crop_center='trunc',
               emb_path='/cache/emb_leifer_stardist_strict_trained_slide_round_shared_v1_trial59r2_leifer_stardist_strict.npz')
    rec.update(kw)
    return rec


def test_relabel_swaps_label_gt_matching_and_reads_the_old_cache():
    tag, kw = relabel_cell(_rec(), 'leifer_stardist_strict', 'leifer_stardist_paper', DATASETS)
    assert tag == 'round_shared_v1_trial59r2_leifer_stardist_paper'
    assert kw['lab'] == 'leifer_stardist_paper'
    assert kw['gt'] == SD + '_papergt'
    assert kw['gt_matching'] == 'gt_valid'
    assert kw['emb_file'] == _rec()['emb_path']
    assert 'visnet_z_scale' not in kw
    # everything else is the recorded evaluation
    same = {k: v for k, v in cell_kwargs(_rec()).items() if k not in ('lab', 'gt_matching')}
    assert {k: kw[k] for k in same} == same


def test_relabel_passes_a_recorded_z_scale_override():
    rec = _rec(tag='transfer_t59_flavell_on_leifer_stardist_strict', visnet_z_scale=4.65, visnet_z_scale_override=True)
    tag, kw = relabel_cell(rec, 'leifer_stardist_strict', 'leifer_stardist_paper', DATASETS)
    assert tag == 'transfer_t59_flavell_on_leifer_stardist_paper'
    assert kw['visnet_z_scale'] == 4.65


def test_relabel_refuses_another_project_or_label():
    with pytest.raises(ValueError, match='cannot be reused'):
        relabel_cell(_rec(), 'leifer_stardist_strict', 'other', DATASETS)
    with pytest.raises(ValueError, match='not a cell'):
        relabel_cell(_rec(lab='samuel'), 'leifer_stardist_strict', 'leifer_stardist_paper', DATASETS)
