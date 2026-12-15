"""Small checks for both methods using the same wbfm benchmark driver."""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from barlow_track.scripts.scratch.wbfm_tracker_baseline import run_wbfm_tracker as run


def test_fixed_trials_and_labels():
    from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
    assert len(set(run.ALL)) == 13
    for label in run.ALL:
        assert label in DATASETS
        r = 'round_sens_recipe_reps_samuel_185' if label == 'samuel_185' else 'round_shared_v1'
        trial = 0 if label == 'samuel_185' else 59
        assert run.reference_tracks(label).endswith(f'{r}/tracks_v2/{r}_trial{trial}_{label}.h5')
        tail = 'trial_0' if not trial else 'trial_59/' + label.replace('stardist_paper', 'stardist_strict')
        assert run.paper_checkpoint(label).endswith(f'{r}/{tail}/resnet50.pth')


def _project(tmp_path):
    import wbfm
    cfg = tmp_path / 'project_config.yaml'
    cfg.touch()
    rel = '2-training_data/training_data_config.yaml'
    (tmp_path / rel).parent.mkdir()
    shutil.copyfile(Path(wbfm.__file__).parent / 'new_project_defaults' / rel, tmp_path / rel)
    run._mark(str(tmp_path), 'created')
    return str(cfg), tmp_path / rel


def test_fresh_config_and_resume_guard(tmp_path):
    cfg, training = _project(tmp_path)
    run.configure_tracker(cfg, 'flavell', True)
    conf = yaml.safe_load(training.read_text())
    assert conf['tracker_params']['use_barlow_network']
    assert conf['tracker_params']['encoder_opt'] == dict(network_path=run.paper_checkpoint('flavell'),
                                                        use_projection_space=False)
    pairs = conf['pairwise_matching_params']
    assert not pairs['use_superglue'] and not pairs['add_affine_to_candidates']
    run._mark(str(tmp_path), run.STEPS[0][0] + '.done')
    run.configure_tracker(cfg, 'flavell', True)
    with pytest.raises(ValueError, match='settings changed'):
        run.configure_tracker(cfg, 'zimmer_1128', True)
    with pytest.raises(ValueError, match='SuperGlue'):
        run.configure_tracker(cfg, 'flavell', False)


def test_never_adopt_superglue_frames(tmp_path):
    cfg, training = _project(tmp_path)
    old = training.read_bytes()
    run._mark(str(tmp_path), run.STEPS[0][0] + '.done')
    with pytest.raises(ValueError, match='refusing'):
        run.configure_tracker(cfg, 'samuel', True)
    assert training.read_bytes() == old


@pytest.mark.parametrize('label', ['samuel', 'leifer_stardist_paper'])
def test_scoring_and_summary_match_baseline(monkeypatch, tmp_path, label):
    gt = pd.DataFrame({'a': [12., 73.], 'b': [52., 47.]}, index=[0., 2.])
    ref = tmp_path / 'ref.h5'
    gt.to_hdf(ref, 'gt')
    # Deliberately different neuron order, mask labels, row indices and time indices.
    df = pd.DataFrame({('X', 'raw_segmentation_id'): [52, 4, 47],
                       ('Y', 'raw_segmentation_id'): [12, 8, 77],
                       ('X', 'raw_neuron_ind_in_list'): [1, 0, 0]})
    df.to_hdf(tmp_path / 'final.h5', 'combined')
    monkeypatch.setattr(run, 'reference_tracks', lambda _: str(ref))
    monkeypatch.setattr(run, 'final_tracks_file', lambda _: str(tmp_path / 'final.h5'))
    if label.startswith('leifer'):
        from barlow_track.scripts.paper_scripts.revision import leifer_full_points
        def full(path):
            assert pd.read_hdf(path, 'pred_all').shape == (3, 2)
            return 3, 5
        monkeypatch.setattr(leifer_full_points, '_scorer', lambda: full)
    for barlow in (False, True):
        rec = run.score('cfg', label, str(tmp_path), barlow)
        assert rec['gt_matching'] == ('gt_valid' if label.startswith('leifer') else 'nandist')
        assert rec['accuracy'] == .75 and rec['total'] == 4
        pd.testing.assert_frame_equal(pd.read_hdf(rec['tracks'], 'gt'), gt)
        assert pd.read_hdf(rec['tracks'], 'pred_matched')['a'].tolist() == [12, 77]
        rec.update(tag=run.tag_for(label, barlow), dataset=label)
        jsonl = run.results_path(tmp_path, barlow)
        run.append_record(jsonl, dict(rec, accuracy=0.))
        run.append_record(jsonl, rec)
        table = run.summary([label], tmp_path, barlow)
        assert table.paper_percent.iloc[0] == (60 if label.startswith('leifer') else 75)
        with pytest.raises(ValueError, match='no completed score'):
            run.summary([label, 'zimmer_1128'], tmp_path, barlow)
    assert len(list((tmp_path / 'tracks').glob('*.h5'))) == 2


@pytest.mark.skipif(os.environ.get('CHECK_TRACKLET_WEIGHTS') != '1', reason='requires mounted paper checkpoints')
@pytest.mark.parametrize('label', run.ALL)
def test_paper_forward(label):
    """Read-only integration check with actual weights and two synthetic detections."""
    from barlow_track.utils.utils_tracking import get_target_size_from_args
    from barlow_track.utils.barlow import load_barlow_model
    from wbfm.utils.neuron_matching.class_reference_frame import ReferenceFrame
    run.check_inputs(label, True)
    device, model, args = load_barlow_model(run.paper_checkpoint(label))
    assert not getattr(model, 'partial_load', None) and model.pos_encoder == 'visnet'
    target = get_target_size_from_args(args)
    assert tuple(target) == (16 if label.startswith('flavell') else 8, 64, 64)
    video = np.random.default_rng(42).integers(0, 500, (16, 96, 96), dtype=np.uint16)
    frame = ReferenceFrame(neuron_locs=np.array([[7., 35., 34.], [8., 50., 42.]]), _raw_data=video)
    frame.encode_neurons_using_3d_network(model.eval(), device, target_sz=target, use_projection_space=False)
    assert frame.all_features.shape == (2, args.embedding_dim)
    assert np.isfinite(frame.all_features).all()
