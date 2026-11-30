"""Sweep objective: tracking accuracy in Ax's objective slot.

Covers the pieces of scripts/optimize_hyperparameters.py that decide WHAT Ax
optimizes and WHAT a finished trial leaves on disk:

  * failed trials and the loss/accuracy direction (a failed trial is marked
    FAILED in Ax, never scored, and Ax must not be asked to minimize an
    accuracy), plus the stop after repeated failures and the preflight,
  * that a template without `objective` behaves exactly like before,
  * that the in-sweep record tag is the one the cross-dataset benchmark
    deduplicates on, so a post-sweep benchmark skips instead of re-embedding,
  * that the eval is called with the trial's OWN project for both crops and
    ground truth, and that a trial without a checkpoint is never tracked,
  * the embedding-cache rules that make a killed sweep resumable.
"""
import json
import os
import shutil

import numpy as np
import pytest

from barlow_track.scripts import optimize_hyperparameters as oh
from barlow_track.scripts import eval_accuracy as ea
from barlow_track.utils.utils_ground_truth import read_results_by_tag, record_tag


# --------------------------------------------------------------------------
# Objective direction and failure values
# --------------------------------------------------------------------------

def test_accuracy_objective_is_a_maximization():
    """Ax is told minimize=False, and real accuracies are reported unnegated.

    Sign-flipping the score while ALSO telling Ax to maximize it would silently
    rank the worst checkpoint first, so the readable value is what goes in.
    """
    assert oh.objective_value(0.42) == pytest.approx(0.42)
    assert oh.objective_value(0.0) < oh.objective_value(1.0)


@pytest.mark.parametrize('bad', [None, float('nan'), float('inf'), float('-inf'), 'oops'])
def test_unusable_scores_are_failures_not_values(bad):
    """No finite stand-in: a -1e6 outlier would flatten every real accuracy in the GP."""
    assert oh.objective_value(bad) is None
    assert oh.trial_failed({'result': oh.objective_value(bad)})


def test_trial_failed_only_for_unusable_results():
    assert not oh.trial_failed({'result': 0.3})
    assert oh.trial_failed({'result': None})
    assert oh.trial_failed(None)


def test_failed_trial_is_left_out_of_the_fit():
    """A FAILED trial contributes no data; a completed one does."""
    from ax.service.ax_client import AxClient
    client = AxClient()
    oh.create_sweep_experiment(client, [{'name': 'lr', 'type': 'range', 'bounds': [0.1, 1.0]}],
                               accuracy_objective=True)
    trials, _ = client.get_next_trials(max_trials=2)
    good, bad = sorted(trials)
    client.complete_trial(good, raw_data={'result': (0.6, 0.0)})
    oh.log_trial_failure(client, bad)
    assert client.experiment.trials[bad].status.is_failed
    df = client.experiment.fetch_data().df
    assert set(df.trial_index) == {good}


def test_grid_sweep_candidate_trials_can_be_failed():
    """Grid sweeps make trials with experiment.new_trial(), which Ax leaves CANDIDATE."""
    from ax.core.arm import Arm
    client = _ax_client()
    trial = client.experiment.new_trial()
    trial.add_arm(Arm(parameters={'lr': 0.5}))
    assert trial.status.is_candidate
    oh.log_trial_failure(client, trial.index)
    assert client.experiment.trials[trial.index].status.is_failed


def test_consecutive_failures_stop_the_sweep_and_a_success_resets_them():
    guard = oh.ConsecutiveFailureGuard(3)
    assert [guard.record(f) for f in (True, True, False, True, True)] == [False] * 5
    assert guard.record(True), "third failure in a row"


@pytest.mark.parametrize('setting', [0, None])
def test_consecutive_failure_stop_can_be_disabled_or_defaulted(setting):
    guard = oh.ConsecutiveFailureGuard(setting)
    results = [guard.record(True) for _ in range(oh.DEFAULT_MAX_CONSECUTIVE_FAILURES)]
    if setting == 0:
        assert not any(results)
    else:
        assert results[-1] and not any(results[:-1])


# --------------------------------------------------------------------------
# Preflight: config errors surface before any trial trains
# --------------------------------------------------------------------------

class _FakeProject:
    def __init__(self, finished, final):
        self._finished, self.final_tracks = finished, final

    def get_final_tracks_only_finished_neurons(self):
        return self._finished, None


def _patch_project(monkeypatch, project=None, error=None):
    from wbfm.utils.projects.finished_project_data import ProjectData

    def load(path, **kwargs):
        if error is not None:
            raise error
        return project
    monkeypatch.setattr(ProjectData, 'load_final_project_data', staticmethod(load))


def _gt_df():
    import pandas as pd
    cols = pd.MultiIndex.from_product([['neuron_001', 'neuron_002'], ['raw_segmentation_id']])
    return pd.DataFrame(np.ones((5, 2)), columns=cols)


def test_preflight_passes_for_a_project_with_ground_truth(monkeypatch):
    _patch_project(monkeypatch, _FakeProject(_gt_df(), None))
    assert '2 neurons, 5 frames' in ea.preflight_trained_eval('/p/project_config.yaml')


def test_preflight_falls_back_to_final_tracks_like_the_eval(monkeypatch):
    import pandas as pd
    _patch_project(monkeypatch, _FakeProject(pd.DataFrame(), _gt_df()))
    assert '2 neurons' in ea.preflight_trained_eval('/p/project_config.yaml')


def test_preflight_rejects_a_project_without_ground_truth(monkeypatch):
    import pandas as pd
    _patch_project(monkeypatch, _FakeProject(pd.DataFrame(), None))
    with pytest.raises(ValueError, match='no ground-truth tracks'):
        ea.preflight_trained_eval('/p/project_config.yaml')


def test_preflight_rejects_an_unloadable_project(monkeypatch):
    _patch_project(monkeypatch, error=FileNotFoundError('no such project'))
    with pytest.raises(ValueError, match='no such project'):
        ea.preflight_trained_eval('/p/project_config.yaml')


def test_preflight_nwb_source_needs_an_existing_nwb(tmp_path):
    with pytest.raises(ValueError, match='NWB file'):
        ea.preflight_trained_eval('/p/project_config.yaml', source='nwb')
    with pytest.raises(ValueError, match='not found'):
        ea.preflight_trained_eval(str(tmp_path / 'x.nwb'), source='nwb')
    nwb = tmp_path / 'x.nwb'
    nwb.write_bytes(b'')
    assert 'NWB' in ea.preflight_trained_eval(str(nwb), source='nwb')


# --------------------------------------------------------------------------
# Template parsing
# --------------------------------------------------------------------------

def test_template_without_objective_key_is_the_historical_loss_sweep():
    objective, label, kwargs = oh.resolve_objective({})
    assert objective == 'loss'
    assert label is None
    # Same eval defaults as the benchmark runner, so nothing downstream changes.
    assert kwargs['num_seeds'] == 25 and kwargs['seed'] == 0
    assert kwargs['cluster'] == 'labelprop' and kwargs['descriptor_stage'] == 'auto'
    assert kwargs['max_frames'] is None


def test_template_objective_accuracy_reads_dataset_and_knobs():
    objective, label, kwargs = oh.resolve_objective({
        'objective': 'accuracy', 'objective_dataset': 'zimmer_1128',
        'objective_num_seeds': 10, 'objective_max_frames': 60})
    assert objective == 'accuracy'
    assert label == 'zimmer_1128' and kwargs['lab'] == 'zimmer_1128'
    assert kwargs['num_seeds'] == 10 and kwargs['max_frames'] == 60


def test_objective_dataset_defaults_to_a_label_no_benchmark_knows():
    """Unset label must not silently claim a benchmark cell it never evaluated."""
    from barlow_track.scripts.multiproject_scripts import run_trials_on_all_ground_truth as bench
    objective, label, _ = oh.resolve_objective({'objective': 'accuracy'})
    assert objective == 'accuracy'
    assert label not in bench.DATASETS


def test_filtered_gt_dataset_requires_its_gt_matching():
    """leifer_stardist_paper NaNs screened clicks; scoring it with nandist would count them as errors."""
    base = {'objective': 'accuracy', 'objective_dataset': 'leifer_stardist_paper'}
    with pytest.raises(ValueError, match='objective_gt_matching: gt_valid'):
        oh.resolve_objective(base)
    _, label, kwargs = oh.resolve_objective({**base, 'objective_gt_matching': 'gt_valid'})
    assert label == 'leifer_stardist_paper' and kwargs['gt_matching'] == 'gt_valid'


def test_unknown_objective_is_rejected():
    with pytest.raises(ValueError, match='Unknown objective'):
        oh.resolve_objective({'objective': 'iou'})


# --------------------------------------------------------------------------
# Record tags: the contract with the cross-dataset benchmark
# --------------------------------------------------------------------------

def test_sweep_record_tag_is_the_tag_the_benchmark_skips_on(tmp_path):
    """The whole point of writing standard records: the benchmark dedups by tag."""
    from barlow_track.scripts.multiproject_scripts import run_trials_on_all_ground_truth as bench
    sweep = tmp_path / 'round_bayes_zimmer'
    sweep.mkdir()
    for trial_num in (0, 7):
        for dataset in ('zimmer_1128', 'samuel'):
            tag = oh.record_tag(str(sweep), trial_num, dataset)
            assert tag == f'round_bayes_zimmer_trial{trial_num}_{dataset}'
    # What the sweep wrote, as the benchmark reads it.
    results_jsonl = str(sweep / 'exp_results.jsonl')
    with open(results_jsonl, 'w') as f:
        for trial_num in (0, 7):
            for dataset in ('zimmer_1128', 'samuel'):
                f.write(json.dumps(dict(tag=oh.record_tag(str(sweep), trial_num, dataset),
                                        accuracy=0.5)) + '\n')
    already = bench.recorded_tags(results_jsonl)
    # Every cell the sweep evaluated is already covered -> nothing left to run.
    for trial_num in (0, 7):
        for dataset in ('zimmer_1128', 'samuel'):
            assert oh.record_tag(str(sweep), trial_num, dataset) in already


def test_record_tag_normalizes_trailing_slash():
    assert (record_tag('/a/b/sweep/', 2, 'leifer')
            == record_tag('/a/b/sweep', 2, 'leifer') == 'sweep_trial2_leifer')


# --------------------------------------------------------------------------
# The in-sweep eval: which project, which tag, which paths
# --------------------------------------------------------------------------

def _fake_trial(tmp_path, with_checkpoint=True, n=3):
    trial_dir = tmp_path / 'sweep' / f'trial_{n}'
    (trial_dir / 'log').mkdir(parents=True)
    (trial_dir / 'checkpoints').mkdir()
    if with_checkpoint:
        (trial_dir / 'resnet50.pth').write_bytes(b'not really a checkpoint')
    with open(trial_dir / 'log' / 'stats.json', 'w') as f:
        json.dump([dict(epoch=1, val_loss=0.25), dict(epoch=2, test_loss=0.5)], f)
    return trial_dir


def test_measure_tracking_accuracy_scores_the_trials_own_project(tmp_path, monkeypatch):
    trial_dir = _fake_trial(tmp_path)
    calls = {}

    def fake_eval(**kwargs):
        calls.update(kwargs)
        return dict(accuracy=0.375, n_frames=1667, total=206701, minutes=37.5)

    monkeypatch.setattr(oh, 'evaluate_trained_checkpoint', fake_eval)
    args = type('Args', (), dict(project_dir=str(trial_dir),
                                 project_path='/data/my_project/project_config.yaml'))()
    acc = oh.measure_tracking_accuracy(
        args, dict(test_loss=0.5, test_loss_transpose=0.25), str(tmp_path / 'sweep'),
        'zimmer_1128', 'accuracy',
        str(tmp_path / 'sweep' / 'exp_results.jsonl'), str(tmp_path / 'sweep' / 'emb_cache'),
        dict(lab='zimmer_1128', source='project', cluster='labelprop', num_seeds=25, seed=0,
             descriptor_stage='auto', max_frames=None, center_per_volume=False,
             l2_per_volume=False))
    assert acc == pytest.approx(0.375)
    # Crops AND ground truth come from the training project: no test dataset can
    # be reached, because project_path is the only path passed in.
    assert calls['project'] == calls['gt'] == '/data/my_project/project_config.yaml'
    assert calls['weights'] == str(trial_dir / 'resnet50.pth')
    assert calls['tag'] == f'sweep_trial3_zimmer_1128'
    # Records and embeddings go where the benchmark runner looks for them.
    assert calls['results_jsonl'] == str(tmp_path / 'sweep' / 'exp_results.jsonl')
    assert calls['emb_dir'] == str(tmp_path / 'sweep' / 'emb_cache')
    # Losses travel with the accuracy as diagnostics.
    assert calls['extra_record']['test_loss'] == pytest.approx(0.5)
    assert calls['extra_record']['val_loss'] == pytest.approx(0.25)


def test_objective_gt_swaps_in_another_gt_of_the_training_recording(tmp_path, monkeypatch):
    """Flavell: the training recording, scored against its NWB GT (and embedded from it with source nwb)."""
    trial_dir = _fake_trial(tmp_path)
    calls = {}
    monkeypatch.setattr(oh, 'evaluate_trained_checkpoint',
                        lambda **kw: calls.update(kw) or dict(accuracy=0.5, n_frames=10, total=10, minutes=1.0))
    nwb = '/data/flavell/flavell_data.nwb'
    _, label, kwargs = oh.resolve_objective({'objective': 'accuracy', 'objective_dataset': 'flavell',
                                             'objective_source': 'nwb', 'objective_gt': nwb})
    args = type('Args', (), dict(project_dir=str(trial_dir), project_path='/data/flavell/project_config.yaml'))()
    oh.measure_tracking_accuracy(args, {}, str(tmp_path / 'sweep'), label, 'accuracy', 'r.jsonl', 'emb', kwargs)
    assert calls['project'] == '/data/flavell/project_config.yaml' and calls['gt'] == nwb
    assert calls['source'] == 'nwb'
    settings = oh.objective_record_settings(kwargs, {'project_path': args.project_path})
    assert settings['gt'] == nwb and settings['nwb_objects'] == 'gt'
    # Unset: the training project, as before
    _, _, kwargs = oh.resolve_objective({'objective': 'accuracy', 'objective_dataset': 'zimmer_1128'})
    assert kwargs['gt'] is None
    assert oh.objective_record_settings(kwargs, {'project_path': '/p.yaml'})['gt'] == '/p.yaml'


def test_objective_can_track_every_nwb_detection(tmp_path, monkeypatch):
    """Leifer re-export: every detection, GT mapped by segmentation id; default stays GT objects."""
    trial_dir = _fake_trial(tmp_path)
    calls = {}
    monkeypatch.setattr(oh, 'evaluate_trained_checkpoint',
                        lambda **kw: calls.update(kw) or dict(accuracy=0.5, n_frames=10, total=10, minutes=1.0))
    _, label, kwargs = oh.resolve_objective({'objective': 'accuracy', 'objective_dataset': 'leifer_reexport',
                                             'objective_source': 'nwb', 'objective_gt': '/l.nwb',
                                             'objective_nwb_objects': 'all',
                                             'objective_nwb_gt_mapping': 'segmentation_id'})
    args = type('Args', (), dict(project_dir=str(trial_dir), project_path='/l/project_config.yaml'))()
    oh.measure_tracking_accuracy(args, {}, str(tmp_path / 'sweep'), label, 'accuracy', 'r.jsonl', 'emb', kwargs)
    assert calls['nwb_objects'] == 'all' and calls['nwb_gt_mapping'] == 'segmentation_id'
    settings = oh.objective_record_settings(kwargs, {'project_path': args.project_path})
    assert settings['nwb_objects'] == 'all' and settings['nwb_gt_mapping'] == 'segmentation_id'
    _, _, kwargs = oh.resolve_objective({'objective': 'accuracy', 'objective_source': 'nwb', 'objective_gt': '/l.nwb'})
    settings = oh.objective_record_settings(kwargs, {'project_path': '/p.yaml'})
    assert settings['nwb_objects'] == 'gt' and settings['nwb_gt_mapping'] is None


def test_trial_without_checkpoint_is_never_tracked(tmp_path, monkeypatch):
    """A crashed trial saves no checkpoint; tracking it would waste an hour."""
    trial_dir = _fake_trial(tmp_path, with_checkpoint=False)
    monkeypatch.setattr(oh, 'evaluate_trained_checkpoint',
                        lambda **kw: pytest.fail("must not track a trial with no checkpoint"))
    args = type('Args', (), dict(project_dir=str(trial_dir), project_path='/p/project_config.yaml'))()
    with pytest.raises(FileNotFoundError, match='did not finish training'):
        oh.measure_tracking_accuracy(args, dict(test_loss=float('inf')), str(tmp_path / 'sweep'),
                                     'zimmer_1128', 'accuracy', 'r.jsonl', 'emb',
                                     dict(lab='zimmer_1128'))


def test_nonfinite_losses_do_not_reach_the_record_as_nan(tmp_path, monkeypatch):
    """JSON has no NaN: an inf loss must be recorded as null, not poison the file."""
    trial_dir = _fake_trial(tmp_path)
    captured = {}
    monkeypatch.setattr(oh, 'evaluate_trained_checkpoint',
                        lambda **kw: captured.update(kw) or dict(accuracy=0.1, n_frames=10,
                                                                 total=10, minutes=1.0))
    args = type('Args', (), dict(project_dir=str(trial_dir), project_path='/p/project_config.yaml'))()
    oh.measure_tracking_accuracy(args, dict(test_loss=float('inf')), str(tmp_path / 'sweep'),
                                 'zimmer_1128', 'accuracy', 'r.jsonl', 'emb',
                                 dict(lab='zimmer_1128'))
    assert captured['extra_record']['test_loss'] is None
    assert captured['extra_record']['val_loss'] == pytest.approx(0.25)


def test_experiment_minimizes_loss_and_maximizes_accuracy():
    """The direction lives in the experiment, not in a flipped score."""
    from ax.service.ax_client import AxClient
    params = [{'name': 'lr', 'type': 'range', 'bounds': [0.1, 1.0]}]
    for accuracy_objective, minimize in ((False, True), (True, False)):
        client = AxClient()
        oh.create_sweep_experiment(client, params, accuracy_objective)
        objective = client.experiment.optimization_config.objective
        assert isinstance(objective.minimize, bool)
        assert objective.minimize is minimize


def test_staged_round_templates_create_an_experiment_and_resume():
    """Every staged round's grid must reach Ax (a float/string choice did not), and a finished
    trial of each value must attach again on resume."""
    pytest.importorskip('ax')
    import glob
    import yaml
    from ax.service.ax_client import AxClient
    templates = sorted(glob.glob(os.path.join(os.path.dirname(oh.__file__), 'scratch', 'round_*',
                                              'hyperparameter_search_template.yaml')))
    assert templates
    for path in templates:
        params = yaml.safe_load(open(path))['hyperparameters']
        client = AxClient()
        oh.create_sweep_experiment(client, params, accuracy_objective=True)
        def vals(q):  # choice values, or a range's two ends
            return q['values'] if 'values' in q else q['bounds']
        for p in params:
            for v in vals(p):
                config = oh.expand_dotted_params({**{q['name']: vals(q)[0] for q in params}, p['name']: v})
                oh._attach_trial(client, {**config, 'project_dir': '/sweep/trial_0'})


# --------------------------------------------------------------------------
# Attaching finished trials to Ax (the resume path)
# --------------------------------------------------------------------------

def _ax_client():
    pytest.importorskip('ax')
    from ax.service.ax_client import AxClient
    client = AxClient()
    client.create_experiment(name='test', parameters=[{'name': 'lr', 'type': 'range',
                                                        'bounds': [0.1, 1.0]}])
    return client


def test_attach_trial_returns_an_integer_index_and_keeps_the_config():
    """Ax >= 0.3 returns (parameterization, index) and read-only run_metadata."""
    client = _ax_client()
    config = {'lr': 0.5, 'project_dir': '/sweep/trial_0', 'backbone_kwargs': {'f_maps': 4}}
    index = oh._attach_trial(client, config)
    assert isinstance(index, int), "callers index the experiment with this"
    trial = client.experiment.trials[index]
    assert trial.run_metadata['project_dir'] == '/sweep/trial_0'
    assert trial.run_metadata['backbone_kwargs'] == {'f_maps': 4}
    # Still pending: the score arrives later (from the eval-only job).
    assert not str(trial.status).endswith('COMPLETED')
    client.complete_trial(index, raw_data={'result': (0.25, 0.0)})
    assert str(client.experiment.trials[index].status).endswith('COMPLETED')


def test_attach_prior_trial_completes_with_the_accuracy():
    from ax.service.ax_client import AxClient
    client = AxClient()
    oh.create_sweep_experiment(client, [{'name': 'lr', 'type': 'range', 'bounds': [0.1, 1.0]}],
                               accuracy_objective=True)
    index = oh.attach_prior_trial_to_ax_client(client, {'lr': 0.5}, 0.42)
    df = client.experiment.fetch_data().df
    assert float(df.loc[df.trial_index == index, 'mean'].iloc[0]) == pytest.approx(0.42)
    # get_best_parameters hands back ({metric: mean}, {metric: sem}) in Ax 0.3.
    assert oh.objective_mean(client.get_best_parameters()[1]) == pytest.approx(0.42)


def test_resumed_priors_and_fresh_trials_share_one_variance_shape():
    """Resumed priors must complete with the same (SEM-free) shape as fresh
    trials: mixing known-variance with unknown-variance arms makes the BoTorch
    fit fail with 'Mix of known and unknown variances' (round_flavell relaunch)."""
    from ax.service.ax_client import AxClient
    client = AxClient()
    oh.create_sweep_experiment(client, [{'name': 'lr', 'type': 'range', 'bounds': [0.1, 1.0]}],
                               accuracy_objective=True)
    prior = oh.attach_prior_trial_to_ax_client(client, {'lr': 0.5}, 0.42)
    fresh, _ = client.get_next_trials(max_trials=1)
    fresh = next(iter(fresh))
    client.complete_trial(fresh, raw_data={'result': 0.51})
    df = client.experiment.fetch_data().df
    assert set(df.trial_index) == {prior, fresh}
    assert df['sem'].isna().all(), "every arm unknown-variance, or BoTorch refuses to fit"


def test_attach_prior_trial_rejects_nonfinite_scores():
    client = _ax_client()
    for bad in (None, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='Non-finite'):
            oh.attach_prior_trial_to_ax_client(client, {'lr': 0.5}, bad)


# --------------------------------------------------------------------------
# Tracking device (the OOM this setting exists for)
# --------------------------------------------------------------------------

def test_track_device_defaults_follow_the_embed_device():
    torch = pytest.importorskip('torch')
    args = type('A', (), dict(track_device='embed_device'))()
    assert ea.resolve_track_device(args, torch.device('cuda')) == torch.device('cuda')
    # None is the tracker's "keep it on the CPU" value.
    assert ea.resolve_track_device(args, torch.device('cpu')) is None


def test_track_device_cpu_keeps_full_video_graphs_off_the_gpu():
    """Full-video kNN graphs OOM a 12 GB GPU next to the trained model."""
    torch = pytest.importorskip('torch')
    args = type('A', (), dict(track_device='cpu'))()
    assert ea.resolve_track_device(args, torch.device('cuda')) is None


def test_track_device_cuda_falls_back_when_cuda_is_absent(monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    args = type('A', (), dict(track_device='cuda'))()
    assert ea.resolve_track_device(args, torch.device('cpu')) is None


def test_sweep_defaults_objective_tracking_to_the_trial_gpu():
    # In-job evals track on the trial's GPU with training-like (sliding) GPU crops; a CPU-only eval
    # job, or an explicit objective_track_device, tracks on CPU
    _, _, kwargs = oh.resolve_objective({'objective': 'accuracy'})
    assert kwargs['track_device'] == 'cuda'
    assert kwargs['crop_window'] == 'slide'
    _, _, kwargs = oh.resolve_objective({'objective': 'accuracy', 'objective_cpu_job': True})
    assert kwargs['track_device'] == 'cpu'
    _, _, kwargs = oh.resolve_objective({'objective': 'accuracy', 'objective_track_device': 'cpu'})
    assert kwargs['track_device'] == 'cpu'


# --------------------------------------------------------------------------
# Resume: reading records back, and the embedding cache
# --------------------------------------------------------------------------

def test_read_results_by_tag_keeps_the_latest_record_per_tag(tmp_path):
    path = tmp_path / 'exp_results.jsonl'
    with open(path, 'w') as f:
        f.write(json.dumps(dict(tag='sweep_trial0_zimmer_1128', accuracy=0.10)) + '\n')
        f.write(json.dumps(dict(tag='sweep_trial0_zimmer_1128', accuracy=0.42)) + '\n')
        # A kill mid-append leaves a line with no trailing newline, so the NEXT
        # append continues it and both are unparseable. Dropping them is the
        # safe direction: the reader re-runs those cells, it never misreads one.
        f.write('{"tag": "sweep_trial1_zimmer_1128", "accur')
        f.write(json.dumps(dict(tag='sweep_trial2_zimmer_1128', accuracy=0.3)) + '\n')
        f.write(json.dumps(dict(tag='sweep_trial3_zimmer_1128', accuracy=0.2)) + '\n')
    records = read_results_by_tag(str(path))
    assert set(records) == {'sweep_trial0_zimmer_1128', 'sweep_trial3_zimmer_1128'}
    assert records['sweep_trial0_zimmer_1128']['accuracy'] == pytest.approx(0.42)


    # The benchmark's skip set comes from the same reader, so the two agree.
    from barlow_track.scripts.multiproject_scripts import run_trials_on_all_ground_truth as bench
    assert bench.recorded_tags(str(path)) == set(records)


def test_read_results_by_tag_missing_file_is_empty(tmp_path):
    assert read_results_by_tag(str(tmp_path / 'nope.jsonl')) == {}


def test_truncated_embedding_cache_is_re_embedded_not_tracked(tmp_path):
    """kill -9 during np.savez leaves a partial zip; it must not be trusted."""
    emb = tmp_path / 'emb_zimmer_trained_sweep_trial0.npz'
    emb.write_bytes(b'PK\x03\x04 truncated')
    assert ea._load_cached_embeddings(str(emb)) is None


def test_embedding_cache_of_the_wrong_length_is_re_embedded(tmp_path):
    emb = str(tmp_path / 'emb.npz')
    ea._save_embeddings(emb, X=np.zeros((4, 3), dtype=np.float32),
                        time_to_lin={0: [0, 1], 1: [2, 3]}, lin_to_t_seg={}, n_frames=2)
    assert ea._load_cached_embeddings(emb, expected_n_frames=2) is not None
    # A re-run with a different --max_frames must not track the wrong frames.
    assert ea._load_cached_embeddings(emb, expected_n_frames=60) is None


def test_embedding_cache_from_another_checkpoint_is_re_embedded(tmp_path):
    """A retrain into the same trial folder keeps lab, mode and tag, so the
    file name alone would reuse the old checkpoint's embeddings."""
    from types import SimpleNamespace
    w = tmp_path / 'resnet50.pth'
    w.write_bytes(b'first checkpoint')
    args = SimpleNamespace(source='project', weights=str(w))
    key_old = ea._embedding_cache_key(args)
    emb = str(tmp_path / 'emb.npz')
    ea._save_embeddings(emb, X=np.zeros((4, 3), dtype=np.float32),
                        time_to_lin={0: [0, 1], 1: [2, 3]}, lin_to_t_seg={}, n_frames=2,
                        cache_key=key_old)
    assert ea._load_cached_embeddings(emb, expected_n_frames=2, expected_key=key_old) is not None
    copied = tmp_path / 'copy.pth'
    copied.write_bytes(w.read_bytes())
    assert ea._embedding_cache_key(SimpleNamespace(source='project', weights=str(copied))) == key_old
    w.write_bytes(b'retrained checkpoint')
    key_new = ea._embedding_cache_key(args)
    assert key_new != key_old
    assert ea._load_cached_embeddings(emb, expected_n_frames=2, expected_key=key_new) is None
    assert ea._embedding_cache_key(SimpleNamespace(source='nwb', weights=str(copied))) != key_old


def test_embedding_cache_without_a_key_is_reused(tmp_path):
    """Caches written before keys were stored keep reproducing recorded scores."""
    emb = str(tmp_path / 'emb.npz')
    ea._save_embeddings(emb, X=np.zeros((4, 3), dtype=np.float32),
                        time_to_lin={0: [0, 1], 1: [2, 3]}, lin_to_t_seg={}, n_frames=2)
    assert ea._load_cached_embeddings(emb, expected_n_frames=2, expected_key='{"source": "x"}') is not None


def test_embeddings_are_written_atomically(tmp_path):
    """No half-written cache at emb_path: a kill leaves only a temp file."""
    emb = str(tmp_path / 'emb.npz')
    ea._save_embeddings(emb, X=np.ones((2, 2), dtype=np.float32), time_to_lin={}, lin_to_t_seg={},
                        n_frames=0)
    assert os.path.isfile(emb)
    assert not any(f.startswith('emb.npz.tmp') for f in os.listdir(str(tmp_path)))


# --------------------------------------------------------------------------
# Job sizing
# --------------------------------------------------------------------------

@pytest.mark.parametrize('minutes,expected', [
    (780, '13:00:00'),        # 65*12 hours of training budget, unchanged default
    (1500, '1-01:00:00'),     # train + a 4 h objective budget
    (150, '2:30:00'),
])
def test_slurm_duration_format(minutes, expected):
    assert oh.slurm_duration(minutes) == expected


@pytest.mark.parametrize('epochs', [25, 100, 250])
def test_loss_sweep_walltime_is_unchanged(epochs):
    """The loss objective keeps its historical {num_days}-12:00:00 job."""
    num_days = int(epochs / 100) + 1
    assert oh.slurm_duration(oh.job_budget_minutes(epochs)) == f"{num_days}-12:00:00"


@pytest.mark.parametrize('epochs', [25, 100, 250])
def test_accuracy_trial_gets_the_full_training_budget_plus_the_eval(epochs):
    """A trial that trains AND tracks must not be killed mid-training or mid-tracking."""
    loss = oh.job_budget_minutes(epochs)
    accuracy = oh.job_budget_minutes(epochs, objective_minutes=240)
    assert accuracy == loss + 240 + 60


def test_slurm_job_for_an_accuracy_sweep_of_25_epochs():
    # 1 day + 12 h of training, 4 h of eval, 1 h of headroom
    assert oh.slurm_duration(oh.job_budget_minutes(25, objective_minutes=240)) == '1-17:00:00'


# --------------------------------------------------------------------------
# Resuming a grid sweep
# --------------------------------------------------------------------------

def _grid(reps):
    from barlow_track.utils.utils_seeding import replicate_seed
    plan = [{'embedding_dim': d, 'fusion_norm': n} for d in (64, 512) for n in ('bn', 'ln')] * reps
    return plan, [replicate_seed(43, i // 4) for i in range(len(plan))]


def test_resumed_grid_leaves_out_jobs_that_already_ran():
    plan, seeds = _grid(reps=2)
    priors = [  # yaml round trip: the saved config has every key and the seed it ran with
        {'embedding_dim': 64, 'fusion_norm': 'bn', 'seed': 43, 'epochs': 50},
        {'embedding_dim': 512.0, 'fusion_norm': 'ln', 'seed': 43},
        {'embedding_dim': 64, 'fusion_norm': 'bn', 'seed': seeds[4]},  # replicate 1 of job 0
    ]
    assert oh.completed_grid_jobs(plan, seeds, priors, 43) == {0, 3, 4}


def test_one_prior_covers_one_replicate_only():
    plan, seeds = _grid(reps=1)
    plan, seeds = plan + plan[:1], seeds + seeds[:1]  # the same job planned twice
    priors = [{'embedding_dim': 64, 'fusion_norm': 'bn', 'seed': 43}]
    assert oh.completed_grid_jobs(plan, seeds, priors, 43) == {0}


def test_grid_prior_without_seed_ran_with_the_base_seed():
    plan, seeds = _grid(reps=2)
    priors = [{'embedding_dim': 64, 'fusion_norm': 'bn'}]
    assert oh.completed_grid_jobs(plan, seeds, priors, 43) == {0}
    assert oh.completed_grid_jobs(plan, seeds, priors, 7) == set()


def test_grid_prior_with_another_value_or_seed_is_not_a_match():
    plan, seeds = _grid(reps=1)
    priors = [{'embedding_dim': 64, 'fusion_norm': 'ln', 'seed': 44},
              {'embedding_dim': 128, 'fusion_norm': 'bn', 'seed': 43},
              {'fusion_norm': 'bn', 'seed': 43}]
    assert oh.completed_grid_jobs(plan, seeds, priors, 43) == set()


def test_grid_job_that_sweeps_the_seed_matches_on_the_swept_seed():
    plan = [{'seed': 1, 'lr': 1e-4}, {'seed': 2, 'lr': 1e-4}]
    priors = [{'seed': 2, 'lr': 0.0001}]
    assert oh.completed_grid_jobs(plan, [43, 43], priors, 43) == {1}


def test_dotted_sweep_names_set_nested_config_without_touching_the_baseline():
    baseline = {'global_augment': {'max_degrees_z': 180.0, 'p_flip': 0.25}, 'fusion': 'add'}
    params = oh.expand_dotted_params({**baseline, 'global_augment.apply_to_volume': False,
                                      'fusion': 'visual_only'})
    assert params == {'global_augment': {'max_degrees_z': 180.0, 'p_flip': 0.25, 'apply_to_volume': False},
                      'fusion': 'visual_only'}
    assert baseline['global_augment'] == {'max_degrees_z': 180.0, 'p_flip': 0.25}
    assert oh.expand_dotted_params({'a.b.c': 1}) == {'a': {'b': {'c': 1}}}


def test_resumed_grid_matches_dotted_names_against_nested_configs():
    plan = [{'global_augment.apply_to_volume': v, 'fusion': f} for v in (False, True) for f in ('visual_only', 'add')]
    seeds = [43] * 4
    priors = [{'global_augment': {'apply_to_volume': True, 'max_degrees_z': 180.0}, 'fusion': 'add', 'seed': 43},
              {'global_augment': {'max_degrees_z': 180.0}, 'fusion': 'add', 'seed': 43}]  # flag absent: no match
    assert oh.completed_grid_jobs(plan, seeds, priors, 43) == {3}


def test_train_hours_replaces_the_training_budget():
    assert oh.job_budget_minutes(50, objective_minutes=240, train_hours=60) == 60 * 60 + 240 + 60
    assert oh.job_budget_minutes(50, objective_minutes=240, train_hours=None) == oh.job_budget_minutes(50, 240)


def test_slurm_walltime_reaches_submitit_as_integer_minutes():
    import inspect
    src = inspect.getsource(oh.optimize_hyperparameters)
    assert 'slurm_time=' not in src  # submitit multiplies its timeout by 60: a string breaks it
    assert 'timeout_min=job_minutes' in src


def test_embedding_cache_of_another_project_under_the_same_label_is_re_embedded(tmp_path):
    """One lab label can name two projects (samuel: 2025_07_30_gt_traces, then 153);
    caches keyed before the data path was stored still hit."""
    import json
    from types import SimpleNamespace
    w = tmp_path / 'resnet50.pth'
    w.write_bytes(b'checkpoint')
    key = lambda project: ea._embedding_cache_key(
        SimpleNamespace(source='project', weights=str(w), project=project))
    emb = str(tmp_path / 'emb.npz')
    ea._save_embeddings(emb, X=np.zeros((4, 3), dtype=np.float32),
                        time_to_lin={0: [0, 1], 1: [2, 3]}, lin_to_t_seg={}, n_frames=2,
                        cache_key=key('/data/samuel/2025_07_30_gt_traces/project_config.yaml'))
    assert key('/data/samuel/153/project_config.yaml') == key('/data/samuel/153/')
    assert ea._load_cached_embeddings(emb, 2, key('/data/samuel/2025_07_30_gt_traces/')) is not None
    assert ea._load_cached_embeddings(emb, 2, key('/data/samuel/153/project_config.yaml')) is None
    # A key from before data/version were stored: same checkpoint and source still hits
    legacy = json.loads(key('/x'))
    legacy.pop('data'), legacy.pop('version')
    ea._save_embeddings(emb, X=np.zeros((4, 3), dtype=np.float32),
                        time_to_lin={0: [0, 1], 1: [2, 3]}, lin_to_t_seg={}, n_frames=2,
                        cache_key=json.dumps(legacy, sort_keys=True))
    assert ea._load_cached_embeddings(emb, 2, key('/data/samuel/153/project_config.yaml')) is not None


# --------------------------------------------------------------------------
# objective_cpu_job: GPU jobs only train, each eval is a CPU-only job
# --------------------------------------------------------------------------

def _run_tiny_grid(tmp_path, monkeypatch, template_extra):
    """A 2-job accuracy grid through the real dispatcher (submitit's inline debug executor),
    with training and the tracking eval faked; returns the call log."""
    pytest.importorskip('ax')
    import yaml
    calls = []

    def fake_train(args):
        calls.append(('train', os.path.basename(args.project_dir)))
        open(os.path.join(args.project_dir, 'resnet50.pth'), 'wb').write(b'w')
        return dict(test_loss=0.5)

    def fake_eval(**kw):
        calls.append(('eval', os.path.basename(os.path.dirname(kw['weights']))))
        return dict(accuracy=0.8, n_frames=10, total=10, minutes=1.0)

    monkeypatch.setattr(oh, 'train_barlow_network', fake_train)
    monkeypatch.setattr(oh, 'evaluate_trained_checkpoint', fake_eval)
    monkeypatch.setattr(oh, 'preflight_trained_eval', lambda *a, **k: 'ok')
    monkeypatch.setattr(oh.time, 'sleep', lambda s: None)
    sweep = tmp_path / 'round'
    sweep.mkdir()
    yaml.safe_dump(dict(project_path='/data/p/project_config.yaml', epochs=2, seed=43, wandb_name=None),
                   open(sweep / 'train_config.yaml', 'w'))
    yaml.safe_dump(dict(baseline_params_path=None, objective='accuracy', objective_dataset='zimmer_1128',
                        objective_minutes=30, hyperparameters=[dict(name='lr', type='choice', values=[0.1, 0.2])],
                        **template_extra), open(sweep / 'hyperparameter_search_template.yaml', 'w'))
    monkeypatch.chdir(tmp_path)
    oh.optimize_hyperparameters(str(sweep / 'hyperparameter_search_template.yaml'), run_locally=True,
                                num_parallel_jobs=2, direct_parameter_sweep=True)
    return calls


def test_cpu_job_sweep_trains_in_one_job_and_scores_in_another(tmp_path, monkeypatch):
    calls = _run_tiny_grid(tmp_path, monkeypatch, dict(objective_cpu_job=True))
    assert sorted(c for c in calls if c[0] == 'train') == [('train', 'trial_0'), ('train', 'trial_1')]
    assert sorted(c for c in calls if c[0] == 'eval') == [('eval', 'trial_0'), ('eval', 'trial_1')]
    # Both training jobs ran before any eval: the evals were separate jobs, not the tail
    # of the training jobs (with in-job scoring the order is train, eval, train, eval)
    assert [c[0] for c in calls] == ['train', 'train', 'eval', 'eval']


def test_default_sweep_still_scores_inside_the_training_job(tmp_path, monkeypatch):
    calls = _run_tiny_grid(tmp_path, monkeypatch, {})
    # train then eval back to back, per trial (one job does both)
    assert [c[0] for c in calls] == ['train', 'eval', 'train', 'eval']
    assert calls[1] == ('eval', calls[0][1])


def test_bayesian_sweep_fits_the_cpu_job_accuracy(tmp_path, monkeypatch):
    # Ax mode (no --direct_parameter_sweep) with objective_cpu_job: each trial completes in
    # Ax with the full-video accuracy its CPU eval job returned, not a training loss
    pytest.importorskip('ax')
    import yaml
    calls = []

    def fake_train(args):
        calls.append('train')
        open(os.path.join(args.project_dir, 'resnet50.pth'), 'wb').write(b'w')
        return dict(test_loss=0.5)

    def fake_eval(**kw):
        calls.append('eval')
        lr = yaml.safe_load(open(os.path.join(os.path.dirname(kw['weights']), 'train_config.yaml')))['lr']
        return dict(accuracy=1.0 - lr, n_frames=10, total=10, minutes=1.0)

    monkeypatch.setattr(oh, 'train_barlow_network', fake_train)
    monkeypatch.setattr(oh, 'evaluate_trained_checkpoint', fake_eval)
    monkeypatch.setattr(oh, 'preflight_trained_eval', lambda *a, **k: 'ok')
    monkeypatch.setattr(oh.time, 'sleep', lambda s: None)
    sweep = tmp_path / 'round'
    sweep.mkdir()
    yaml.safe_dump(dict(project_path='/data/p/project_config.yaml', epochs=2, seed=43, wandb_name=None),
                   open(sweep / 'train_config.yaml', 'w'))
    yaml.safe_dump(dict(baseline_params_path=None, objective='accuracy', objective_dataset='zimmer_1128',
                        objective_minutes=30, objective_cpu_job=True,
                        hyperparameters=[dict(name='lr', type='range', bounds=[0.1, 0.5])]),
                   open(sweep / 'hyperparameter_search_template.yaml', 'w'))
    monkeypatch.chdir(tmp_path)
    oh.optimize_hyperparameters(str(sweep / 'hyperparameter_search_template.yaml'), run_locally=True,
                                num_parallel_jobs=1, total_budget=3)
    assert calls == ['train', 'eval'] * 3
    best = yaml.safe_load(open(sweep / 'best_parameters.yaml'))
    assert best['objective'] == 'accuracy'
    assert abs(best['best_accuracy'] - (1.0 - best['lr'])) < 1e-6


def test_cpu_eval_jobs_ask_for_no_gpu():
    params = oh.cpu_eval_job_params({'objective_cpu_job_cpus': 24}, 240, 'round_x')
    assert 'slurm_gres' not in params and 'slurm_constraint' not in params
    assert params['cpus_per_task'] == 24 and params['timeout_min'] == 300
    assert params['slurm_job_name'] == 'round_x_eval'


def test_training_jobs_ask_for_a_gpu_unless_train_cpu_job():
    gpu = oh.train_job_params({}, 'round_x')
    assert gpu['slurm_gres'] == 'gpu:1' and gpu['slurm_job_name'] == 'round_x'
    cpu = oh.train_job_params({'train_cpu_job': True, 'train_cpu_job_cpus': 32}, 'round_x')
    assert 'slurm_gres' not in cpu and 'slurm_constraint' not in cpu
    assert cpu['cpus_per_task'] == 32 and cpu['slurm_additional_parameters'] == {"no-requeue": True}


def test_objective_snapshots_scores_each_epoch_snapshot_after_the_final(tmp_path, monkeypatch):
    trial_dir = _fake_trial(tmp_path)
    for e in (1, 5, 10):
        d = trial_dir / 'epoch_snapshots' / f'epoch_{e:03d}'
        d.mkdir(parents=True)
        (d / 'resnet50.pth').write_bytes(b'x')
    calls = []

    def fake_eval(**kw):
        calls.append((kw['weights'], kw['tag'], (kw.get('extra_record') or {}).get('snapshot_epoch')))
        if kw['tag'].endswith('_ep010'):
            raise RuntimeError("labelprop died")
        return dict(accuracy=0.9 if 'epoch_snapshots' not in kw['weights'] else 0.1,
                    n_frames=10, total=10, minutes=1.0)
    monkeypatch.setattr(oh, 'evaluate_trained_checkpoint', fake_eval)
    args = type('Args', (), dict(project_dir=str(trial_dir), project_path='/p/project_config.yaml'))()
    tag = record_tag(str(tmp_path / 'sweep'), 3, 'zimmer_1128')
    # epoch 1 is already recorded with these settings (a resumed eval job)
    monkeypatch.setattr(oh, 'read_results_by_tag', lambda path, settings=None: {f"{tag}_ep001": {}})
    _, label, kwargs = oh.resolve_objective({'objective': 'accuracy', 'objective_dataset': 'zimmer_1128',
                                             'objective_snapshots': True})
    acc = oh.measure_tracking_accuracy(args, {}, str(tmp_path / 'sweep'), label, 'accuracy', 'r.jsonl', 'emb', kwargs)
    assert acc == 0.9  # the objective is the final checkpoint, and a failed snapshot does not fail it
    assert [c[1] for c in calls] == [tag, f"{tag}_ep005", f"{tag}_ep010"]
    assert calls[1][0].endswith('epoch_snapshots/epoch_005/resnet50.pth') and calls[1][2] == 5
    # Off by default: only the final checkpoint
    calls.clear()
    _, label, kwargs = oh.resolve_objective({'objective': 'accuracy', 'objective_dataset': 'zimmer_1128'})
    oh.measure_tracking_accuracy(args, {}, str(tmp_path / 'sweep'), label, 'accuracy', 'r.jsonl', 'emb', kwargs)
    assert [c[1] for c in calls] == [tag]


def test_objective_tracks_on_the_gpu_in_job_and_on_cpu_in_cpu_jobs():
    """In-job evals propagate labels on the trial's GPU (with GPU crops matching training);
    CPU-only jobs (objective_cpu_job, train_cpu_job) track on CPU."""
    assert oh.default_objective_track_device({}) == 'cuda'
    assert oh.default_objective_track_device({'objective_cpu_job': True}) == 'cpu'
    assert oh.default_objective_track_device({'train_cpu_job': True}) == 'cpu'
