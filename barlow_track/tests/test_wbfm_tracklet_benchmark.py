"""Small checks for both methods using the same wbfm benchmark driver."""
import json
import os
import shlex
import shutil
import subprocess
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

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


@pytest.mark.parametrize('barlow', [False, True])
@pytest.mark.parametrize('broken', ['2c', '3b'])
def test_refuse_old_tracking_before_project_setup(monkeypatch, tmp_path, barlow, broken):
    from wbfm.utils.projects import utils_consolidation
    from wbfm.utils.tracklets import utils_tracklets

    chains = [[0, 1]] if broken == '2c' else [[0, 1, 2], [1, 2]]
    monkeypatch.setattr(utils_tracklets, 'build_tracklets_dfs', lambda pairs: pd.DataFrame({'slice_ind': chains}))
    monkeypatch.setattr(utils_consolidation, 'calc_split_dict_z_threshold', lambda *a, **kw: {'n': [1, 3, 4, 5, 6]})
    monkeypatch.setattr(run, 'check_inputs', lambda *a, **kw: None)
    monkeypatch.setattr(run, 'check_tracking_checkouts', lambda: {})
    monkeypatch.setattr(run, 'prepare_project', lambda *a: pytest.fail('guard must run first'))
    with pytest.raises(RuntimeError, match=broken):
        run.run_label('samuel', str(tmp_path), barlow=barlow)


@pytest.mark.parametrize('barlow', [False, True])
@pytest.mark.parametrize('dirty', ['wbfm', 'barlow_track'])
def test_tracking_requires_clean_imports(monkeypatch, tmp_path, barlow, dirty):
    import barlow_track
    import wbfm
    packages = {m.__name__: str(Path(m.__file__).resolve().parent) for m in (wbfm, barlow_track)}
    status = {}

    def git(cmd, **kwargs):
        path = cmd[cmd.index('-C') + 1]
        assert path in packages.values()
        if 'status' in cmd:
            assert '--untracked-files=no' in cmd and 'core.filemode=false' in cmd and cmd[-2:] == ['--', '*.py']
            return status.get(path, '')
        return 'a' * 40 if path == packages['wbfm'] else 'b' * 40

    monkeypatch.setattr(run, 'check_inputs', lambda *a, **kw: None)
    monkeypatch.setattr(run, 'prepare_project', lambda *a: pytest.fail('must refuse before setup'))
    monkeypatch.setattr(run.subprocess, 'check_output', git)
    assert run.check_tracking_checkouts() == dict(wbfm_path=packages['wbfm'], wbfm_commit='a' * 40, wbfm_dirty=False)
    status[packages[dirty]] = ' M tracked.py\nA  staged.py'
    with pytest.raises(RuntimeError, match='dirty') as exc:
        run.run_label('samuel', str(tmp_path), barlow=barlow)
    for path in (packages[dirty], 'tracked.py', 'staged.py'):
        assert path in str(exc.value)


@pytest.mark.parametrize('barlow', [False, True])
def test_same_seed_and_guard_for_all_steps(tmp_path, monkeypatch, barlow):
    cfg, _ = _project(tmp_path)
    calls = []
    monkeypatch.setattr(run, 'prepare_project', lambda *args: cfg)
    monkeypatch.setattr(run, 'check_inputs', lambda *a, **kw: None)
    monkeypatch.setattr(run, 'check_tracking_checkouts', lambda: dict(wbfm_commit='abc', wbfm_dirty=False))
    monkeypatch.setattr(run, 'check_wbfm_features', lambda mode: calls.append(('guard', mode)))
    monkeypatch.setattr(run, 'patch_wbfm_for_benchmark_data', lambda: None)
    monkeypatch.setattr(run, 'fix_nonfinite_centroids', lambda cfg: 0)
    monkeypatch.setattr(run, 'valid_template_time', lambda cfg: (10, 10))
    monkeypatch.setattr(run, 'no_previous_matches', lambda cfg: None)
    monkeypatch.setattr(run, 'run_wbfm_script', lambda name, updates: calls.append((name, updates['seed'])))
    monkeypatch.setattr(run, 'score', lambda *a, **kw: dict(accuracy=.75))
    monkeypatch.setattr(run, 'check_manual_correction', lambda cfg: {})
    rec = run.run_label('samuel', str(tmp_path), barlow=barlow)
    assert calls == [('guard', barlow)] + [(name, 42) for name, _ in run.STEPS]
    assert rec['seed'] == 42 and rec['wbfm_commit'] == 'abc' and rec['wbfm_dirty'] is False
    assert rec['wbfm_step_commits'] == {step: 'abc' for step, _ in run.STEPS}
    for step, _ in run.STEPS:
        marker = json.loads(Path(run._state(str(tmp_path), step + '.done')).read_text())
        assert marker['wbfm_commit'] == 'abc' and marker['wbfm_dirty'] is False

    monkeypatch.setattr(run, 'tracker_project', lambda *args: cfg)
    monkeypatch.setattr(run, 'check_tracking_checkouts', lambda: pytest.fail('must not inspect the scoring checkout'))
    rescored = run.run_label('samuel', str(tmp_path), score_only=True, barlow=barlow)
    assert rescored['wbfm_commit'] == 'abc' and rescored['wbfm_dirty'] is False
    assert not rescored['wbfm_mixed']


def test_paired_launch_dry_runs_and_superglue_root_protection(tmp_path, monkeypatch):
    launcher = Path(run.__file__).with_name('launch_tracklets.sh')

    def preview(mode, *args):
        return subprocess.run(['bash', str(launcher), mode, '--dry-run', *args], capture_output=True, text=True)

    for mode, root in [('--barlow', run.BARLOW_ROOT), ('--superglue', run.SUPERGLUE_ROOT)]:
        args = [] if mode == '--barlow' else ['--out_root', root]
        result = preview(mode, *args)
        assert result.returncode == 0, result.stderr
        job = shlex.split(result.stdout)
        assert job[-5:] == ['--dataset', 'all', '--out_root', root, '--slurm']
        assert ('--barlow' in job) == (mode == '--barlow')

    alias = tmp_path / 'old'
    alias.symlink_to(run.OUT_ROOT)
    monkeypatch.setattr(run, 'dispatch', lambda *args: pytest.fail('must refuse before dispatch'))
    for args in ([], ['--out_root', run.OUT_ROOT], ['--out_root', str(alias)], ['--out_root', run.BARLOW_ROOT]):
        assert preview('--superglue', *args).returncode == 2
        monkeypatch.setattr(sys, 'argv', ['runner', '--dataset', 'all', '--slurm', *args])
        with pytest.raises(SystemExit) as exc:
            run.main()
        assert exc.value.code == 2


@pytest.mark.parametrize('fails', [False, True])
def test_correction_is_diagnostic_after_scoring(monkeypatch, tmp_path, fails):
    cfg, _ = _project(tmp_path)
    run.configure_tracker(cfg, 'samuel', True)
    for step, _ in run.STEPS:
        run._mark(str(tmp_path), step + '.done')
    monkeypatch.setattr(run, 'tracker_project', lambda *args: cfg)
    monkeypatch.setattr(run, 'check_wbfm_features', lambda *args: pytest.fail('no guard on score-only'))
    monkeypatch.setattr(run, 'check_inputs', lambda *args, **kwargs: None)
    events = []

    def score(*args, **kwargs):
        events.append('score')
        return dict(accuracy=.75)

    def correction(path):
        events.append('check')
        if fails:
            raise RuntimeError('missing lookup')
        return dict(n_assigned=4)

    monkeypatch.setattr(run, 'score', score)
    monkeypatch.setattr(run, 'check_manual_correction', correction)
    run.run_label('samuel', str(tmp_path), score_only=True, barlow=True)
    assert events == ['score', 'check']
    rec = run.recorded(run.results_path(tmp_path, True))['barlow_tracklets_samuel']
    assert rec['accuracy'] == .75
    assert rec['wbfm_commit'] is None and rec['wbfm_dirty'] is None  # legacy timestamp markers
    expected = dict(status='failed', error='RuntimeError: missing lookup') if fails else dict(status='pass', n_assigned=4)
    assert rec['manual_correction'] == expected


@pytest.mark.parametrize('barlow', [False, True])
@pytest.mark.parametrize('blocked', ['zimmer_1123', run.leifer_gt.LABEL])
def test_dispatch_jobs_completed_and_blocked_projects(monkeypatch, tmp_path, barlow, blocked, capsys):
    """No scheduler interaction. Both the worker and the score-only branch need the variant."""
    import barlow_track.scripts as scripts
    labels = [blocked, 'samuel', 'flavell', 'zimmer_1128']
    a = SimpleNamespace(out_root=str(tmp_path), rerun=False, barlow=barlow, cpus=16, minutes=1440)
    calls = []

    def worker(label, out_root, score_only=False, barlow=False):
        calls.append((label, score_only, barlow))
        return {'accuracy': .5}

    class Executor:
        def __init__(self, folder, cluster):
            assert cluster == 'slurm'

        def update_parameters(self, timeout_min):
            assert timeout_min == 1440

        def submit(self, fn, *args, **kwargs):
            return SimpleNamespace(job_id='mock', done=lambda: True, result=lambda: fn(*args, **kwargs))

    monkeypatch.setitem(sys.modules, 'submitit', SimpleNamespace(AutoExecutor=Executor))
    monkeypatch.setattr(scripts, 'optimize_hyperparameters', SimpleNamespace(
        train_job_params=lambda *args: {}, _DISPATCH_THREAD_VARS=[], slurm_duration=str), raising=False)
    monkeypatch.setattr(run, 'run_label', worker)
    fingerprints = []

    def broken_gt():
        fingerprints.append(True)
        raise ValueError('bad Leifer build')

    monkeypatch.setattr(run.leifer_gt, 'fingerprints', broken_gt)

    def check_inputs(label, *args, **kwargs):
        if label == 'zimmer_1123':
            raise FileNotFoundError(label)

    monkeypatch.setattr(run, 'check_inputs', check_inputs)
    cfg = tmp_path / 'flavell' / 'example' / 'project_config.yaml'
    cfg.parent.mkdir(parents=True)
    cfg.touch()
    for name in ['created'] + [name + '.done' for name, _ in run.STEPS]:
        run._mark(str(cfg.parent), name)
    for label in ('zimmer_1128', run.leifer_gt.LABEL):
        run.append_record(run.results_path(tmp_path, barlow), dict(tag=run.tag_for(label, barlow), accuracy=.1))
    assert run.dispatch(labels, a) == int(barlow)
    assert len(fingerprints) == int(blocked == run.leifer_gt.LABEL)
    if fingerprints:
        assert 'leifer_stardist_paper: BLOCKED: ValueError: bad Leifer build' in capsys.readouterr().out
    assert sorted(calls) == [('flavell', True, barlow), ('samuel', False, barlow)]
    assert not list(tmp_path.rglob('*.job'))


def test_list_isolates_leifer_gt_failures(monkeypatch, tmp_path, capsys):
    results = run.results_path(tmp_path, False)
    for label in ('samuel', run.leifer_gt.LABEL):
        run.append_record(results, dict(tag=run.tag_for(label, False), accuracy=.5))
    calls = []

    def corrupt():
        calls.append(True)
        raise OSError('corrupt paper HDF')

    monkeypatch.setattr(run.leifer_gt, 'fingerprints', corrupt)
    argv = ['runner', '--list', '--out_root', str(tmp_path), '--dataset', 'samuel']
    monkeypatch.setattr(sys, 'argv', argv)
    run.main()
    assert not calls
    assert 'samuel: recorded' in capsys.readouterr().out
    monkeypatch.setattr(sys, 'argv', argv + [run.leifer_gt.LABEL])
    run.main()
    output = capsys.readouterr().out
    assert calls == [True]
    assert 'leifer_stardist_paper: BLOCKED: OSError: corrupt paper HDF' in output
    assert 'samuel: recorded' in output


def test_scoring_and_summary_match_baseline(monkeypatch, tmp_path):
    label = 'samuel'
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
    for barlow in (False, True):
        rec = run.score('cfg', label, str(tmp_path), barlow)
        assert rec['gt_matching'] == 'nandist'
        assert rec['accuracy'] == .75 and rec['total'] == 4
        pd.testing.assert_frame_equal(pd.read_hdf(rec['tracks'], 'gt'), gt)
        assert pd.read_hdf(rec['tracks'], 'pred_matched')['a'].tolist() == [12, 77]
        rec.update(tag=run.tag_for(label, barlow), dataset=label)
        jsonl = run.results_path(tmp_path, barlow)
        run.append_record(jsonl, dict(rec, accuracy=0.))
        run.append_record(jsonl, rec)
        table = run.summary([label], tmp_path, barlow)
        assert table.paper_percent.iloc[0] == 75
        with pytest.raises(ValueError, match='no completed score'):
            run.summary([label, 'zimmer_1128'], tmp_path, barlow)
    assert len(list((tmp_path / 'tracks').glob('*.h5'))) == 2


@pytest.fixture
def leifer(monkeypatch, tmp_path):
    from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
    from barlow_track.scripts.paper_scripts.revision import leifer_full_points

    label = run.leifer_gt.LABEL
    spec = dict(DATASETS[label], gt=str(tmp_path / 'sd_papergt'), project=str(tmp_path / 'sd'))
    monkeypatch.setitem(DATASETS, label, spec)
    monkeypatch.setattr(leifer_full_points, 'FATES', tmp_path / 'absent.csv.gz')
    monkeypatch.setattr(run, 'reference_tracks', lambda _: pytest.fail('must not use embedded Leifer GT'))
    monkeypatch.setattr(run, 'prepare_project', lambda *args: pytest.fail('must not re-track'))
    rel = '3-tracking/manual_annotation/gt_sd_paper.h5'
    table = Path(spec['gt']) / rel
    table.parent.mkdir(parents=True)
    (table.parent.parent / 'tracking_config.yaml').write_text('final_3d_tracks_df: ' + rel)
    variants = Path(spec['project']) / '3-tracking/manual_annotation/variants'
    variants.mkdir(parents=True)
    codes = dict(no_click=-1, assigned=0, excluded_coincident=1, excluded_merge=2, missed_no_mask=3,
                 excluded_position_screen=6, excluded_corrupted_volume=7)
    # Three screened rows make strict identity matching the reverse of paper matching.
    paper = np.array([[12., 52.], [np.nan, np.nan]] + [[np.nan, np.nan]] * 3)
    strict = paper.copy()
    strict[2:] = [52., 12.]
    cols = pd.MultiIndex.from_product([['a', 'b'], ['raw_segmentation_id']])
    pd.DataFrame(paper, columns=cols).to_hdf(table, 'tracks')
    for kind, data, screened in [('paper', paper, 6), ('strict', strict, 0)]:
        np.savez(variants / f'sd_{kind}_status.npz', names=['a', 'b'], label=data,
                 status=[[0, 0], [2, 3]] + [[screened, screened]] * 3, codes=json.dumps(codes))
    return label


def _finished_leifer(tmp_path, provenance=None):
    root = Path(run.project_parent(run.leifer_gt.LABEL, tmp_path)) / 'example'
    root.mkdir(parents=True)
    cfg, _ = _project(root)
    for step, _ in run.STEPS:
        run._mark(str(root), step + '.done', provenance)
    return cfg


def test_paired_table_uses_all_kept_clicks_and_checks_provenance(tmp_path, leifer, monkeypatch, capsys):
    b, s = tmp_path / 'barlow', tmp_path / 'superglue'
    for root, barlow in [(b, True), (s, False)]:
        _finished_leifer(root)
        (root / 'tracks').mkdir()
        for label in run.ALL:
            path = run.tracks_path(label, root, barlow)
            Path(path).touch()
            rec = dict(dataset=label, tag=run.tag_for(label, barlow), tracks=path, gt_matching='nandist',
                       total=10, wbfm_commit='abcdef', wbfm_mixed=False, wbfm_dirty=False, seed=42,
                       accuracy=.8 if barlow else .7)
            if label == leifer:
                rec.update(gt_matching='gt_valid', full_points_kept=12, full_points=60 if barlow else 50,
                           **run.leifer_gt.fingerprints())
            run.append_record(run.results_path(root, barlow), rec)
    monkeypatch.setattr(sys, 'argv', ['runner', '--barlow', '--summary', '--dataset', 'all',
                                     '--out_root', str(b), '--superglue_root', str(s)])
    run.main()
    table = pd.read_csv(StringIO(capsys.readouterr().out)).set_index('dataset')
    assert list(table.index) == run.ALL
    fields = ['barlow_tracklets_percent', 'superglue_percent', 'scored_points']
    assert table.loc[leifer, fields].tolist() == [60, 50, 12]
    assert table.loc['samuel', fields].tolist() == [80, 70, 10]
    legacy = rec.copy()
    del legacy['wbfm_mixed']  # older records describe the scoring process
    run.append_record(run.results_path(s, False), legacy)
    with pytest.raises(ValueError, match='missing tracking-time'):
        run.paired_summary(run.ALL, b, s)
    run.append_record(run.results_path(s, False), dict(rec, wbfm_mixed=True, wbfm_commit=None))
    with pytest.raises(ValueError, match='mixed wbfm commits'):
        run.paired_summary(run.ALL, b, s)
    for key in ('seed', 'wbfm_commit', 'total'):
        run.append_record(run.results_path(s, False), dict(rec, **{key: 999}))
        with pytest.raises(ValueError, match=key):
            run.paired_summary(run.ALL, b, s)
    with pytest.raises(ValueError, match='historical'):
        run.paired_summary(run.ALL, b, run.OUT_ROOT)


@pytest.mark.parametrize('barlow', [False, True])
def test_leifer_rescores_saved_predictions_on_gt_change(monkeypatch, tmp_path, leifer, barlow):
    from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
    from barlow_track.utils.utils_ground_truth import gt_fingerprint
    tag = run.tag_for(leifer, barlow)
    results = run.results_path(tmp_path, barlow)
    _finished_leifer(tmp_path, dict(wbfm_commit='old', wbfm_dirty=False, wbfm_path='/tracked/wbfm'))
    monkeypatch.setattr(run, 'check_tracking_checkouts', lambda: pytest.fail('do not use current Git state to rescore'))
    monkeypatch.setattr(run, 'check_wbfm_features', lambda *args: pytest.fail('must not guard a rescore'))
    monkeypatch.setattr(run, 'check_manual_correction', lambda *args: {})
    tracks = Path(run.tracks_path(leifer, tmp_path, barlow))
    tracks.parent.mkdir()
    pred = pd.DataFrame({'pred_A': [12.] * 5, 'pred_B': [52.] * 5})
    pred.to_hdf(tracks, 'pred_all')
    pred.to_hdf(tracks, 'gt')  # deliberately stale
    run.append_record(results, dict(tag=tag, accuracy=.123))  # legacy, no fingerprint
    assert not run.recorded(results)
    assert run.status(leifer, tmp_path, {}, barlow)[1] is False
    rec = run.run_label(leifer, str(tmp_path), barlow=barlow)
    assert rec['step_seconds'] == {} and rec['rescored_from'] == 'pred_all'
    assert rec['wbfm_commit'] == 'old' and rec['wbfm_path'] == '/tracked/wbfm'
    assert rec['gt_sha'] == gt_fingerprint(DATASETS[leifer]['gt'])
    assert rec['gt_matching'] == 'gt_valid' and rec['accuracy'] == 1
    assert rec['full_points_correct'] == 0 and rec['full_points_kept'] == 4
    assert run.summary([leifer], tmp_path, barlow).paper_percent.iloc[0] == 0
    assert run.recorded(results)[tag] == rec
    assert not run.saved_leifer(leifer, tmp_path, barlow)
    pd.testing.assert_frame_equal(pd.read_hdf(tracks, 'pred_all'), pred)

    table, paper, strict = run.leifer_gt.inputs()
    pd.testing.assert_frame_equal(pd.read_hdf(tracks, 'gt'), pd.read_hdf(table).xs('raw_segmentation_id', axis=1, level=1))
    changed = pd.read_hdf(table)
    changed['a', 'x'] = 1.0  # new GT fingerprint even with identical mask IDs
    changed.to_hdf(table, 'tracks', mode='w')
    assert tag not in run.recorded(results)
    with pytest.raises(ValueError, match='no completed score'):
        run.summary([leifer], tmp_path, barlow)
    fresh = run.run_label(leifer, str(tmp_path), barlow=barlow)
    assert fresh['wbfm_commit'] == 'old' and fresh['wbfm_dirty'] is False
    assert fresh['gt_sha'] != rec['gt_sha']
    assert run.recorded(results)[tag] == fresh

    # A changed strict status alone must also invalidate full points.
    shutil.copyfile(paper, strict)
    assert tag not in run.recorded(results)
    rematched = run.run_label(leifer, str(tmp_path), barlow=barlow)
    assert rematched['gt_sha'] == fresh['gt_sha']
    assert rematched['full_points_correct'] == 2
    assert rematched['full_points_kept'] == 4


@pytest.mark.parametrize('barlow', [False, True])
def test_leifer_missing_marker_overrides_hdf_and_current_score(monkeypatch, tmp_path, leifer, barlow):
    cfg = _finished_leifer(tmp_path, dict(wbfm_commit='old', wbfm_dirty=False))
    tracks = Path(run.tracks_path(leifer, tmp_path, barlow))
    tracks.parent.mkdir()
    tracks.touch()
    results = run.results_path(tmp_path, barlow)
    tag = run.tag_for(leifer, barlow)
    run.append_record(results, dict(tag=tag, accuracy=.123, **run.leifer_gt.fingerprints()))
    assert tag in run.recorded(results)
    Path(run._state(os.path.dirname(cfg), run.STEPS[2][0] + '.done')).unlink()
    assert tag not in run.recorded(results)
    assert not run.saved_leifer(leifer, tmp_path, barlow)
    monkeypatch.setattr(run, 'check_inputs', lambda *a, **kw: None)
    assert run.status(leifer, tmp_path, {}, barlow)[1] is True
    with pytest.raises(FileNotFoundError, match='no finished'):
        run.run_label(leifer, str(tmp_path), score_only=True, barlow=barlow)

    calls = []
    monkeypatch.setattr(run, 'prepare_project', lambda *args: cfg)
    monkeypatch.setattr(run, 'check_wbfm_features', lambda mode: calls.append('guard'))
    monkeypatch.setattr(run, 'check_tracking_checkouts', lambda: dict(wbfm_commit='abc', wbfm_dirty=False))
    monkeypatch.setattr(run, 'patch_wbfm_for_benchmark_data', lambda: None)
    monkeypatch.setattr(run, 'configure_tracker', lambda *args: None)
    monkeypatch.setattr(run, 'check_linked_centroids', lambda label: 0)
    monkeypatch.setattr(run, 'valid_template_time', lambda cfg: (10, 10))
    monkeypatch.setattr(run, 'no_previous_matches', lambda cfg: None)
    monkeypatch.setattr(run, 'run_wbfm_script', lambda name, updates: calls.append(name))
    monkeypatch.setattr(run, 'check_manual_correction', lambda cfg: {})

    def score(*args, saved):
        assert not saved
        return dict(accuracy=.75)

    monkeypatch.setattr(run, 'score', score)
    rec = run.run_label(leifer, str(tmp_path), barlow=barlow)
    assert calls == ['guard'] + [name for name, _ in run.STEPS[2:]]
    assert rec['accuracy'] == .75 and not run.missing_steps(cfg)
    assert rec['wbfm_mixed'] and rec['wbfm_commit'] is None
    assert list(rec['wbfm_step_commits'].values()) == ['old', 'old', 'abc', 'abc', 'abc']
    # Even if scoring were interrupted, the previous HDF predates this new 3b.
    assert not run.saved_leifer(leifer, tmp_path, barlow)


@pytest.mark.parametrize('which', [0, 1, 2])
def test_leifer_rejects_backup_symlinks(leifer, which):
    path = run.leifer_gt.inputs()[which]
    backup = path.with_suffix('.xy0p3226' + path.suffix)
    path.rename(backup)
    path.symlink_to(backup)
    with pytest.raises(ValueError, match='backup'):
        run.check_inputs(leifer, False)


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


@pytest.mark.skipif(os.environ.get('CHECK_TRACKLET_WEIGHTS') != '1', reason='requires mounted benchmark tracks')
def test_superglue_leifer_live_rescore(tmp_path):
    """Cross-check against the supplement scorer on the December 14 0.25 µm cohorts."""
    from barlow_track.scripts.paper_scripts.revision import leifer_full_points as fp
    from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS, _gt_sha
    _finished_leifer(tmp_path)
    old = run.tracks_path(fp.LABEL, run.OUT_ROOT)
    pred = pd.read_hdf(old, 'pred_all')
    (tmp_path / 'tracks').mkdir()
    pred.to_hdf(run.tracks_path(fp.LABEL, tmp_path), 'pred_all')
    rec = run.run_label(fp.LABEL, str(tmp_path), score_only=True)
    assert rec['gt_sha'] == _gt_sha(DATASETS[fp.LABEL]['gt'])
    pd.testing.assert_frame_equal(pred, pd.read_hdf(rec['tracks'], 'pred_all'))
    methods = fp.score_leifer_methods()
    import score_saved_tracks
    clicks = pd.read_csv(fp.ROUNDS.parent / 'leifer_click_assignment_025um/cohorts/clicks.csv.gz')
    names, _, strict = methods.load_reference(fp.SD, 'sd_strict')
    matched = methods.match_native_tracks(old, strict, names)
    expected, = score_saved_tracks.score(clicks, matched, cohorts=['After 30% screen'])
    assert (rec['full_points_correct'], rec['full_points_kept']) == (expected['correct'], expected['kept'])
