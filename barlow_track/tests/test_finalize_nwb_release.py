"""finalize_nwb_release.py on a small synthetic NWB written in the old export style.

The old style: centroid SpatialSeries with explicit timestamps that are volume indices, grid_spacing 0.3 um,
placeholder identity ('samuel_001', 'Harvard Guy 153', 'Tiny worm') and the Zimmer optics (mScarlet / GFP-GCaMP).

Tests that need the corrected wbfm NWB reader (wbfm PR #1184, put first on PYTHONPATH) skip without it.
"""
import datetime
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from barlow_track.scripts.paper_scripts.data_release import finalize_nwb_release as rel
from barlow_track.scripts.paper_scripts.revision.gt_positions import centroid_volume_index

T, SHAPE = 7, (10, 8, 4)  # volumes, (x, y, z)


def _fixed_wbfm():
    try:
        from wbfm.utils.nwb import utils_nwb_export
    except Exception:
        return False
    return hasattr(utils_nwb_export, '_spatial_series_volume_index')


needs_fixed_wbfm = pytest.mark.skipif(not _fixed_wbfm(), reason='needs the wbfm NWB reader of PR #1184 on PYTHONPATH')


def write_old_style_nwb(path, first_volume=0, rate=10.0, extra_device=False):
    """extra_device: the image series links a second device, 'Spinning disk confocal' (as the old Flavell files)."""
    from hdmf.backends.hdf5.h5_utils import H5DataIO
    from hdmf.common import DynamicTable
    from ndx_multichannel_volume import (ImagingVolume, MultiChannelVolumeSeries, OpticalChannelPlus,
                                         OpticalChannelReferences)
    from pynwb import NWBHDF5IO, NWBFile
    from pynwb.behavior import Position, SpatialSeries
    from pynwb.file import Subject

    rng = np.random.default_rng(0)
    start = datetime.datetime(2025, 8, 29, 15, 45, 35, tzinfo=datetime.timezone(datetime.timedelta(hours=2)))
    nwb = NWBFile(session_description='Harvard Lab Data', identifier='samuel_001', session_start_time=start,
                  experimenter='Harvard Guy 153', lab='Some Harvard Lab', institution='Harvard')
    nwb.subject = Subject(subject_id='subject 153', species='Caenorhabditis elegans', description='Tiny worm')
    device = nwb.create_device(name='HarvardMicroscope')
    image_device = nwb.create_device(name='Spinning disk confocal') if extra_device else device
    channels = [OpticalChannelPlus(name='mScarlet', description='Chroma ET 617.0/73.0', excitation_lambda=561.,
                                   excitation_range=[559.5, 562.5], emission_range=[580.5, 653.5],
                                   emission_lambda=617.),
                OpticalChannelPlus(name='GFP-GCaMP', description='Chroma ET 525.0/50.0', excitation_lambda=488.,
                                   excitation_range=[486.5, 489.5], emission_range=[500., 550.],
                                   emission_lambda=525.)]
    volume = ImagingVolume(name='CalciumImVol', description='Imaging plane used to acquire calcium imaging data',
                           optical_channel_plus=channels,
                           order_optical_channels=OpticalChannelReferences(
                               name='order_optical_channels', channels=['561.0-617.0-73.0m', '488.0-525.0-50.0m']),
                           device=device, location='Worm head', grid_spacing=[0.3, 0.3, 1.75],
                           grid_spacing_unit='um', reference_frame='Worm head')
    nwb.add_imaging_plane(volume)
    images = rng.integers(0, 4000, size=(T,) + SHAPE + (2,), dtype=np.uint16)
    nwb.add_acquisition(MultiChannelVolumeSeries(
        name='CalciumImageSeries', description='Series of calcium imaging data',
        comments='Calcium imaging data from Harvard lab',
        data=H5DataIO(images, chunks=(1,) + SHAPE + (1,), compression='gzip'), device=image_device,
        unit='Voxel gray counts', scan_line_rate=2995., dimension=list(images.shape), resolution=1., rate=rate,
        imaging_volume=volume))
    module = nwb.create_processing_module(name='CalciumActivity', description='Calcium time series metadata')
    seg = rng.integers(0, 4, size=(T,) + SHAPE, dtype=np.uint16)
    module.add(MultiChannelVolumeSeries(
        name='CalciumSeriesSegmentation', description='Series of indexed masks', comments='watershed',
        data=H5DataIO(seg, chunks=(1,) + SHAPE, compression='gzip'), device=device, unit='Voxel gray counts',
        scan_line_rate=2995., dimension=list(SHAPE), resolution=1., rate=rate, imaging_volume=volume))
    position = Position(name='NeuronCentroids')
    timestamps = np.arange(first_volume, first_volume + T, dtype=float)
    for i in range(3):
        xyz = rng.uniform(0, 1, size=(T, 3)) * (np.asarray(SHAPE) - 1)
        xyz[2 + i] = np.nan  # an untracked volume
        position.add_spatial_series(SpatialSeries(
            name=f'neuron_{i + 1:03d}', data=xyz.astype(np.float32), unit='micrometers', reference_frame='Lab frame',
            description=f'3D position of neuron {i}', timestamps=timestamps))
    module.add(position)
    table = DynamicTable(name='NeuronSegmentationID', description='Segmentation IDs per neuron',
                         id=np.arange(first_volume, first_volume + T))
    for i in range(3):
        table.add_column(name=f'neuron_{i + 1:03d}', description=f'Raw Seg ID for neuron_{i + 1:03d}',
                         data=rng.integers(1, 4, size=T).astype(float))
    module.add(table)
    with NWBHDF5IO(str(path), 'w') as io:
        io.write(nwb)
    return path


SOURCE = 'test citation'
OPTICS = {f'/general/optophysiology/CalciumImVol/{c}/{k}': {'value': v, 'source': SOURCE}
          for c in ('red', 'green')
          for k, v in (('excitation_lambda', float('nan')), ('emission_lambda', float('nan')),
                       ('excitation_range', [float('nan')] * 2), ('emission_range', [float('nan')] * 2),
                       ('description', f'{c}; optics not recorded'))}


def make_spec(source, tmp_path):
    """A Samuel-style spec, without value_from, so it does not need wbfm."""
    entry = dict(
        source=str(source), release_name='samuel_test.nwb', lab='samuel',
        structure=[
            {'op': 'delete_attr', 'path': '/acquisition/CalciumImageSeries', 'attr': 'scan_line_rate',
             'expect_old': 2995.0, 'source': SOURCE},
            {'op': 'delete_attr', 'path': '/processing/CalciumActivity/CalciumSeriesSegmentation',
             'attr': 'scan_line_rate', 'expect_old': 2995.0, 'source': SOURCE},
            {'op': 'move', 'from': '/general/optophysiology/CalciumImVol/mScarlet',
             'to': '/general/optophysiology/CalciumImVol/red', 'source': SOURCE},
            {'op': 'move', 'from': '/general/optophysiology/CalciumImVol/GFP-GCaMP',
             'to': '/general/optophysiology/CalciumImVol/green', 'source': SOURCE},
            {'op': 'timestamps_to_rate', 'series': '/processing/CalciumActivity/NeuronCentroids/*', 'rate': 'lab',
             'source': SOURCE}],
        set={
            '/identifier': {'value': 'samuel_lab_test', 'source': SOURCE},
            '/session_start_time': {'value': '2021-09-16T00:00:00-04:00', 'source': SOURCE},
            '/timestamps_reference_time': {'value': '2021-09-16T00:00:00-04:00', 'source': SOURCE},
            '/session_description': {'value': 'Samuel lab recording; start time is the publication date',
                                     'source': SOURCE},
            '/general/lab': {'value': 'Samuel lab', 'source': SOURCE},
            '/general/institution': {'value': 'Harvard University', 'source': SOURCE},
            '/general/experimenter': {'value': ['unknown'], 'source': SOURCE},
            '/general/related_publications': {'value': ['Susoy et al. 2021'], 'create': True, 'source': SOURCE},
            '/general/subject/description': {'value': 'unknown', 'expect_old': 'Tiny worm', 'source': SOURCE},
            '/general/devices/HarvardMicroscope@description': {'value': 'not recorded', 'create': True,
                                                               'source': SOURCE},
            '/general/optophysiology/CalciumImVol/grid_spacing': {'value': [0.45, 0.45, 1.75],
                                                                  'expect_old': [0.3, 0.3, 1.75], 'source': SOURCE},
            '/general/optophysiology/CalciumImVol/order_optical_channels/channels': {
                'value': ['red: wavelengths unknown', 'green: wavelengths unknown'], 'source': SOURCE},
            '/processing/CalciumActivity/NeuronCentroids/*/data@unit': {'value': 'voxels', 'source': SOURCE},
            '/processing/CalciumActivity/NeuronCentroids/*/reference_frame': {
                'value': 'Voxel grid of CalciumImageSeries', 'source': SOURCE},
            '/processing/CalciumActivity/NeuronCentroids/*@description': {'append': ', as voxel indices',
                                                                          'source': SOURCE},
            '/processing/CalciumActivity/CalciumSeriesSegmentation/data@unit': {'value': 'label ID',
                                                                                'source': SOURCE},
            **OPTICS},
        checks={'rates': 'lab', 'centroids_in_voxel_grid': {
            'series': '/processing/CalciumActivity/NeuronCentroids/*', 'image': '/acquisition/CalciumImageSeries/data',
            'min_fraction': 1.0}})
    spec = {'labs': {'samuel': {'rate_hz': {'value': 10.0, 'source': SOURCE}}}, 'files': {'samuel_test': entry}}
    path = tmp_path / 'spec.yaml'
    path.write_text(yaml.safe_dump(spec))
    return rel.load_spec(path)


@pytest.fixture
def source(tmp_path):
    (tmp_path / 'src').mkdir()
    return write_old_style_nwb(tmp_path / 'src' / '153.nwb')


def _patched_copy(source, tmp_path):
    spec = make_spec(source, tmp_path)
    entry = spec['files']['samuel_test']
    with h5py.File(source, 'r') as f:
        plan = rel.make_plan(f, 'samuel_test', entry, spec)
    dst = tmp_path / 'out' / 'copy.nwb'
    dst.parent.mkdir(exist_ok=True)
    shutil.copyfile(source, dst)
    with h5py.File(dst, 'r+') as f:
        rel.apply_plan(f, plan)
    return spec, entry, plan, dst


def test_patch_sets_the_spec_values_and_keeps_the_data(source, tmp_path):
    before = rel.sha256_file(source)
    spec, entry, plan, dst = _patched_copy(source, tmp_path)
    assert rel.sha256_file(source) == before  # the source is never written
    with h5py.File(dst, 'r') as f, h5py.File(source, 'r') as s:
        assert rel.read_field(f, '/identifier', None) == 'samuel_lab_test'
        assert rel.read_field(f, '/session_start_time', None) == '2021-09-16T00:00:00-04:00'
        assert rel.read_field(f, '/general/experimenter', None) == ['unknown']
        assert rel.read_field(f, '/general/related_publications', None) == ['Susoy et al. 2021']
        assert rel.read_field(f, '/general/subject/description', None) == 'unknown'
        assert rel.read_field(f, '/general/devices/HarvardMicroscope', 'description') == 'not recorded'
        np.testing.assert_array_equal(f['general/optophysiology/CalciumImVol/grid_spacing'][()], [0.45, 0.45, 1.75])
        assert 'mScarlet' not in f['general/optophysiology/CalciumImVol']
        red = f['general/optophysiology/CalciumImVol/red']
        assert np.isnan(red['excitation_lambda'][()]) and np.all(np.isnan(red['emission_range'][()]))
        assert f['processing/CalciumActivity/CalciumSeriesSegmentation/data'].attrs['unit'] == 'label ID'
        series = f['processing/CalciumActivity/NeuronCentroids/neuron_002']
        assert series['data'].attrs['unit'] == 'voxels'
        assert series.attrs['description'] == '3D position of neuron 1, as voxel indices'
        assert 'timestamps' not in series and series['starting_time'].attrs['rate'] == 10.0
        assert 'scan_line_rate' not in f['acquisition/CalciumImageSeries'].attrs
        assert 'scan_line_rate' in s['acquisition/CalciumImageSeries'].attrs
        assert 'scan_line_rate' not in f['processing/CalciumActivity/CalciumSeriesSegmentation'].attrs
        for name in ('acquisition/CalciumImageSeries/data', 'processing/CalciumActivity/CalciumSeriesSegmentation/data',
                     'processing/CalciumActivity/NeuronCentroids/neuron_002/data'):
            np.testing.assert_array_equal(f[name][()], s[name][()])
            assert f[name].dtype == s[name].dtype
    snap_src = rel.snapshot(h5py.File(source, 'r'))
    snap_dst = rel.snapshot(h5py.File(dst, 'r'), to_src=plan.to_src)
    changed, violations = rel.compare_snapshots(snap_src, snap_dst, plan)
    assert violations == []
    assert any(k == ('D', '/identifier') for k, *_ in changed)


def test_release_passes_pynwb_validation(source, tmp_path):
    _, _, _, dst = _patched_copy(source, tmp_path)
    assert set(rel.pynwb_validate(dst)) <= set(rel.pynwb_validate(source))
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(dst), 'r', load_namespaces=True) as io:
        nwb = io.read()
        assert nwb.identifier == 'samuel_lab_test'
        assert nwb.session_start_time.isoformat() == '2021-09-16T00:00:00-04:00'
        assert list(nwb.imaging_planes['CalciumImVol'].grid_spacing) == [0.45, 0.45, 1.75]


@pytest.mark.parametrize('target', ['chunked image', 'contiguous centroids', 'attribute', 'root attribute',
                                    'dataset attribute', 'scan_line_rate kept'])
def test_byte_identity_check_fails_on_altered_data(source, tmp_path, target):
    spec, entry, plan, dst = _patched_copy(source, tmp_path)
    with h5py.File(dst, 'r+') as f:
        if target == 'chunked image':
            ds = f['acquisition/CalciumImageSeries/data']
            ds[3, 1, 1, 1, 0] = ds[3, 1, 1, 1, 0] + 1
            path = ('D', '/acquisition/CalciumImageSeries/data')
        elif target == 'contiguous centroids':
            ds = f['processing/CalciumActivity/NeuronCentroids/neuron_001/data']
            ds[0, 0] = ds[0, 0] + 0.5
            path = ('D', '/processing/CalciumActivity/NeuronCentroids/neuron_001/data')
        elif target == 'attribute':
            f['acquisition/CalciumImageSeries'].attrs['comments'] = 'edited'
            path = ('A', '/acquisition/CalciumImageSeries', 'comments')
        elif target == 'root attribute':
            f.attrs.modify('nwb_version', '9.9.9')
            path = ('A', '/', 'nwb_version')
        elif target == 'dataset attribute':
            f['acquisition/CalciumImageSeries/data'].attrs.modify('conversion', 2.0)
            path = ('A', '/acquisition/CalciumImageSeries/data', 'conversion')
        else:  # the allowlist names exactly the deleted attribute: another one there is not covered
            f['acquisition/CalciumImageSeries'].attrs['scan_line_rate'] = 2995.0
            f['acquisition/CalciumImageSeries'].attrs['scan_line_rates'] = 1.0
            path = ('A', '/acquisition/CalciumImageSeries', 'scan_line_rates')
    with h5py.File(source, 'r') as s, h5py.File(dst, 'r') as d:
        _, violations = rel.compare_snapshots(rel.snapshot(s), rel.snapshot(d, to_src=plan.to_src), plan)
    assert [v[0] for v in violations] == [path]
    with pytest.raises(rel.ReleaseError, match='outside the allowlist'):
        rel.verify_release(source, dst, plan, entry, spec, run_wbfm=False, run_inspector=False)


def test_byte_identity_check_fails_on_an_unplanned_dtype_change(source, tmp_path):
    spec, entry, plan, dst = _patched_copy(source, tmp_path)
    with h5py.File(dst, 'r+') as f:
        ds = f['processing/CalciumActivity/NeuronSegmentationID/neuron_001']
        values = ds[()]
        del f['processing/CalciumActivity/NeuronSegmentationID/neuron_001']
        f.create_dataset('processing/CalciumActivity/NeuronSegmentationID/neuron_001', data=values.astype(np.float32))
    with h5py.File(source, 'r') as s, h5py.File(dst, 'r') as d:
        _, violations = rel.compare_snapshots(rel.snapshot(s), rel.snapshot(d, to_src=plan.to_src), plan)
    assert ('D', '/processing/CalciumActivity/NeuronSegmentationID/neuron_001') in [v[0] for v in violations]


@pytest.mark.parametrize('first_volume', [0, 3])
def test_timestamps_to_rate_reads_back_the_same_volume_index(tmp_path, first_volume):
    source = write_old_style_nwb(tmp_path / f'old_{first_volume}.nwb', first_volume=first_volume)
    spec = make_spec(source, tmp_path)
    entry = spec['files']['samuel_test']
    with h5py.File(source, 'r') as f:
        plan = rel.make_plan(f, 'samuel_test', entry, spec)
        before = {p: centroid_volume_index(f[p]) for p in plan.converted}
    assert len(plan.converted) == 3
    dst = tmp_path / 'new.nwb'
    shutil.copyfile(source, dst)
    with h5py.File(dst, 'r+') as f:
        rel.apply_plan(f, plan)
    expected = np.arange(first_volume, first_volume + T)
    with h5py.File(dst, 'r') as f:
        for p in plan.converted:
            np.testing.assert_array_equal(before[p], expected)
            np.testing.assert_array_equal(centroid_volume_index(f[p]), expected)
            assert 'timestamps' not in f[p]
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(dst), 'r', load_namespaces=True) as io:
        series = io.read().processing['CalciumActivity']['NeuronCentroids']['neuron_001']
        assert series.timestamps is None and series.rate == 10.0
        assert series.starting_time == pytest.approx(first_volume / 10.0)
        assert series.starting_time_unit == 'seconds'


def test_converted_series_is_stored_as_pynwb_writes_the_rate_form(tmp_path):
    """starting_time: float64 scalar with a float64 rate and a variable-length string unit, as pynwb writes it."""
    from pynwb import NWBHDF5IO, NWBFile
    from pynwb.behavior import Position, SpatialSeries
    ref = tmp_path / 'ref.nwb'
    nwb = NWBFile(session_description='x', identifier='x', session_start_time=datetime.datetime.now().astimezone())
    module = nwb.create_processing_module(name='m', description='m')
    position = Position(name='p')
    position.add_spatial_series(SpatialSeries(name='s', data=np.zeros((T, 3)), reference_frame='r', rate=10.0,
                                              starting_time=0.3))
    module.add(position)
    with NWBHDF5IO(str(ref), 'w') as io:
        io.write(nwb)
    source = write_old_style_nwb(tmp_path / 'old.nwb', first_volume=3)
    spec = make_spec(source, tmp_path)
    with h5py.File(source, 'r') as f:
        plan = rel.make_plan(f, 'samuel_test', spec['files']['samuel_test'], spec)
    with h5py.File(source, 'r+') as f:
        rel.apply_plan(f, plan)
    with h5py.File(ref, 'r') as r, h5py.File(source, 'r') as f:
        want = r['processing/m/p/s/starting_time']
        got = f['processing/CalciumActivity/NeuronCentroids/neuron_001/starting_time']
        assert got.dtype == want.dtype and got.shape == want.shape and got[()] == want[()]
        assert sorted(got.attrs) == sorted(want.attrs)
        for name in want.attrs:
            assert got.attrs.get_id(name).dtype == want.attrs.get_id(name).dtype
            assert got.attrs[name] == want.attrs[name]


@pytest.mark.parametrize('kind, timestamps, match', [
    ('repeat', [0, 1, 2, 3, 3, 5, 6], 'not consecutive'),  # as in a tall (neuron, volume) series
    ('gap', [0, 1, 2, 4, 5, 6, 7], 'not consecutive'),
    ('non-integer', np.arange(T) + 0.5, 'not finite integers'),
    ('NaN', [0, 1, 2, np.nan, 4, 5, 6], 'not finite integers')])
def test_timestamps_that_are_not_volume_indices_are_refused(source, tmp_path, kind, timestamps, match):
    with h5py.File(source, 'r+') as f:
        f['processing/CalciumActivity/NeuronCentroids/neuron_003/timestamps'][:] = timestamps
    spec = make_spec(source, tmp_path)
    with h5py.File(source, 'r') as f, pytest.raises(rel.ReleaseError, match=match):
        rel.make_plan(f, 'samuel_test', spec['files']['samuel_test'], spec)


def test_spec_preconditions(source, tmp_path):
    spec = make_spec(source, tmp_path)
    entry = spec['files']['samuel_test']
    entry['set']['/general/subject/description']['expect_old'] = 'Big worm'
    with h5py.File(source, 'r') as f, pytest.raises(rel.ReleaseError, match='expected'):
        rel.make_plan(f, 'samuel_test', entry, spec)
    with pytest.raises(rel.ReleaseError, match='needs a source'):
        rel.resolve_field('/x', {'value': 1})
    with pytest.raises(rel.ReleaseError, match='source directory'):
        rel.check_out_dir(Path(source).parent, spec)


def test_listing_glob_matches_glob(tmp_path):
    """The cached glob used for the Flavell NRRD checks returns what glob.glob returns."""
    import glob
    names = ['2022-03-31-01_t0001_ch1.nrrd', '2022-03-31-01_t0001_ch2.nrrd', '2022-03-31-01_t0003_ch1.nrrd',
             '.hidden_t0001_ch1.nrrd', '12.nrrd', '7.nrrd', 'notes.txt']
    for n in names:
        (tmp_path / n).write_text('')
    cached = rel._ListingGlob()
    for pattern in ['*_t0001_ch1.nrrd', '*_t0002_ch1.nrrd', '*_ch2.nrrd', '*.nrrd', '7.nrrd', '8.nrrd',
                    '*_ch[12].nrrd', '.*']:
        p = str(tmp_path / pattern)
        assert sorted(cached.glob(p)) == sorted(glob.glob(p)), pattern
    assert cached.glob(str(tmp_path / 'missing_dir' / '*.nrrd')) == []


@needs_fixed_wbfm
def test_end_to_end_release_with_manifest(source, tmp_path):
    spec_path = tmp_path / 'spec.yaml'
    make_spec(source, tmp_path)
    out = tmp_path / 'release'
    before = rel.sha256_file(source)
    rel.main(['--out_dir', str(out), '--spec', str(spec_path), '--dry_run'])
    assert not out.exists()  # the dry run writes nothing
    rel.main(['--out_dir', str(out), '--spec', str(spec_path), '--skip_nwbinspector'])
    assert rel.sha256_file(source) == before
    assert sorted(p.name for p in out.iterdir()) == ['release_manifest.json', 'samuel_test.nwb',
                                                      'samuel_test.nwb.manifest.json']
    import json
    manifest = json.loads((out / 'release_manifest.json').read_text())
    entry = manifest['files']['samuel_test']
    assert entry['source_sha256'] == before
    assert entry['release_sha256'] == rel.sha256_file(out / 'samuel_test.nwb')
    assert entry['identifier'] == 'samuel_lab_test'
    assert {f['key'] for f in entry['patched_fields']} >= {'/identifier', '/general/optophysiology/CalciumImVol/grid_spacing'}
    assert all(f['source'] for f in entry['patched_fields'])
    assert len(entry['converted_series']) == 3
    wbfm = entry['verification']['wbfm_load']
    assert wbfm['volumes'] == [0, T - 1] and wbfm['units_release']['um_per_pixel_xy'] == 0.45
    assert entry['code']['barlow_track']['commit']
    assert entry['spec_entry_sha256']
    assert {s['attr'] for s in entry['structure'] if s['op'] == 'delete_attr'} == {'scan_line_rate'}
    assert entry['verification']['checks']['planned_values']


@needs_fixed_wbfm
def test_rerun_skips_finished_files_and_refuses_untrusted_ones(source, tmp_path, capsys):
    spec_path = tmp_path / 'spec.yaml'
    make_spec(source, tmp_path)
    out = tmp_path / 'release'
    args = ['--out_dir', str(out), '--spec', str(spec_path), '--skip_nwbinspector', '--skip_wbfm_load']
    rel.main(args)
    release, manifest = out / 'samuel_test.nwb', out / 'samuel_test.nwb.manifest.json'
    sha, mtime = rel.sha256_file(release), release.stat().st_mtime_ns
    capsys.readouterr()
    rel.main(args)  # resumes: the finished file is skipped, not rebuilt
    assert 'already released' in capsys.readouterr().out
    assert rel.sha256_file(release) == sha and release.stat().st_mtime_ns == mtime
    # A changed release file
    with open(release, 'ab') as fh:
        fh.write(b'\0')
    with pytest.raises(rel.ReleaseError, match='sha256 differs'):
        rel.main(args)
    # A release file without a manifest (a job killed between the two)
    release.unlink()
    shutil.copyfile(source, release)
    manifest.rename(tmp_path / 'saved.json')
    with pytest.raises(rel.ReleaseError, match='does not'):
        rel.main(args)
    # A release made under another spec entry
    (tmp_path / 'saved.json').rename(manifest)
    spec = yaml.safe_load(spec_path.read_text())
    spec['files']['samuel_test']['set']['/general/lab']['value'] = 'Another lab'
    spec_path.write_text(yaml.safe_dump(spec))
    with pytest.raises(rel.ReleaseError, match='spec entry changed'):
        rel.main(args)


@needs_fixed_wbfm
def test_skip_copy_if_identical_reuses_an_unpatched_partial_copy(source, tmp_path, capsys):
    spec_path = tmp_path / 'spec.yaml'
    make_spec(source, tmp_path)
    out = tmp_path / 'release'
    out.mkdir()
    shutil.copyfile(source, out / 'samuel_test.nwb.partial')
    rel.main(['--out_dir', str(out), '--spec', str(spec_path), '--skip_nwbinspector', '--skip_wbfm_load',
              '--skip_copy_if_identical'])
    assert 'byte-identical to the source; skipping the copy' in capsys.readouterr().out
    assert not (out / 'samuel_test.nwb.partial').exists() and (out / 'samuel_test.nwb').exists()


def test_rebuild_manifest_refuses_duplicate_identifiers_and_stale_entries(tmp_path):
    for name in ('a', 'b'):
        (tmp_path / f'{name}.nwb').write_bytes(b'x' * 3)
        rel.write_json(tmp_path / f'{name}.nwb.manifest.json',
                       dict(name=name, release=str(tmp_path / f'{name}.nwb'), release_bytes=3, identifier='same'))
    assert not list(tmp_path.glob('*.tmp'))
    with pytest.raises(rel.ReleaseError, match="Identifier 'same'"):
        rel.rebuild_manifest(tmp_path, 'spec.yaml')
    rel.write_json(tmp_path / 'b.nwb.manifest.json',
                   dict(name='b', release=str(tmp_path / 'b.nwb'), release_bytes=3, identifier='other'))
    assert set(rel.rebuild_manifest(tmp_path, 'spec.yaml')['files']) == {'a', 'b'}
    (tmp_path / 'b.nwb').unlink()
    with pytest.raises(rel.ReleaseError, match='missing'):
        rel.rebuild_manifest(tmp_path, 'spec.yaml')


def _relink_spec(source, tmp_path, with_link=True):
    spec = make_spec(source, tmp_path)
    entry = spec['files']['samuel_test']
    ops = [{'op': 'delete', 'path': '/general/devices/Spinning disk confocal', 'source': SOURCE}]
    if with_link:
        ops.insert(0, {'op': 'link', 'path': '/acquisition/CalciumImageSeries/device',
                       'target': '/general/devices/HarvardMicroscope', 'source': SOURCE})
    entry['structure'] = ops + entry['structure']
    return spec, entry


def test_delete_and_link_ops(tmp_path):
    (tmp_path / 'src').mkdir()
    source = write_old_style_nwb(tmp_path / 'src' / '153.nwb', extra_device=True)
    spec, entry = _relink_spec(source, tmp_path)
    with h5py.File(source, 'r') as f:
        assert f['acquisition/CalciumImageSeries'].get('device', getlink=True).path == \
            '/general/devices/Spinning disk confocal'
        plan = rel.make_plan(f, 'samuel_test', entry, spec)
    # The delete covers its own subtree only, and the link exactly its own path
    assert plan.allowed_by(('G', '/general/devices/Spinning disk confocal')) is not None
    assert plan.allowed_by(('A', '/general/devices/Spinning disk confocal', 'description')) is not None
    assert plan.allowed_by(('G', '/general/devices/Spinning disk confocal 2')) is None
    assert plan.allowed_by(('G', '/general/devices/HarvardMicroscope')) is None
    assert plan.allowed_by(('L', '/processing/CalciumActivity/CalciumSeriesSegmentation/device')) is None
    dst = tmp_path / 'copy.nwb'
    shutil.copyfile(source, dst)
    with h5py.File(dst, 'r+') as f:
        rel.apply_plan(f, plan)
    with h5py.File(dst, 'r') as f:
        assert 'Spinning disk confocal' not in f['general/devices']
        link = f['acquisition/CalciumImageSeries'].get('device', getlink=True)
        assert link.path == '/general/devices/HarvardMicroscope'
    result = rel.verify_release(source, dst, plan, entry, spec, run_wbfm=False, run_inspector=False)
    assert result['checks']['links'] == 'all soft links resolve'
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(dst), 'r', load_namespaces=True) as io:
        nwb = io.read()
        assert list(nwb.devices) == ['HarvardMicroscope']
        assert nwb.acquisition['CalciumImageSeries'].device.name == 'HarvardMicroscope'
    # A change next to the deleted device is still a violation
    with h5py.File(dst, 'r+') as f:
        f['general/devices/HarvardMicroscope'].attrs['manufacturer'] = 'edited'
    with pytest.raises(rel.ReleaseError, match='outside the allowlist'):
        rel.verify_release(source, dst, plan, entry, spec, run_wbfm=False, run_inspector=False)


def test_dangling_links_are_refused(tmp_path):
    (tmp_path / 'src').mkdir()
    source = write_old_style_nwb(tmp_path / 'src' / '153.nwb', extra_device=True)
    # Deleting the device the image series still links to: refused when planning
    spec, entry = _relink_spec(source, tmp_path, with_link=False)
    with h5py.File(source, 'r') as f, pytest.raises(rel.ReleaseError, match='deleted or moved'):
        rel.make_plan(f, 'samuel_test', entry, spec)
    # A link to a path that does not exist: refused when planning
    spec, entry = _relink_spec(source, tmp_path)
    entry['structure'][0]['target'] = '/general/devices/NoSuchMicroscope'
    with h5py.File(source, 'r') as f, pytest.raises(rel.ReleaseError, match='does not exist'):
        rel.make_plan(f, 'samuel_test', entry, spec)
    # A dangling link in a copy: the post-patch check fails
    dst = tmp_path / 'copy.nwb'
    shutil.copyfile(source, dst)
    with h5py.File(dst, 'r+') as f:
        del f['general/devices/Spinning disk confocal']
        with pytest.raises(rel.ReleaseError, match='Dangling soft links'):
            rel.check_links_resolve(f)


def test_delete_attr_refuses_an_unexpected_value(source, tmp_path):
    spec = make_spec(source, tmp_path)
    entry = spec['files']['samuel_test']
    entry['structure'][0]['expect_old'] = 1000.0
    with h5py.File(source, 'r') as f, pytest.raises(rel.ReleaseError, match='expected 1000.0'):
        rel.make_plan(f, 'samuel_test', entry, spec)
    entry['structure'][0]['attr'] = 'no_such_attribute'
    with h5py.File(source, 'r') as f, pytest.raises(rel.ReleaseError, match='not in the source'):
        rel.make_plan(f, 'samuel_test', entry, spec)


def test_verify_rechecks_the_patched_values(source, tmp_path):
    """A patched (allowlisted) value edited after the patch fails the verification."""
    spec, entry, plan, dst = _patched_copy(source, tmp_path)
    with h5py.File(dst, 'r+') as f:
        f['general/optophysiology/CalciumImVol/red/excitation_lambda'][()] = 561.0
    with pytest.raises(rel.ReleaseError, match='excitation_lambda: planned nan'):
        rel.verify_release(source, dst, plan, entry, spec, run_wbfm=False, run_inspector=False)


def test_wrong_rate_is_refused(source, tmp_path):
    """The spec's lab rate must be the rate of every series in the file."""
    spec_path = tmp_path / 'spec.yaml'
    make_spec(source, tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    spec['labs']['samuel']['rate_hz']['value'] = 5.0
    spec_path.write_text(yaml.safe_dump(spec))
    spec = rel.load_spec(spec_path)
    entry = spec['files']['samuel_test']
    with h5py.File(source, 'r') as f:
        plan = rel.make_plan(f, 'samuel_test', entry, spec)
    dst = tmp_path / 'copy.nwb'
    shutil.copyfile(source, dst)
    with h5py.File(dst, 'r+') as f:
        rel.apply_plan(f, plan)
    with pytest.raises(rel.ReleaseError, match='Rates differ from 5.0 Hz'):
        rel.verify_release(source, dst, plan, entry, spec, run_wbfm=False, run_inspector=False)


@needs_fixed_wbfm
def test_volume_index_reader_mismatch_is_refused(source, tmp_path):
    spec, entry, plan, dst = _patched_copy(source, tmp_path)
    assert 'same volume indices' in rel.check_volume_index_readers(source, dst, plan.converted)
    with h5py.File(dst, 'r+') as f:
        f['processing/CalciumActivity/NeuronCentroids/neuron_002/starting_time'][()] = 0.3  # volume 3, not 0
    with pytest.raises(rel.ReleaseError, match='neuron_002: wbfm volume index of dst differs'):
        rel.check_volume_index_readers(source, dst, plan.converted)


def test_object_datasets_are_hashed_in_full(tmp_path):
    """A change deep inside a long variable-length array changes the fingerprint (repr would elide it)."""
    values = np.arange(5000, dtype=float)
    fps = []
    for i, v in enumerate((values, np.where(values == 2500, -1., values))):
        with h5py.File(tmp_path / f'{i}.h5', 'w') as f:
            ds = f.create_dataset('v', shape=(2,), dtype=h5py.vlen_dtype(np.float64))
            ds[0], ds[1] = v, v[:3]
            fps.append(rel.dataset_fingerprint(f, ds)['sha256'])
    assert fps[0] != fps[1]


@needs_fixed_wbfm
def test_missing_dependency_fails_before_any_copy(source, tmp_path, monkeypatch):
    import sys
    import types
    spec_path = tmp_path / 'spec.yaml'
    make_spec(source, tmp_path)
    stale = types.ModuleType('gt_positions')  # a checkout from before centroid_volume_index
    monkeypatch.setitem(sys.modules, 'barlow_track.scripts.paper_scripts.revision.gt_positions', stale)
    out = tmp_path / 'release'
    with pytest.raises(rel.ReleaseError, match='lacks gt_positions.centroid_volume_index'):
        rel.main(['--out_dir', str(out), '--spec', str(spec_path)])
    assert not out.exists()


@needs_fixed_wbfm
def test_release_spec_resolves_and_matches_the_converters():
    """The real spec: every field has a source, value_from agrees with value, and the optics text is the converters'."""
    from wbfm.utils.nwb.convert_flavell_data import flavell_channel_metadata
    from wbfm.utils.nwb.utils_nwb_export import unrecorded_optics_channel_metadata
    spec = rel.load_spec()
    idents = {}
    for name, entry in spec['files'].items():
        for key, field in entry['set'].items():
            rel.resolve_field(key, field)
        rel.resolve_lab_rate(spec, entry['lab'])
        if '/identifier' in entry['set']:
            idents[name] = entry['set']['/identifier']['value']
        optics = {c: entry['set'].get(f'/general/optophysiology/CalciumImVol/{c}/description') for c in ('red', 'green')}
        if optics['red'] is None:
            continue
        if entry['lab'] == 'flavell':
            want = flavell_channel_metadata()
        else:
            want = unrecorded_optics_channel_metadata(
                "Channel 0 of the source frames, used as the red (reference) channel",
                "Channel 1 of the source frames, used as the green (GCaMP) channel")
        assert [optics['red']['value'], optics['green']['value']] == [want[0][1], want[1][1]], name
    rel.check_unique_identifiers(idents)


# ------------------------------------------------------------------ second Leifer file: StarDist + filtered GT

STATUS_CODES = dict(no_click=-1, assigned=0, excluded_coincident=1, excluded_merge=2, missed_no_mask=3,
                    missed_empty_volume=4, missed_label_not_in_metadata=5, excluded_position_screen=6,
                    excluded_corrupted_volume=7)


def _git(*args):
    import subprocess
    return subprocess.run(['git', '-C', str(rel.REPO_ROOT)] + list(args), capture_output=True, text=True,
                          check=True).stdout.strip()


def write_stardist_inputs(source, tmp_path, rev):
    """masks.zarr (T, Z, X, Y), a status file whose assigned clicks lie in their mask, the GT h5, provenances."""
    import json
    import pandas as pd
    import zarr
    d = tmp_path / 'stardist'
    d.mkdir()
    x, y, z = SHAPE
    masks = np.zeros((T, z, x, y), dtype=np.uint16)
    with h5py.File(source, 'r') as f:
        nc = f['processing/CalciumActivity/NeuronCentroids']
        names = sorted(nc)
        xyz = np.stack([nc[n]['data'][()] for n in names], axis=1)
    status = np.full((T, len(names)), STATUS_CODES['no_click'], dtype=np.int64)
    label = np.full((T, len(names)), np.nan)
    for t in range(T):
        for j in range(len(names)):
            if not np.isfinite(xyz[t, j]).all():
                continue
            if (t + j) % 4 == 3:
                status[t, j] = STATUS_CODES['excluded_position_screen']
                continue
            if (t + j) % 5 == 4:
                status[t, j] = STATUS_CODES['missed_no_mask']
                continue
            vx, vy, vz = np.clip(np.round(xyz[t, j]).astype(int), 0, np.asarray(SHAPE) - 1)
            if masks[t, vz, vx, vy]:
                status[t, j] = STATUS_CODES['excluded_merge']
                continue
            masks[t, vz, vx, vy] = 10 + j
            status[t, j], label[t, j] = STATUS_CODES['assigned'], 10 + j
    zarr.save_array(str(d / 'masks.zarr'), masks, chunks=(1, z, x, y))
    np.savez(d / 'sd_paper_status.npz', status=status, label=label, names=np.array(names),
             codes=np.array(json.dumps(STATUS_CODES)))
    counts = {k: int((status == v).sum()) for k, v in STATUS_CODES.items()}
    (d / 'sd_paper_provenance.json').write_text(json.dumps(dict(barlow_track_git=rev, created='now',
                                                                summary=dict(status_counts=counts))))
    cols = pd.MultiIndex.from_product([names, ['raw_segmentation_id', 'x']])
    gt = pd.DataFrame(np.nan, index=range(T), columns=cols)
    for j, n in enumerate(names):
        gt[(n, 'raw_segmentation_id')] = label[:, j]
    gt.to_hdf(d / 'gt_sd_paper.h5', key='df_with_missing')
    (d / 'gt_sd_paper_provenance.json').write_text(json.dumps(dict(barlow_track_git=rev, created='now')))
    strict = np.where(status == STATUS_CODES['excluded_position_screen'], STATUS_CODES['excluded_merge'], status)
    np.savez(d / 'sd_strict_status.npz', status=strict, label=label, names=np.array(names),
             codes=np.array(json.dumps(STATUS_CODES)))
    (d / 'sd_strict_provenance.json').write_text(json.dumps(dict(barlow_track_git=rev, created='now')))
    return d, masks, status, label, names


def make_stardist_spec(source, tmp_path, d, require_commit):
    spec = make_spec(source, tmp_path)
    entry = dict(spec['files']['samuel_test'], release_name='sd_test.nwb')
    seg = '/processing/CalciumActivity/CalciumSeriesSegmentation'
    entry['structure'] = list(entry['structure']) + [
        {'op': 'replace_segmentation', 'path': seg + '/data', 'zarr': str(d / 'masks.zarr'),
         'transpose': [0, 2, 3, 1], 'source': SOURCE},
        {'op': 'filter_gt', 'table': '/processing/CalciumActivity/NeuronSegmentationID',
         'centroids': '/processing/CalciumActivity/NeuronCentroids',
         'new_table': '/processing/CalciumActivity/NeuronClickStatus', 'status': str(d / 'sd_paper_status.npz'),
         'gt_h5': str(d / 'gt_sd_paper.h5'), 'require_commit': require_commit,
         'strict_status': str(d / 'sd_strict_status.npz'),
         'strict_table': '/processing/CalciumActivity/NeuronSegmentationIDStrict',
         'strict_table_description': 'strict labels, test',
         'new_table_description': 'click status, test', 'source': SOURCE}]
    entry['set'] = dict(entry['set'])
    entry['set']['/identifier'] = {'value': 'sd_lab_test', 'source': SOURCE}
    entry['set'][seg + '@description'] = {'value': 'StarDist masks', 'source': SOURCE}
    spec = {'labs': {'samuel': {'rate_hz': {'value': 10.0, 'source': SOURCE}}}, 'files': {'sd_test': entry}}
    path = tmp_path / 'sd_spec.yaml'
    path.write_text(yaml.safe_dump(spec))
    return path


@needs_fixed_wbfm
def test_stardist_release_replaces_segmentation_and_gt_and_keeps_the_rest(source, tmp_path):
    import json
    d, masks, status, label, names = write_stardist_inputs(source, tmp_path, _git('rev-parse', 'HEAD'))
    spec_path = make_stardist_spec(source, tmp_path, d, _git('rev-parse', 'HEAD~1'))
    out = tmp_path / 'release'
    rel.main(['--out_dir', str(out), '--spec', str(spec_path), '--skip_nwbinspector'])
    with h5py.File(out / 'sd_test.nwb', 'r') as f, h5py.File(source, 'r') as s:
        assert np.array_equal(f['processing/CalciumActivity/CalciumSeriesSegmentation/data'][()],
                              masks.transpose(0, 2, 3, 1))
        assert np.array_equal(f['acquisition/CalciumImageSeries/data'][()], s['acquisition/CalciumImageSeries/data'][()])
        for j, n in enumerate(names):
            got = f['processing/CalciumActivity/NeuronSegmentationID'][n][()]
            assert np.array_equal(np.isfinite(got), np.isfinite(label[:, j]))
            assert np.array_equal(got[np.isfinite(got)], label[np.isfinite(label[:, j]), j])
            assert np.array_equal(f['processing/CalciumActivity/NeuronClickStatus'][n][()], status[:, j])
            strict = f['processing/CalciumActivity/NeuronSegmentationIDStrict'][n][()]
            assert np.array_equal(np.isfinite(strict), np.isfinite(label[:, j]))
            assert np.array_equal(f['processing/CalciumActivity/NeuronCentroids'][n]['data'][()],
                                  s['processing/CalciumActivity/NeuronCentroids'][n]['data'][()], equal_nan=True)
    manifest = json.loads((out / 'sd_test.nwb.manifest.json').read_text())
    checks = manifest['verification']['checks']
    assert checks['clicks_in_masks']['assigned_clicks'] == int(np.isfinite(label).sum()) > 0
    assert checks['clicks_in_masks']['inside_their_mask'] == checks['clicks_in_masks']['assigned_clicks']
    assert checks['segmentation_equals_zarr']['volumes'] == T
    assert manifest['verification']['pynwb_validation']['new_errors'] == []
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(out / 'sd_test.nwb'), 'r', load_namespaces=True) as io:
        table = io.read().processing['CalciumActivity']['NeuronClickStatus']
        assert table.description == 'click status, test' and list(table.colnames) == names
        strict = io.read().processing['CalciumActivity']['NeuronSegmentationIDStrict']
        assert strict.description == 'strict labels, test' and list(strict.colnames) == names
    # A rerun skips the finished file, but not once an input has changed (e.g. the GT rebuilt again)
    rel.main(['--out_dir', str(out), '--spec', str(spec_path), '--skip_nwbinspector'])
    prov = d / 'gt_sd_paper_provenance.json'
    prov.write_text(prov.read_text().replace('"now"', '"later"'))
    with pytest.raises(rel.ReleaseError, match='gt_sd_paper_provenance.json changed since it was released'):
        rel.main(['--out_dir', str(out), '--spec', str(spec_path), '--skip_nwbinspector'])


def test_stardist_release_refuses_the_pre_fix_gt(source, tmp_path):
    d, *_ = write_stardist_inputs(source, tmp_path, _git('rev-parse', 'HEAD~1'))
    spec_path = make_stardist_spec(source, tmp_path, d, _git('rev-parse', 'HEAD'))
    with pytest.raises(rel.ReleaseError, match='before .* voxel-size fix'):
        rel.main(['--out_dir', str(tmp_path / 'release'), '--spec', str(spec_path), '--dry_run'])


@pytest.mark.parametrize('restored', ['sd_paper_status.npz', 'gt_sd_paper.h5', 'sd_strict_status.npz'])
def test_stardist_release_refuses_gt_equal_to_its_backup(source, tmp_path, restored):
    """A data file restored from its pre-fix backup, even under a post-fix provenance."""
    d, *_ = write_stardist_inputs(source, tmp_path, _git('rev-parse', 'HEAD'))
    p = d / restored
    shutil.copyfile(p, p.with_name(p.stem + '.xy0p3226' + p.suffix))
    spec_path = make_stardist_spec(source, tmp_path, d, _git('rev-parse', 'HEAD~1'))
    with pytest.raises(rel.ReleaseError, match='equals its pre-fix backup'):
        rel.main(['--out_dir', str(tmp_path / 'release'), '--spec', str(spec_path), '--dry_run'])


@pytest.mark.parametrize('broken', ['status clicks', 'strict labels', 'gt h5', 'mask shape', 'click outside mask'])
def test_stardist_release_refuses_inconsistent_inputs(source, tmp_path, broken):
    import json
    import pandas as pd
    import zarr
    d, masks, status, label, names = write_stardist_inputs(source, tmp_path, _git('rev-parse', 'HEAD'))
    if broken == 'status clicks':
        status[0, 0] = STATUS_CODES['no_click'] if status[0, 0] != STATUS_CODES['no_click'] else 0
        np.savez(d / 'sd_paper_status.npz', status=status, label=label, names=np.array(names),
                 codes=np.array(json.dumps(STATUS_CODES)))
        match = "clicks differ|labels are not finite|have different clicks"
    elif broken == 'strict labels':
        strict = np.load(d / 'sd_strict_status.npz')
        lab2 = strict['label'].copy()
        t, j = np.argwhere(np.isfinite(lab2))[0]
        lab2[t, j] += 1
        np.savez(d / 'sd_strict_status.npz', status=strict['status'], label=lab2, names=strict['names'],
                 codes=strict['codes'])
        match = 'different StarDist labels in the strict and paper'
    elif broken == 'gt h5':
        gt = pd.read_hdf(d / 'gt_sd_paper.h5')
        t, j = np.argwhere(np.isfinite(label))[0]
        gt.loc[t, (names[j], 'raw_segmentation_id')] += 1
        gt.to_hdf(d / 'gt_sd_paper.h5', key='df_with_missing')
        match = 'differs from the status labels'
    elif broken == 'mask shape':
        zarr.save_array(str(d / 'masks.zarr'), masks[:, :-1])
        match = 'transposed'
    else:
        j = np.flatnonzero(np.isfinite(label[0]))[0]  # volume 0: the dry run samples every 25th volume
        masks[0][masks[0] == label[0, j]] = 0
        zarr.save_array(str(d / 'masks.zarr'), masks, chunks=(1,) + masks.shape[1:])
        match = 'outside their StarDist mask'
    spec_path = make_stardist_spec(source, tmp_path, d, _git('rev-parse', 'HEAD~1'))
    with pytest.raises(rel.ReleaseError, match=match):
        rel.main(['--out_dir', str(tmp_path / 'release'), '--spec', str(spec_path), '--dry_run'])


def test_exclude_skips_named_entries_and_refuses_unknown_ones(source, tmp_path):
    spec_path = tmp_path / 'spec.yaml'
    make_spec(source, tmp_path)
    assert rel.main(['--out_dir', str(tmp_path / 'r'), '--spec', str(spec_path), '--dry_run',
                     '--exclude', 'samuel_test']) == {}
    with pytest.raises(rel.ReleaseError, match='Unknown names'):
        rel.main(['--out_dir', str(tmp_path / 'r'), '--spec', str(spec_path), '--dry_run', '--exclude', 'nope'])
