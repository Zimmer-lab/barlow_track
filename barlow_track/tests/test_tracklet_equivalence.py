"""Compare 2a and trained evaluation before clustering, in detection row order."""
import logging
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def test_synthetic_shuffled_detections(monkeypatch, tmp_path):
    import torch
    from barlow_track.utils import barlow
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.segmentation.util.utils_metadata import DetectedNeurons

    class TinyModel(torch.nn.Module):
        def fused_descriptors(self, crops, kpts):
            # Keep both the crop and position observable in every output row.
            return torch.cat([kpts, crops[:, :, 2, 3, 3]], dim=1)

    args = SimpleNamespace(embedding_dim=4, projector='4', projector_final=4, target_sz_z=4, target_sz_xy=6)
    monkeypatch.setattr(barlow, 'load_barlow_model', lambda _: (torch.device('cpu'), TinyModel(), args))
    masks = [41, 7, 92]
    points = [[1.7, 2.4, 3.8], [2.9, 8.3, 10.1], [4.1, 5.2, 7.6]]
    metadata = pd.DataFrame(dict(centroids=points, label=masks, total_brightness=50, neuron_volume=10),
                            index=masks)
    path = tmp_path / 'metadata.pickle'
    pd.to_pickle({0: metadata}, path)
    names = ['neuron_003', 'neuron_001', 'neuron_002']
    columns = pd.MultiIndex.from_product([names, ['raw_segmentation_id']])
    project = SimpleNamespace(num_frames=1, segmentation_metadata=DetectedNeurons(str(path)),
                              red_data=np.random.default_rng(42).integers(0, 1000, (1, 6, 12, 14), dtype=np.uint16),
                              final_tracks=pd.DataFrame([masks], columns=columns), finished_neuron_names=lambda: names)
    monkeypatch.setattr(ProjectData, 'load_final_project_data', staticmethod(lambda *a, **kw: project))
    raw = _compare_frame(monkeypatch, tmp_path, project, 'synthetic', 'tiny.pth')
    assert raw == [1, 2, 0]


@pytest.mark.skipif(not os.environ.get('SAMUEL_153_PROJECT'), reason='needs Samuel 153 project and paper weights')
def test_2a_matches_trained_evaluation(monkeypatch, tmp_path):
    from barlow_track.scripts.scratch.wbfm_tracker_baseline.run_wbfm_tracker import paper_checkpoint
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ConfigFileWithProjectContext

    # ProjectData normally creates a log beside the project config even for reads.
    monkeypatch.setattr('wbfm.utils.projects.project_config_classes.setup_logger_object',
                        lambda *a, **kw: logging.getLogger(__name__))
    monkeypatch.setattr(ConfigFileWithProjectContext, 'update_self_on_disk',
                        lambda *a, **kw: pytest.fail('project should be read-only'))
    cfg = os.environ['SAMUEL_153_PROJECT']
    checkpoint = paper_checkpoint('samuel')
    project = ProjectData.load_final_project_data(cfg, allow_hybrid_loading=True, verbose=0)
    _compare_frame(monkeypatch, tmp_path, project, cfg, checkpoint)


def _compare_frame(monkeypatch, tmp_path, project, cfg, checkpoint):
    from barlow_track.scripts import eval_accuracy as evaluation
    from wbfm.utils.neuron_matching.feature_pipeline import calculate_frame_objects_full_video

    frame = calculate_frame_objects_full_video(
        project.red_data, [0], video_fname=None, project_data=project, use_barlow_network=True,
        encoder_opt=dict(network_path=checkpoint, use_projection_space=False),
        preprocessing_settings=SimpleNamespace(alpha_is_ready=True, alpha_red=1))[0]

    # Run the evaluator's independent project loader, crop extraction and model load.
    # Stop at its cache boundary, before SVD, clustering or any writes.
    class Embedded(Exception):
        pass

    captured = {}

    def capture(path, **arrays):
        captured.update(arrays)
        raise Embedded

    monkeypatch.setattr(evaluation, '_save_embeddings', capture)
    args = evaluation._parse_args(['--mode', 'trained', '--weights', checkpoint, '--source', 'project',
                                   '--project', cfg, '--gt', cfg, '--device', 'cpu', '--max_frames', '1',
                                   '--emb_dir', str(tmp_path)])
    with pytest.raises(Embedded):
        evaluation.run_eval(args)

    # Evaluation sorts by neuron name. Only its explicit raw indices can undo that permutation.
    expected = captured['X']
    raw = []
    for i in range(len(expected)):
        t, row, mask = captured['lin_to_t_seg'][i]
        assert t == 0 and project.segmentation_metadata.i_in_array_to_mask_index(t, row) == mask
        raw.append(row)
    assert sorted(raw) == list(range(len(frame.neuron_locs)))
    assert frame.features_to_neurons == {i: i for i in range(len(raw))}
    expected = expected[np.argsort(raw)]
    delta = np.abs(frame.all_features - expected)
    print(f'{expected.shape}, {np.count_nonzero(np.argsort(raw) != np.arange(len(raw)))} reordered rows, '
          f'max abs error {delta.max():.8g}')
    np.testing.assert_allclose(frame.all_features, expected, rtol=1e-5, atol=1e-5)
    return raw
