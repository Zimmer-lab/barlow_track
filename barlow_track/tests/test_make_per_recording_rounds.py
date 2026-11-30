from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
from barlow_track.scripts.scratch.make_per_recording_rounds import _PROJECT_VOXEL_UM, TRAIN_PROJECTS, round_files

BASE = dict(epochs=30, target_sz_z=8, wandb_name='x')
GRID = dict(train_hours=72, hyperparameters=[])


def test_leifer_paper_round_scores_the_paper_gt_with_gt_valid():
    cfg, tpl = round_files('r', 'leifer_stardist_paper', BASE, GRID, z_scale_from_voxels=True)
    assert tpl['objective_dataset'] == 'leifer_stardist_paper'
    assert tpl['objective_source'] == 'project'
    assert tpl['objective_gt'] == DATASETS['leifer_stardist_paper']['gt']
    assert tpl['objective_gt_matching'] == 'gt_valid'
    # trains on the plain StarDist crops, with the Leifer voxel aspect (as trial 59's Leifer network: 4.65)
    assert cfg['project_path'] == TRAIN_PROJECTS['leifer_stardist_strict']
    assert cfg['visnet_z_scale'] == 4.65


def test_labels_without_fixed_matching_keep_the_default():
    _, tpl = round_files('r', 'leifer_stardist_strict', BASE, GRID)
    assert 'objective_gt_matching' not in tpl


def test_every_project_source_non_zimmer_label_has_a_voxel_size():
    # voxel_aspect falls back to the Zimmer aspect for project-source labels missing from the table
    for label in TRAIN_PROJECTS:
        if DATASETS[label]['source'] == 'project' and not label.startswith('zimmer'):
            assert label in _PROJECT_VOXEL_UM, label
