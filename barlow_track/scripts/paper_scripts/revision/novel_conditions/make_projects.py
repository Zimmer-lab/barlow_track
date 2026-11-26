"""Create the re-tracking projects for the novel conditions (Fig. 4 / S2) with wbfm make_project_like.

The new project links preprocessing, segmentation and training_data to the original project (absolute paths), so it
uses the original segmentation and only gets new tracks and traces. It also gets:
  - tracking config: label propagation with the recipe and seed of conditions.yaml, final tracks = barlow tracker
  - snakemake config: use_barlow_tracker true and barlow_model_path = the revision network, so the project
    records which network tracked it (and can be re-run with the normal pipeline)
  - a copy of the original behavior/ folder (annotations, and the kymograph that wbfm uses to mask tracking failures)
  - provenance.yaml
Manual neuron IDs are moved over after tracking by transfer_ids.py.

Idempotent: an existing project is only re-configured. Run from the barlow_track repo root:

    python -m barlow_track.scripts.paper_scripts.revision.novel_conditions.make_projects [--conditions fast ...] [--dry]
"""
import argparse
import datetime
import shutil
from pathlib import Path

import yaml

from barlow_track.scripts.paper_scripts.revision.novel_conditions.common import git_commit, load_conditions, select

STEPS_TO_KEEP = ['preprocessing', 'segmentation', 'training_data']
REPO = Path(__file__).resolve().parents[5]


def _set_keys(cfg_file, updates):
    """Update a SubfolderConfigFile on disk, returning the previous values."""
    old = {k: cfg_file.config.get(k) for k in updates}
    cfg_file.config.update(updates)
    cfg_file.update_self_on_disk()
    return old


def make_one(c, cfg, dry=False):
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig, make_project_like

    new_dir = Path(c['new_dir'])
    print(f"[{c['key']}] {c['original_dir']}\n    -> {new_dir}")
    if dry:
        return
    if not new_dir.exists():
        new_dir.parent.mkdir(parents=True, exist_ok=True)
        make_project_like(c['original'], target_directory=str(new_dir.parent), steps_to_keep=STEPS_TO_KEEP, verbose=0)
    else:
        print('    exists; re-configuring only')

    project_cfg = ModularProjectConfig(c['new'])
    t = cfg['tracking']
    track_cfg = project_cfg.get_tracking_config()
    bt = track_cfg.config.get('barlow_tracker')
    bt = dict(bt) if isinstance(bt, dict) else {}  # older projects stored a bare string here
    bt['tracking_mode'] = t['tracking_mode']
    _set_keys(track_cfg, dict(
        barlow_tracker=bt,
        labelprop_recipe=t['labelprop_recipe'],
        seed=t['seed'],
        descriptor_stage=t['descriptor_stage'],
        final_3d_tracks_df='3-tracking/barlow_tracker/df_barlow_tracks.h5',
    ))
    _set_keys(project_cfg.get_snakemake_config(), dict(use_barlow_tracker=True, barlow_model_path=cfg['network']))

    # Behavior: identical recording, so copy the original folder (skips files already present)
    src_beh = Path(c['original_dir']) / 'behavior'
    if src_beh.exists():
        for f in src_beh.rglob('*'):
            dst = new_dir / 'behavior' / f.relative_to(src_beh)
            if f.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            elif not dst.exists() or f.name == 'behavior_config.yaml':
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)

    prov = new_dir / 'provenance.yaml'
    if not prov.exists():
        prov.write_text(yaml.safe_dump(dict(
            purpose=f"BarlowTrack revision, novel condition '{c['label']}' ({c['figure']} {c['panels']})",
            original_project=c['original'],
            original_network=c.get('original_network'),
            network=cfg['network'],
            tracking=cfg['tracking'],
            linked_steps=STEPS_TO_KEEP,
            created=datetime.datetime.now().isoformat(timespec='seconds'),
            barlow_track_commit=git_commit(REPO),
        ), sort_keys=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--conditions', nargs='*', help='condition keys (default: all re-tracked conditions)')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    cfg = load_conditions()
    for c in select(cfg, a.conditions, retrack_only=True):
        make_one(c, cfg, dry=a.dry)


if __name__ == '__main__':
    main()
