"""Shared paths for the novel-condition projects (Fig. 4 / S2); everything comes from conditions.yaml."""
from pathlib import Path

import yaml

CONDITIONS_YAML = Path(__file__).with_name('conditions.yaml')

# Panel order in the figures
MAIN = ['fast', 'high_mag', 'larval']
SUPP = ['neuropal', 'marker']
BOXPLOT = ['marker', 'neuropal', 'baseline', 'larval', 'fast', 'high_mag']


def load_conditions(path=CONDITIONS_YAML):
    cfg = yaml.safe_load(Path(path).read_text())
    for key, c in cfg['conditions'].items():
        c['key'] = key
        c.setdefault('retrack', True)
        c['original_dir'] = str(Path(c['original']).parent)
        if c['retrack']:
            c['new_dir'] = str(Path(cfg['new_projects_root']) / key / Path(c['original_dir']).name)
            c['new'] = str(Path(c['new_dir']) / 'project_config.yaml')
        else:
            c['new_dir'], c['new'] = c['original_dir'], c['original']
    return cfg


def select(cfg, keys=None, retrack_only=False):
    out = [c for k, c in cfg['conditions'].items() if not keys or k in keys]
    if keys:
        unknown = set(keys) - set(cfg['conditions'])
        if unknown:
            raise KeyError(f'Unknown conditions {sorted(unknown)}; known: {sorted(cfg["conditions"])}')
    return [c for c in out if c['retrack'] or not retrack_only]


def git_commit(repo_dir):
    import subprocess
    try:
        sha = subprocess.check_output(['git', '-C', str(repo_dir), 'rev-parse', '--short', 'HEAD'], text=True).strip()
        dirty = subprocess.call(['git', '-C', str(repo_dir), 'diff', '--quiet', 'HEAD']) != 0
        return sha + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'
