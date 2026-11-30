"""Synthetic checks for project_reanalysis/leifer_click_assignment/leifer_click_rules.py (no real project needed)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/project_reanalysis/leifer_click_assignment/leifer_click_rules.py'
spec = importlib.util.spec_from_file_location('leifer_click_rules', SCRIPT)
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)

CODES = dict(no_click=-1, assigned=0, excluded_coincident=1, excluded_merge=2, missed_no_mask=3,
             missed_empty_volume=4, missed_label_not_in_metadata=5)


def _clicks():
    """Seven clicks in volumes 0, 1 and corrupted volume 78 (row index = t)."""
    return pd.DataFrame(dict(
        t=[0, 0, 0, 0, 1, 1, 78],
        j=[0, 1, 2, 3, 0, 1, 0],
        neuron=['A', 'B', 'C', 'D', 'A', 'B', 'A'],
        sd_label=[5, 6, 6, 0, 7, 8, 0],
        nerve_label=[1, 2, 2, 0, 1, 2, 0],
        # click 0/4 of volume 1 also coincident AND screened: coincident wins
        nearest_click_um=[3., 3., 3., 3., .5, .5, 3.],
        position=[10., 20., 25., 5., 50., 5., 45.],
        projection=[10., 20., 25., 5., 50., 5., 45.]))


def test_precedence_corrupted_then_coincident_then_screen():
    c = _clicks()
    c.loc[0, 'position'] = 30.  # at the cutoff is screened
    reason = rules.exclusion_reason(c)
    assert reason.tolist() == ['position_screen', '', '', '', 'coincident', 'coincident', 'corrupted_volume']


def test_fates_recount_shared_masks_after_exclusions():
    c = _clicks()
    c.loc[1, 'position'] = 40.  # B screened out: C becomes alone in mask 6
    fates = rules.fate_table(c)
    assert fates.fate.tolist() == ['Unique mask', 'Excluded', 'Unique mask', 'Off-mask miss',
                                   'Excluded', 'Excluded', 'Excluded']
    fates = rules.fate_table(_clicks())
    assert fates.fate.tolist()[:4] == ['Unique mask', 'Shared-mask miss', 'Shared-mask miss', 'Off-mask miss']


def _base(c):
    """Base strict status consistent with the clicks: coincident clicks are already excluded there."""
    status = np.full((79, 4), CODES['no_click'])
    label = np.full((79, 4), np.nan)
    for r in c.itertuples():
        status[r.t, r.j] = (CODES['excluded_coincident'] if r.nearest_click_um < 1 else
                            CODES['missed_empty_volume'] if r.t == 78 else
                            CODES['assigned'] if r.sd_label > 0 else CODES['missed_no_mask'])
        if status[r.t, r.j] == CODES['assigned']:
            label[r.t, r.j] = r.sd_label
    return status, label


def test_paper_status_codes_and_labels():
    c = _clicks()
    status, label = _base(c)
    new, lab, codes = rules.paper_status(status, label, CODES, rules.fate_table(c))
    assert codes['excluded_position_screen'] == 6 and codes['excluded_corrupted_volume'] == 7
    assert new[0, :4].tolist() == [0, 2, 2, 3]  # unique, two shared-mask misses, off-mask
    assert new[1, :2].tolist() == [1, 1] and new[78, 0] == 7
    assert (new[2:78] == -1).all() and new[0, 3] == 3
    assert lab[0, 0] == 5 and np.isnan(lab[0, 1:]).all() and np.isnan(lab[1]).all()
    assert int((new == 0).sum()) == int(np.isfinite(lab).sum()) == 1


def test_paper_status_rejects_mismatched_inputs():
    c = _clicks()
    status, label = _base(c)
    with pytest.raises(ValueError, match='same clicks'):
        rules.paper_status(status, label, CODES, rules.fate_table(c.iloc[:-1]))
    label[0, 0] = 9  # base assigned a different StarDist label
    with pytest.raises(ValueError, match='disagree'):
        rules.paper_status(status, label, CODES, rules.fate_table(c))


def test_cli_writes_status_fates_and_provenance(tmp_path, monkeypatch):
    c = _clicks()
    status, label = _base(c)
    c.to_csv(tmp_path / 'clicks.csv.gz', index=False)
    np.savez(tmp_path / 'sd_strict_status.npz', status=status, label=label, names=np.array(list('ABCD')),
             codes=np.array(json.dumps(CODES)))
    out = tmp_path / 'sd_paper_status.npz'
    monkeypatch.setattr('sys.argv', ['x', '--clicks', str(tmp_path / 'clicks.csv.gz'),
                                      '--base', str(tmp_path / 'sd_strict_status.npz'),
                                      '--fates', str(tmp_path / 'fates.csv.gz'), '--out', str(out)])
    rules.main()
    prov = json.loads((tmp_path / 'sd_paper_provenance.json').read_text())
    assert prov['summary']['kept'] == 4 and prov['summary']['all_kept_factor'] == 0.25
    assert prov['summary']['excluded'] == {'coincident': 2, 'corrupted_volume': 1}
    assert pd.read_csv(tmp_path / 'fates.csv.gz').fate.eq('Unique mask').sum() == 1
    with np.load(out) as f:
        assert json.loads(str(f['codes']))['excluded_position_screen'] == 6
