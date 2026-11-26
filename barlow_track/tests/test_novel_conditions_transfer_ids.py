"""transfer_ids: manual IDs follow masks from original tracks to re-tracked ones."""
import numpy as np
import pandas as pd

from barlow_track.scripts.paper_scripts.revision.novel_conditions.transfer_ids import transfer


def _tracks(seg):
    """seg: dict name -> list of raw_segmentation_id per volume (np.nan = absent)."""
    cols = pd.MultiIndex.from_product([list(seg), ['raw_segmentation_id', 'x']])
    df = pd.DataFrame(index=range(len(next(iter(seg.values())))), columns=cols, dtype=float)
    for name, ids in seg.items():
        df[(name, 'raw_segmentation_id')] = ids
        df[(name, 'x')] = 0.0
    return df


def _ids(rows):
    return pd.DataFrame([dict(**{'Neuron ID': n, 'ID1': i, 'Certainty': 2, 'Finished?': True}) for n, i in rows])


def test_ids_follow_masks_and_low_agreement_is_not_written():
    old = _tracks({'neuron_001': [1, 1, 1, 1], 'neuron_002': [2, 2, 2, 2], 'neuron_003': [3, 3, np.nan, 3]})
    # New names are shuffled; neuron_B swaps to mask 5 for the last two volumes (agreement 0.5 with neuron_002)
    new = _tracks({'neuron_A': [3, 3, np.nan, 3], 'neuron_B': [2, 2, 5, 5], 'neuron_C': [1, 1, 1, 1],
                   'neuron_D': [np.nan, np.nan, 2, 2]})
    ids = _ids([('neuron_001', 'AVAL'), ('neuron_002', 'RID'), ('neuron_003', 'neuron_003')])  # 003 unnamed

    df_new, report = transfer(old, new, ids, min_agreement=0.6)

    rep = report.set_index('id')
    assert set(rep.index) == {'AVAL', 'RID'}
    assert rep.loc['AVAL', 'new_name'] == 'neuron_C' and rep.loc['AVAL', 'agreement'] == 1.0
    assert rep.loc['RID', 'new_name'] in ('neuron_B', 'neuron_D') and rep.loc['RID', 'agreement'] == 0.5
    assert not rep.loc['RID', 'written']

    by_name = df_new.set_index('Neuron ID')
    assert list(df_new['Neuron ID']) == ['neuron_A', 'neuron_B', 'neuron_C', 'neuron_D']
    assert by_name.loc['neuron_C', 'ID1'] == 'AVAL' and by_name.loc['neuron_C', 'Certainty'] == 2
    assert by_name['ID1'].notna().sum() == 1


def test_one_to_one_assignment():
    # Two IDs whose best new track is the same; Hungarian gives each its own
    old = _tracks({'n1': [1, 1, 1, 1], 'n2': [1, 1, 2, 2]})
    new = _tracks({'a': [1, 1, 1, 1], 'b': [np.nan, np.nan, 2, 2]})
    _, report = transfer(old, new, _ids([('n1', 'X'), ('n2', 'Y')]))
    rep = report.set_index('id')
    assert rep.loc['X', 'new_name'] == 'a' and rep.loc['Y', 'new_name'] == 'b'
