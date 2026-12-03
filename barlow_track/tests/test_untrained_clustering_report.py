"""untrained_clustering_report.py on fake rounds (no projects)."""
import json

import numpy as np
import pytest

from barlow_track.scripts.scratch.round_sens_src import untrained_clustering_report as ucr


def _jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')


def test_table_pairs_untrained_rounds_with_trial59(tmp_path):
    u = tmp_path / 'round_sens_untrained_zimmer_1210'
    _jsonl(u / 'exp_results.jsonl', [dict(tag=f'round_sens_untrained_zimmer_1210_trial{n}_zimmer_1210',
                                          lab='zimmer_1210', accuracy=a) for n, a in enumerate([0.8, 0.9])])
    _jsonl(u / 'exp_results.jsonl', [dict(tag='round_sens_untrained_zimmer_1210_trial0_zimmer_1210',
                                          lab='zimmer_1210', accuracy=0.85)])  # latest record per tag wins
    _jsonl(u / 'exp_results_global_mcs0.5_ms0.02.jsonl',
           [dict(tag='round_sens_untrained_zimmer_1210_trial0_zimmer_1210', lab='zimmer_1210', accuracy=0.5)])
    s = tmp_path / 'round_shared_v1'
    _jsonl(s / 'exp_results_v2.jsonl', [dict(tag='round_shared_v1_trial59_zimmer_1210', lab='zimmer_1210', accuracy=0.95),
                                        dict(tag='round_shared_v1_trial58_zimmer_1210', lab='zimmer_1210', accuracy=0.1),
                                        dict(tag='round_shared_v1_trial59_samuel_137', lab='samuel_137', accuracy=0.1)])
    t = ucr.table(str(tmp_path), ['zimmer_1210'])
    r = t.loc['zimmer_1210']
    assert r['untrained_labelprop_mean'] == pytest.approx(87.5) and r['untrained_labelprop_n'] == 2
    assert r['untrained_labelprop_sd'] == pytest.approx(np.std([85, 90], ddof=1))
    assert r['untrained_hdbscan_mean'] == pytest.approx(50) and np.isnan(r['untrained_hdbscan_sd'])
    assert r['untrained_hdbscan_excl_n'] == 0
    assert r['trained_labelprop_mean'] == pytest.approx(95) and r['trained_labelprop_n'] == 1
    assert '87.5 ±3.5 (2)' in ucr.fmt(t).loc['zimmer_1210', 'untrained_labelprop']
