"""Table 2 (tab:dataset_accuracies): every cell recomputed from per-recording sources.

Rows and sources (all accuracies in %):
- BarlowTrack (Label Propagation): docs/paper/panels/supp_tracker/t3_per_recording.csv, variant v2 (mean over the
  five trial-59 seeds on recordings not used to select the recipe, one network on the six tuning recordings).
- BarlowTrack (HDBSCAN): the same file, variant global (default HDBSCAN on the same embeddings).
- fDNC: the fdnc_track_and_score.py records in --fdnc_dir (default /lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/fdnc_local_runs/r1m2_trial59, written
  by barlow_track/scripts/scratch/fdnc_baseline/run_r1m2_trial59.sh on the analysis machine's ~/.cache, copied there 2026-12-10), axis convention
  chosen GT-free with fdnc_paired_table.choose_convention, so the values equal fdnc_paired_table.py's paired table
  (which also verifies detections / frames / GT per recording). Its Leifer row is the older strict GT and is not used.
- Leifer fDNC and NeRVE: docs/paper/leifer_click_cohort_scores.csv, cohort 'After 30% screen' (all 108,392 kept clicks;
  fDNC on StarDist, NeRVE on its own segmentation).
- Samuel 185 (not in the files above): read from the cluster. BarlowTrack = round_sens_recipe_reps_samuel_185 trials 0-4
  (exp_results_v2.jsonl for label propagation, exp_results_global_mcs0.5_ms0.02.jsonl for HDBSCAN); fDNC =
  fdnc_baseline/r1m2_samuel_185/fdnc_results.jsonl, convention chosen GT-free exactly as fdnc_paired_table.py does. The
  pairing checks of fdnc_paired_table.py (same GT matrix, same detections, exact BarlowTrack rescore) are run and stored.
- Tracklets (the wbfm tracklet pipeline of Fieseler et al. 2025, SuperGlue features; and the same pipeline with
  BarlowTrack features): run_wbfm_tracker.paired_summary over its two fresh output roots (barlow_tracklets,
  wbfm_tracker_rerun; both tracked with one wbfm commit and seed, scored on the benchmark's own GT matrix and
  matching). One network per recording (trial 59 replicate 0; Samuel 185: its sensitivity round trial 0), so these
  are single runs, not five-seed means. Leifer: full points on the 0.25 um GT rebuild (108,488 kept clicks), while
  the other Leifer cells above are still on the 0.3226 um GT (108,392) until they are rescored.
  Also writes docs/paper/table2/tracklets_paired.csv (with commit, seed and scored points).

Writes docs/paper/table2/table2.csv (lab means, the table's cells) and table2_per_recording.csv.

Run (reads /lisc and --fdnc_dir):
  /home/charles/anaconda3/envs/wbfm/bin/python barlow_track/scripts/paper_scripts/revision/table2_numbers.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'barlow_track', 'scripts', 'scratch', 'fdnc_baseline'))
import fdnc_paired_table as fpt  # noqa: E402
sys.path.insert(0, os.path.join(REPO, 'barlow_track', 'scripts', 'scratch', 'wbfm_tracker_baseline'))
import run_wbfm_tracker as wt  # noqa: E402

DOCS = os.path.join(REPO, 'docs', 'paper')
OUT = os.path.join(DOCS, 'table2')
REV = '/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions'
S185_ROUND = os.path.join(REV, 'config_files', 'round_sens_recipe_reps_samuel_185')
S185_FDNC = os.path.join(REV, 'fdnc_baseline', 'r1m2_samuel_185')
S185_SEEDS = range(5)
LABS = ['Zimmer', 'Flavell', 'Samuel', 'Leifer']


def s185_bt(fname):
    acc = {}
    for line in open(os.path.join(S185_ROUND, fname)):
        r = json.loads(line)
        acc[int(r['tag'].split('_trial')[1].split('_')[0])] = r  # latest record per trial wins
    return [acc[i] for i in S185_SEEDS]


def samuel_185():
    lp, hd = s185_bt('exp_results_v2.jsonl'), s185_bt('exp_results_global_mcs0.5_ms0.02.jsonl')
    fd = fpt.latest_by_tag(fpt.read_jsonl(os.path.join(S185_FDNC, 'fdnc_results.jsonl')))
    chosen, conv = fpt.choose_convention(fd, 'samuel_185')
    m = conv[chosen]['multi']
    r0 = lp[0]
    tracks = os.path.join(S185_ROUND, 'tracks_v2', r0['tag'] + '.h5')
    checks = dict(gt_matrix=fpt.compare_gt(os.path.join(S185_FDNC, 'samuel_185_scored_gt.h5'), tracks),
                  detections=fpt.compare_detections(r0['emb_path'], os.path.join(S185_FDNC, 'samuel_185_detections.npz')),
                  bt_rescore=fpt.recompute_bt(tracks), bt_recorded=r0['accuracy'],
                  n_frames_equal=m['n_frames'] == r0['n_frames'], total_equal=m['total'] == r0['total'])
    ok = (checks['gt_matrix']['identical'] and checks['detections']['identical'] and checks['n_frames_equal']
          and checks['total_equal'] and abs(checks['bt_rescore']['accuracy'] - r0['accuracy']) < 1e-12)
    if not ok:
        raise RuntimeError(f'Samuel 185 pairing check failed: {checks}')
    conventions = {o: dict(vote_accuracy=c['multi']['accuracy'], vote_mean_prob=c['vote_prob']) for o, c in conv.items()}
    with open(os.path.join(OUT, 'samuel_185_checks.json'), 'w') as f:
        json.dump(dict(chosen=chosen, conventions=conventions, fdnc_tag=m['tag'],
                       bt_tags=[r['tag'] for r in lp], checks=checks), f, indent=1, default=str)
    return dict(recording='samuel_185', name='Samuel 185', lab='Samuel',
                labelprop=100 * np.mean([r['accuracy'] for r in lp]),
                hdbscan=100 * np.mean([r['accuracy'] for r in hd]),
                fdnc=100 * m['accuracy'], nerve=np.nan, n_seeds=len(lp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fdnc_dir', default='/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/fdnc_local_runs/r1m2_trial59')
    a = ap.parse_args()
    fd = fpt.latest_by_tag(fpt.read_jsonl(os.path.join(a.fdnc_dir, 'fdnc_results.jsonl')))
    t3 = pd.read_csv(os.path.join(DOCS, 'panels', 'supp_tracker', 't3_per_recording.csv'))
    v2 = t3[t3.variant == 'v2'].set_index('recording')
    hd = t3[t3.variant == 'global'].set_index('recording')
    coh = pd.read_csv(os.path.join(DOCS, 'leifer_click_cohort_scores.csv'))
    coh = coh[coh.cohort == 'After 30% screen'].set_index(['method', 'segmentation']).accuracy
    rows = []
    for rec, r in v2.iterrows():
        if r.lab == 'Leifer':
            fdnc, nerve = 100 * coh[('fDNC', 'StarDist')], 100 * coh[('NeRVE', 'NeRVE')]
        else:
            chosen, conv = fpt.choose_convention(fd, rec)
            fdnc, nerve = 100 * conv[chosen]['multi']['accuracy'], np.nan
        rows.append(dict(recording=rec, name=r['name'], lab=r.lab, labelprop=r.accuracy,
                         hdbscan=hd.loc[rec, 'accuracy'], fdnc=fdnc, nerve=nerve, n_seeds=int(r.n)))
    rows.append(samuel_185())
    per = pd.DataFrame(rows)
    paired = wt.paired_summary(wt.ALL, wt.BARLOW_ROOT, wt.SUPERGLUE_ROOT)
    paired.to_csv(os.path.join(OUT, 'tracklets_paired.csv'), index=False, float_format='%.3f')
    paired = paired.set_index('dataset')
    if set(paired.index) != set(per.recording):
        raise RuntimeError(f'tracklet recordings differ from Table 2: {sorted(set(paired.index) ^ set(per.recording))}')
    per['tracklets_superglue'] = per.recording.map(paired.superglue_percent)
    per['tracklets_barlow'] = per.recording.map(paired.barlow_tracklets_percent)
    per.to_csv(os.path.join(OUT, 'table2_per_recording.csv'), index=False, float_format='%.3f')
    tab = per.groupby('lab')[['labelprop', 'hdbscan', 'fdnc', 'nerve', 'tracklets_superglue',
                              'tracklets_barlow']].mean().reindex(LABS)
    tab['n_recordings'] = per.groupby('lab').size().reindex(LABS)
    tab.T.to_csv(os.path.join(OUT, 'table2.csv'), float_format='%.2f')
    print(per.round(2).to_string(index=False))
    print(tab.round(1).T.to_string())


if __name__ == '__main__':
    main()
