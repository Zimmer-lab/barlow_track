"""Check Yu et al.'s pairwise metric on the local release across five fixed templates.

Use their point clouds, trained model, Hungarian matching (five outlier columns)
and full NeRVE trackIdx. Report mean pair accuracy and its pooled counterpart.
"""
import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
import torch


def score_template(clouds,tracks,model,ref):
    ref_cloud = clouds[ref]
    ref_ids = ref_cloud[:,3]
    def track_ids(t):
        n = len(tracks[t]['rawPoints'])
        assert n == len(clouds[t])
        return tracks[t]['trackIdx'][:n,0]
    native_ref = track_ids(ref)
    ref_lookup = {identity:i for i,identity in enumerate(native_ref) if identity>0}
    rows = []
    times = sorted(set(clouds)-{ref})
    with torch.no_grad():
        for start in range(0,len(times),12):
            group = times[start:start+12]
            batch = [ref_cloud[:,:3]]+[clouds[t][:,:3] for t in group]
            _,output = model(batch,ref_idx=0,mode='eval')
            for idx,t in enumerate(group,1):
                ids = clouds[t][:,3]
                scored = (ids>=0)&np.isin(ids,ref_ids)
                assert len(np.unique(ids[scored]))==scored.sum() and scored.any()
                logits = output['p_m'][idx,:len(ids)].cpu().numpy()
                costs = np.column_stack([logits[:,:-1],np.repeat(logits[:,-1:],5,axis=1)])
                a,b = linear_sum_assignment(-costs)
                predicted = np.full(len(ids),-1.)
                valid = b<len(ref_ids)
                predicted[a[valid]] = ref_ids[b[valid]]
                native = np.array([ref_ids[ref_lookup[i]] if i in ref_lookup else -1 for i in track_ids(t)])
                for method,result in [('fDNC',predicted),('NeRVE',native)]:
                    n = int(scored.sum())
                    hits = int(np.sum((ids==result)&scored))
                    rows.append(dict(template=ref,t=t,method=method,matches=n,correct=hits,accuracy=hits/n))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fdnc',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    sys.path.insert(0,str(args.fdnc))
    from fDNC.src.model import NIT_Registration
    with ZipFile(args.fdnc/'Data/test_tracking.zip') as archive:
        clouds = {int(Path(name).stem.split('_')[-1]):np.load(BytesIO(archive.read(name)))
                  for name in archive.namelist() if name.endswith('.npy')}
    with ZipFile(args.fdnc/'Data/NERVE.zip') as archive:
        tracks = loadmat(BytesIO(archive.read('NERVE/PointsStatsNew2.mat')))['pointStatsNew'][0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    model = NIT_Registration(input_dim=3,n_hidden=128,cuda=device.type=='cuda',n_layer=6,p_rotate=0,feat_trans=0)
    weights = torch.load(args.fdnc/'fDNC/model/model.bin',map_location='cpu')
    model.load_state_dict(weights['state_dict'])
    model.to(device).eval()
    # Pre-specified temporal coverage. Every template is reported separately.
    ordered = sorted(clouds)
    refs = [ordered[i] for i in np.linspace(0,len(ordered)-1,5).round().astype(int)]
    rows = []
    for ref in refs:
        rows.extend(score_template(clouds,tracks,model,ref))
    records = pd.DataFrame(rows)
    summary = records.groupby(['template','method']).agg(test_volumes=('t','size'),correct=('correct','sum'),
                    matches=('matches','sum'),mean_pair_accuracy=('accuracy','mean')).reset_index()
    summary['pooled_accuracy'] = summary.correct/summary.matches
    assert (summary.test_volumes==len(clouds)-1).all()
    print(summary.to_string(index=False))
    summary.to_csv(args.out,index=False)


if __name__=='__main__':
    main()
