"""Describe the distribution of centroid-line projections in supplement panel D.

The threshold is the rightward crossing where the highest-mean component's
posterior exceeds one half. Components describe geometry, without error labels.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.signal import find_peaks
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits


def fit(values, components, cohort):
    x = values.to_numpy()[:, None]
    model = GaussianMixture(n_components=components,n_init=3,random_state=2026,
                            tol=1e-5,max_iter=500)
    model.fit(x)
    if not model.converged_:
        raise ValueError('Mixture fit did not converge')
    means = model.means_.ravel()
    grid = np.linspace(x.min()-5,x.max()+5,3001)[:,None]
    density = np.exp(model.score_samples(grid))
    modes = find_peaks(density)[0]
    high = means.argmax()
    crossing = np.nan
    if components>1:
        posterior = model.predict_proba(grid)[:,high]-.5
        rises = np.flatnonzero((posterior[:-1]<0)&(posterior[1:]>=0)&(grid[:-1,0]>=0))
        if len(rises)==1:
            i = rises[0]
            crossing = brentq(lambda z:model.predict_proba([[z]])[0,high]-.5,grid[i,0],grid[i+1,0])
    return [dict(cohort=cohort,n=len(x),components=components,rank=rank,mean=means[k],
                 sd=model.covariances_[k,0,0]**.5,weight=model.weights_[k],bic=model.bic(x),
                 modes=len(modes),upper_crossover=crossing,
                 at_or_above=int((x>=crossing).sum()) if np.isfinite(crossing) else np.nan)
            for rank,k in enumerate(np.argsort(means),1)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clicks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    data = pd.read_csv(args.clicks)
    eligible = data[(data.nearest_click_um>=1)&data.projection.notna()]
    rows = []
    with threadpool_limits(limits=1):
        for k in [1,2,3,4]:
            rows.extend(fit(eligible.projection,k,'all'))
        for i,volumes in enumerate(np.array_split(np.sort(eligible.t.unique()),4),1):
            rows.extend(fit(eligible.loc[eligible.t.isin(volumes),'projection'],2,f'time block {i}'))
    result = pd.DataFrame(rows)
    result.to_csv(args.out,index=False)
    print(result.to_string(index=False))


if __name__=='__main__':
    main()
