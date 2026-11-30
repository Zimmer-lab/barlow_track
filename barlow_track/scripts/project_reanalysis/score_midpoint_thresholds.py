"""Score fixed Leifer tracks after excluding assigned clicks by their projected position."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plot_click_midpoints import centroid_line_percent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--status', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    clicks = pd.read_csv(args.audit / 'geometry.csv.gz').set_index(['t', 'neuron'], verify_integrity=True)
    peaks = pd.read_csv(args.audit / 'example_candidates.csv').set_index(['t', 'neuron'], verify_integrity=True)
    with np.load(args.status, allow_pickle=True) as strict:
        status = strict['status']
        t, j = np.where(status == 0)
        assigned = pd.MultiIndex.from_arrays([t, strict['names'].astype(str)[j]], names=clicks.index.names)
        assert clicks.index.sort_values().equals(assigned.sort_values())
        np.testing.assert_array_equal(clicks.loc[assigned, 'reference'], strict['label'][t, j])
        kept_count = np.isin(status, [0, 3, 4, 5]).sum()
    correct = clicks.prediction.eq(clicks.reference)
    assert correct.equals(clicks.correct)
    assert peaks.index.isin(clicks.index).all()

    results = []

    def score(metric, lower, upper, removed):
        n_removed = len(removed)
        removed_correct = int(correct.loc[removed].sum())
        remaining_correct = int(correct.sum()) - removed_correct
        results.append(dict(metric=metric, lower_percent=lower, upper_percent=upper,
                            removed=n_removed, removed_correct=removed_correct,
                            removed_errors=n_removed-removed_correct, correct=remaining_correct,
                            kept=kept_count-n_removed, accuracy=remaining_correct/(kept_count-n_removed),
                            accuracy_assigned=remaining_correct/(len(clicks)-n_removed)))

    score('strict', None, None, clicks.index[:0])
    for metric, positions in [('3D centroid line', centroid_line_percent(clicks)),
                              ('2D peak line in selected candidates', 100*peaks.fraction)]:
        for lower in [20, 25, 30, 35, 40, 45, 50]:
            score(metric, lower, None, positions.index[positions >= lower])
        for lower in [40, 45]:
            upper = 100-lower
            score(metric, lower, upper, positions.index[positions.between(lower, upper)])
    pd.DataFrame(results).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
