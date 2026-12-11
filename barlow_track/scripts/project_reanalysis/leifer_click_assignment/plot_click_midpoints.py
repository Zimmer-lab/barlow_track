"""Plot Leifer centroid distances and raw single-plane evidence for reviewed cases."""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import zarr
from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_XY_UM


def centroid_line_percent(rows):
    """Signed projection from reference (0%) towards rival (100%), using the triangle's side lengths."""
    return 50 * (1 + (rows.own_um**2 - rows.rival_um**2) / rows.separation_um**2)


def line_histograms(geom, examples, reviewed):
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 5.2))
    fig.subplots_adjust(top=.77, bottom=.30, left=.08, right=.98, wspace=.20)
    fig.suptitle('Where does the click fall along the line joining two nuclei?',
                 x=.08, ha='left', fontsize=16, weight='bold')
    centroid = centroid_line_percent(geom)
    panels = [
        (centroid, centroid_line_percent(reviewed), 2, '#155565', '3D StarDist centroids',
         f'All {len(geom):,} assigned clicks'),
        (100 * examples.fraction, 100 * reviewed.fraction, 5, '#934623', 'Red-channel intensity peaks',
         f'{len(examples):,} clicks passing the image search'),
    ]
    for ax, (values, selected, width, color, title, cohort) in zip(axes, panels):
        low = min(0, width * np.floor(values.min() / width))
        high = max(100, width * np.ceil(values.max() / width))
        edges = np.arange(low, high + width, width)
        ax.hist(values, bins=edges, color=color, edgecolor='white', linewidth=.4)
        ax.axvline(50, lw=1.15, ls='--', color='#252525')
        for i, percent in enumerate(selected):
            ax.plot(percent, .89 - .045*i, 'v', color='#82154b', ms=5,
                    transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_title(title + '\n' + cohort, fontsize=11)
        ax.set_xlabel('Position along line (%)')
        ax.set_ylabel(f'Clicks per {width}-point bin')
        ax.set_xlim(low, high)
        ax.spines[['top','right']].set_visible(False)
    key = '0% = assigned nucleus     50% = midpoint     100% = competing nucleus'
    if len(reviewed):
        key += '     ▼ = examples on the following page(s)'
    fig.text(.08,.16,key,
             fontsize=9)
    fig.text(.08,.10,'Centroids use the closest competing centroid to each click. Negative values project behind the assigned centroid.',
             fontsize=9)
    fig.text(.08,.05,'The peak search selected near-midpoint candidates with two same-plane peaks in one original NeRVE mask.',
             fontsize=9)
    return fig


def distributions(rows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    fig.subplots_adjust(top=.77, bottom=.25, left=.065, right=.98, wspace=.35)
    fig.suptitle('Does the manual click fall between two StarDist nuclei?', x=.065, ha='left',
                 fontsize=16, weight='bold')
    for ax, column, title, xlabel, high in zip(
            axes, ['other_mask_um', 'own_um', 'ratio'],
            ['Distance to another mask', 'Distance to assigned centroid', 'Relative centroid distances'],
            ['Distance to surface (µm)', 'Distance to centroid (µm)',
             'Nearer / farther centroid distance'], [3.9, 4, 1]):
        edges = np.linspace(0, high, 62)
        for vals, color, name in [(rows, '#155565', 'All assigned clicks'),
                                  (rows[rows.alternative_um.notna()], '#b95b21', 'Wrong-mask predictions')]:
            h, _ = np.histogram(vals[column], edges)
            ax.stairs(h / (len(vals) * np.diff(edges)), edges, color=color, label=name, linewidth=1.6)
        if column == 'other_mask_um':
            alternative = rows.alternative_um.dropna()
            h, _ = np.histogram(alternative, edges)
            ax.stairs(h / (len(alternative) * np.diff(edges)), edges,
                      color='#773373', linestyle='--', linewidth=1.2,
                      label='Chosen mask, wrong predictions')
            ax.axvline(1, color='.45', linestyle=':', lw=1)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_xlim(0, high)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Probability density')
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(.065,.075,'Leifer worm 1  •  112,996 assigned clicks  •  5,794 wrong-mask predictions, trial 59 (first replicate)',fontsize=9)
    fig.text(.065,.025,'A ratio of 1 means equal distance to the assigned centroid and the nearest competing centroid. Distances use 3D voxel spacing.',fontsize=8)
    return fig


def image_row(axes, row, sd, raw, nerve):
    z, x, y = np.rint([row.z, row.x, row.y]).astype(int)
    radius = 17
    sx, sy = slice(max(0,x-radius), x+radius+1), slice(max(0,y-radius), y+radius+1)
    plane = raw[int(row.t),sx,sy,z,0]
    orig = nerve[int(row.t),sx,sy,z]
    current = sd[int(row.t),z,sx,sy]
    lo, hi = np.percentile(plane, [2,99.7])
    for ax in axes:
        ax.imshow(plane, cmap='gray', interpolation='nearest', vmin=lo, vmax=hi)
        ax.set_xlim(-.5,plane.shape[1]-.5)
        ax.set_ylim(plane.shape[0]-.5,-.5)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[1:]:
        ax.scatter(row.y-sy.start, row.x-sx.start, s=55, marker='+', c='#10262b', lw=2)
        ax.scatter(row.y-sy.start, row.x-sx.start, s=44, marker='+', c='#40ecff', lw=1.1)
    for label, color in [(row.reference,'#79e788'),(row.rival,'#fc88dc')]:
        axes[1].contour(current==label, levels=[.5], colors=[color], linewidths=1)
    axes[2].contour(orig==row.nerve_label, levels=[.5], colors=['#ffcb62'], linewidths=1.1)
    axes[0].set_ylabel(f'{row.neuron[-3:]}  ·  frame {row.t}\nplane {z}',fontsize=9)
    axes[0].set_xlabel(f'Click {row.fraction:.0%} along the line between peaks',fontsize=8)
    axes[1].set_xlabel(f'Click {row.centroid_percent:.1f}% along the centroid line',fontsize=8)
    axes[2].set_xlabel(f'NeRVE label {int(row.nerve_label)}', fontsize=8)
    axes[0].plot([2,2+2/LEIFER_XY_UM],[plane.shape[0]-3]*2,color='white',lw=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('audit','masks','nwb','pdf'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--cases', nargs='*', help='neuron_XXX/frame, in display order')
    p.add_argument('--screen',action='store_true',help='Inspect up to 30 geometry-selected candidates')
    args = p.parse_args()
    geom = pd.read_csv(args.audit/'geometry.csv.gz')
    geom['centroid_percent'] = centroid_line_percent(geom)
    ex = pd.read_csv(args.audit/'example_candidates.csv').merge(geom,on=['t','neuron'],validate='one_to_one')
    if args.screen:
        choices = ex[(ex.fraction.between(.18,.82)) & (ex.line_offset_um<.85)].copy()
        choices['quality'] = choices.dim_at_click + choices.dip - .4*choices.line_offset_um - abs(choices.fraction-.5)
        choices=choices.sort_values('quality',ascending=False).groupby('neuron',sort=False).head(4).head(30)
    else:
        choices = ex.set_index(ex.neuron+'/'+ex.t.astype(str)).loc[args.cases or []]
    print(choices[['neuron','t','nerve_label','peak_sep_um','dim_at_click','fraction','line_offset_um','centroid_percent']].to_string(index=False))
    with h5py.File(args.nwb,'r') as nwb, PdfPages(args.pdf) as pdf:
        sd = zarr.open(str(args.masks),mode='r')
        if not args.screen:
            fig = line_histograms(geom, ex, choices)
        else:
            fig = distributions(geom)
        pdf.savefig(fig)
        plt.close(fig)
        per_page = 4
        for start in range(0,len(choices),per_page):
            group=choices.iloc[start:start+per_page]
            fig, axes = plt.subplots(len(group),3,figsize=(8.6,2.35*len(group)+1.45),squeeze=False)
            fig.subplots_adjust(top=1-.82/fig.get_figheight(),bottom=.56/fig.get_figheight(), hspace=.20,wspace=.04)
            fig.suptitle('Manual clicks between two intensity peaks', x=.085,ha='left',weight='bold',fontsize=15)
            for ax,title in zip(axes[0],['Raw nuclear signal','StarDist masks + click','Original NeRVE mask + click']):
                ax.set_title(title,fontsize=10)
            for axis,row in zip(axes,group.itertuples()):
                image_row(axis,row,sd,nwb['acquisition/CalciumImageSeries/data'],
                          nwb['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data'])
            fig.text(.085,.02,'Same red-channel optical slice in each row. Cyan cross = manual click. White scale bar = 2 µm.',fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)
        if not args.screen:
            fig = distributions(geom)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == '__main__':
    main()
