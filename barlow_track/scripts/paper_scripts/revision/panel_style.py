"""Shared style and output helpers for the revision's figure panels (one SVG per panel, assembled in Inkscape).

Pipeline: each figure script draws every panel as its own matplotlib figure at its final physical size and saves it
with save_panel() (editable SVG text, so Inkscape can restyle it, plus a PNG preview). compose_layout() nests the
panel SVGs into one page-sized SVG as a starting layout; the final arrangement, panel letters and text outlining for
\\includesvg happen in Inkscape.

Springer Nature widths: single column 84 mm, 1.5 column 129 mm, full width 174 mm; page height up to 234 mm.
Text: 7 pt (6 pt minimum for tick labels), Arial/Helvetica.
"""
import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MM = 1 / 25.4  # inches per mm
WIDTH_MM = {'single': 84, 'onehalf': 129, 'full': 174}
FONT = 7
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'

# lab identity colours (as in figure3_benchmark.py)
LAB_COLORS = {'Zimmer': '#4c79a7', 'Leifer': '#ed8519', 'Flavell': '#299735', 'Samuel': '#865ab0'}
# tracker colours (validated categorical slots 1-2; as in untrained_tracker_figure.py)
TRACKER_COLORS = {'labelprop': '#257de0', 'hdbscan': '#f47230'}

NAMES = {
    'zimmer_1128': 'Zimmer 1128', 'zimmer_1123': 'Zimmer 1123', 'zimmer_1210': 'Zimmer 1210',
    'leifer_stardist_paper': 'Leifer worm 1', 'leifer_stardist_strict': 'Leifer worm 1 (strict)',
    'flavell': 'Flavell 03-31-01', 'flavell_2022031603': 'Flavell 03-16-03', 'flavell_2022033001': 'Flavell 03-30-01',
    'flavell_2022032402': 'Flavell 03-24-02', 'flavell_2022033002': 'Flavell 03-30-02',
    'samuel': 'Samuel 153', 'samuel_137': 'Samuel 137', 'samuel_184': 'Samuel 184', 'samuel_185': 'Samuel 185',
}
# the six recordings trial 59 was selected on, and the six it was not (all 12 were GT-tuned in wk2-wk3 searches;
# say "not used to select the recipe", never "held out"; only Samuel 185 was never used in recipe development)
TUNING = ['zimmer_1123', 'zimmer_1210', 'flavell_2022032402', 'flavell_2022033002', 'samuel_137', 'samuel_184']
NOT_SELECTED = ['zimmer_1128', 'leifer_stardist_paper', 'flavell', 'flavell_2022031603', 'flavell_2022033001',
                'samuel']


def lab_of(label):
    return label.split('_')[0].capitalize()


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': FONT, 'axes.titlesize': FONT, 'axes.labelsize': FONT, 'xtick.labelsize': FONT - 1,
        'ytick.labelsize': FONT - 1, 'legend.fontsize': FONT - 1, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
        'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'lines.linewidth': 1.0,
        'svg.fonttype': 'none', 'savefig.dpi': 300, 'figure.dpi': 150,
    })


def panel_figure(width_mm, height_mm):
    """A figure at the panel's final physical size."""
    style()
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def save_panel(fig, out_dir, name, tight=True):
    """Write <out_dir>/<name>.svg (editable text) and <name>.png; returns the svg path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches='tight', pad_inches=0.01) if tight else {}
    svg = out_dir / f'{name}.svg'
    fig.savefig(svg, **kw)
    fig.savefig(out_dir / f'{name}.png', dpi=300, facecolor='white', **kw)
    plt.close(fig)
    return svg


def _mm(length):
    """SVG length string (pt, mm, in or px) -> mm."""
    s = str(length).strip()
    for unit, f in (('mm', 1.0), ('pt', 25.4 / 72), ('in', 25.4), ('px', 25.4 / 96)):
        if s.endswith(unit):
            return float(s[:-len(unit)]) * f
    return float(s) * 25.4 / 96


def compose_layout(placements, out, width_mm=WIDTH_MM['full'], height_mm=200, letters=True):
    """Nest panel SVGs into one page SVG as an Inkscape starting layout.

    placements: list of (svg_path, x_mm, y_mm, letter or None). Each panel keeps its own size and stays a separate
    group (<svg> element) that can be moved in Inkscape; letters are 8 pt bold text at the panel's top-left.
    """
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    ns = '{http://www.w3.org/2000/svg}'
    page = ET.Element(f'{ns}svg', {'width': f'{width_mm}mm', 'height': f'{height_mm}mm',
                                   'viewBox': f'0 0 {width_mm} {height_mm}', 'version': '1.1'})
    for i, (path, x, y, letter) in enumerate(placements):
        root = ET.parse(path).getroot()
        w, h = _mm(root.get('width')), _mm(root.get('height'))
        child = copy.deepcopy(root)
        child.set('x', f'{x}'); child.set('y', f'{y}'); child.set('width', f'{w}'); child.set('height', f'{h}')
        child.set('id', f'panel_{Path(path).stem}')
        # matplotlib reuses ids across files (clip paths, glyphs); prefix them per panel
        prefix = f'p{i}_'
        for el in child.iter():
            if 'id' in el.attrib and el is not child:
                el.set('id', prefix + el.get('id'))
            for k, v in list(el.attrib.items()):
                if 'url(#' in v:
                    el.set(k, v.replace('url(#', f'url(#{prefix}'))
                if k.endswith('href') and v.startswith('#'):
                    el.set(k, '#' + prefix + v[1:])
        page.append(child)
        if letters and letter:
            t = ET.SubElement(page, f'{ns}text', {'x': f'{x}', 'y': f'{y + 2.8}', 'font-family': 'Arial',
                                                  'font-size': f'{8 * 25.4 / 72:.3f}', 'font-weight': 'bold'})
            t.text = letter
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ET.ElementTree(page).write(out, xml_declaration=True, encoding='utf-8')
    return out
