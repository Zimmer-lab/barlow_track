"""Assemble the revision figures from their per-panel SVGs (first drafts for Inkscape).

Each figure is a small spec below: page size (mm) and, per panel, the SVG file, its top-left corner (mm) and its
letter. Panels are never rescaled (scale = 1 keeps their 7 pt text); move them by editing x / y and rerunning.

Inputs: docs/paper/panels/<folder>/*.svg (one panel per file, at final size, from the panel_style scripts).
Outputs, per folder:
    assembled.svg            Inkscape SVG; every panel is a layer labelled "<letter> <file>", holding the panel
                             (ids prefixed, text editable) and its letter (Arial bold 8 pt, real text)
    assembled_outlined.svg   same, text converted to paths (inkscape --export-text-to-path --export-plain-svg)
    assembled.pdf            Inkscape PDF preview
    assembled.png            300 dpi preview, white background

The script also checks each layout: panels overlapping each other or leaving the page, panel content drawn
outside its own box, and panel content under a letter (from a 300 dpi render without letters).

    python -m barlow_track.scripts.paper_scripts.revision.assemble_figures            # all figures
    python -m barlow_track.scripts.paper_scripts.revision.assemble_figures fig3 supp_s2 [--svg_only] [--no_check]
"""
import argparse
import copy
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from lxml import etree
from PIL import Image

REPO = Path(__file__).resolve().parents[4]
PANELS = REPO / 'docs' / 'paper' / 'panels'
INKSCAPE = '/usr/bin/inkscape'

SVG = 'http://www.w3.org/2000/svg'
XLINK = 'http://www.w3.org/1999/xlink'
INK = 'http://www.inkscape.org/namespaces/inkscape'
SODI = 'http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd'
NSMAP = {None: SVG, 'xlink': XLINK, 'inkscape': INK, 'sodipodi': SODI}

UNIT_MM = {'pt': 25.4 / 72, 'mm': 1.0, 'cm': 10.0, 'in': 25.4, 'px': 25.4 / 96, '': 25.4 / 96}
LETTER_SIZE = 8 * 25.4 / 72  # 8 pt in mm (the page's user unit)
LETTER_DX = 0.0  # mm from the panel's left edge to the letter's origin
LETTER_DY = 2.2  # mm from the panel's top edge to the letter's baseline (cap height of 8 pt Arial is ~2.0 mm)
LETTER_STYLE = (f'font-size:{LETTER_SIZE:.4f}px;line-height:1.25;font-family:Arial;'
                "-inkscape-font-specification:'Arial Bold';font-weight:bold;fill:#000000;stroke:none")
GAP = 2.0  # mm, default gutter between panel boxes (panels carry their own inner margins)


@dataclass
class Panel:
    file: str
    x: float  # mm, top-left corner on the page
    y: float
    letter: Optional[str] = None  # None: no letter (e.g. a shared colorbar)
    scale: float = 1.0  # keep 1: anything else changes the 7 pt text
    letter_dx: float = 0.0  # mm, per-panel nudge of the letter
    letter_dy: float = 0.0


@dataclass
class Figure:
    folder: str
    width: float  # mm
    height: float
    panels: List[Panel]


# ---------------------------------------------------------------------------------------------------------------
# Layout specs. Panel sizes (w x h, mm) are fixed by the panel SVGs; they are noted per row.
# ---------------------------------------------------------------------------------------------------------------

def _fig3():
    # a-d 42 x 40, e-h 42 x 38 (4 x 42 + 3 x 2 = 174); i 58 x 50, j 56 x 50, k 58 x 50 (gutters 1); l 174 x 50
    r1, r2 = 0.0, 40 + GAP
    r3 = r2 + 38 + GAP
    r4 = r3 + 50 + GAP
    cols = [0, 44, 88, 132]
    p = [Panel(f'fig3_{k}_example_{lab}.svg', x, r1, k)
         for k, lab, x in zip('abcd', ['zimmer', 'leifer', 'flavell', 'samuel'], cols)]
    p += [Panel(f'fig3_{k}_track_coverage_{lab}.svg', x, r2, k)
          for k, lab, x in zip('efgh', ['zimmer', 'leifer', 'flavell', 'samuel'], cols)]
    p += [Panel('fig3_i_consistency_vs_accuracy.svg', 0, r3, 'i'),
          Panel('fig3_j_transfer_by_lab.svg', 59, r3, 'j'),
          Panel('fig3_k_training_volumes.svg', 116, r3, 'k'),
          Panel('fig3_l_pooled_training.svg', 0, r4, 'l')]  # absolute accuracy (decided); not the _delta_alt
    return Figure('fig3', 174, r4 + 50, p)


def _condition_columns(names, letters, x0=0.0):
    """Heatmap (54 x 50), traces (54 x 66), coverage (54 x 36) stacked per condition, 54 mm columns, no gutter."""
    rows = [0.0, 50 + GAP, 50 + 66 + 2 * GAP]
    out = []
    for i, name in enumerate(names):
        kinds = [f'heatmap_{name}', f'traces_{name}', f'coverage_{name}']
        for j, (kind, y) in enumerate(zip(kinds, rows)):
            k = letters[3 * i + j]
            out.append(Panel(f'{k}_{kind}.svg', x0 + 54 * i, y, k))
    return out


def _fig4():
    p = _condition_columns(['fast', 'high_mag', 'larval'], 'abcdefghi')
    p.append(Panel('colorbar.svg', 162, 0))  # 12 x 50, shared by a, d, g
    return Figure('fig4', 174, 50 + 66 + 36 + 2 * GAP, p)


def _supp_s2():
    p = _condition_columns(['neuropal', 'marker'], 'abcdef')
    p.append(Panel('colorbar.svg', 108, 0))  # 12 x 50, shared by a, d
    # boxplots g-i, 52 x 55 each, right column
    p += [Panel(f'{k}_{name}.svg', 122, i * (55 + GAP), k)
          for i, (k, name) in enumerate(zip('ghi', ['box_displacement', 'box_displacement_nn', 'box_nn']))]
    # j (84 x 50, single column) directly under the a-f columns (they end at 156 mm), left-aligned
    yj = 50 + 66 + 36 + 3 * GAP
    p.append(Panel('j_cross_network_proxy.svg', 0, yj, 'j', letter_dx=0.2))  # bold j's hook would leave the page
    return Figure('supp_s2', 174, yj + 50, p)


def _supp_sensitivity():
    # a, b 86 x 68.34; c 174 x 56; d 86 x 35.06; e 86 x 33.10 (bottom-aligned with d so the x axes line up;
    # its letter stays on the row top)
    r2 = 68.34 + GAP
    r3 = r2 + 56 + GAP
    p = [Panel('sens_augmentation.svg', 0, 0, 'a'),
         Panel('sens_architecture.svg', 88, 0, 'b'),
         Panel('sens_loss_volume.svg', 0, r2, 'c'),
         Panel('sens_training.svg', 0, r3, 'd'),
         Panel('sens_modality.svg', 88, r3 + 35.06 - 33.10, 'e', letter_dy=-(35.06 - 33.10))]
    return Figure('supp_sensitivity', 174, round(r3 + 35.06 + 0.5), p)


def _supp_tracker():
    # a 125.17 x 53.27, b 39.28 x 43.97 (right-aligned); c 45.94 x 53.99, d 70.44 x 50.82 (bottom-aligned with c
    # so the x axes line up; its letter stays on the row top). Row 2 leaves ~54 mm free on the right.
    r2 = 53.27 + GAP
    p = [Panel('supp_untrained_boxes.svg', 0, 0, 'a'),
         Panel('supp_untrained_means.svg', 174 - 39.2844, 0, 'b'),
         Panel('supp_t3_labelprop.svg', 0, r2, 'c'),
         Panel('supp_t3_hdbscan.svg', 45.94 + 2 * GAP, r2 + 53.99 - 50.82, 'd', letter_dy=-(53.99 - 50.82))]
    return Figure('supp_tracker', 174, round(r2 + 53.99 + 0.5), p)


def _supp_leifer_gt():
    # Image grids 86 x 60, histograms 86 x 38, and two full-width tables (34 and 44 mm high).
    plots = 60 + GAP
    counts = plots + 38 + GAP
    scores = counts + 34 + GAP
    p = [Panel('supp_leifer_gt_a_two_labels.svg', 0, 0, 'a'),
         Panel('supp_leifer_gt_b_click_between.svg', 88, 0, 'b'),
         Panel('supp_leifer_gt_c_click_distance.svg', 0, plots, 'c'),
         Panel('supp_leifer_gt_d_position_screen.svg', 88, plots, 'd'),
         Panel('supp_leifer_gt_e_click_accounting.svg', 0, counts, 'e'),
         Panel('supp_leifer_gt_f_tracking_accuracy.svg', 0, scores, 'f')]
    return Figure('supp_leifer_gt', 174, scores + 44, p)


def _supp_trace_fidelity():
    # Equal-sized rank axes; panel a has 8 mm more width for its y-axis labels.
    bottom = 46 + GAP
    p = [Panel('a_rank_zimmer_1128.svg', 0, 0, 'a'),
         Panel('b_rank_leifer_stardist_paper.svg', 50, 0, 'b'),
         Panel('c_rank_samuel.svg', 92, 0, 'c'),
         Panel('d_rank_flavell.svg', 134, 0, 'd'),
         Panel('e_replicate_medians.svg', 0, bottom, 'e'),
         Panel('f_first_replicate.svg', 64 + GAP, bottom, 'f')]
    return Figure('supp_trace_fidelity', 174, bottom + 54, p)


def _supp_trace_overlays(method):
    # Each recording has 15 mm for headings/ticks plus 11 mm per example (5, 4, 4, 2 rows).
    y = 0
    panels = []
    for letter, name, height in [('a', 'zimmer_1128', 70), ('b', 'leifer_stardist_paper', 59),
                                 ('c', 'samuel', 59), ('d', 'flavell', 37)]:
        panels.append(Panel(f'{letter}_overlays_{name}.svg', 0, y, letter))
        y += height + GAP
    return Figure(f'supp_trace_overlays_{method}', 174, y - GAP, panels)


def _supp_motion():
    lag_y = 80 + GAP
    score_y = lag_y + 76 + GAP
    return Figure('supp_motion', 174, score_y + 49,
                  [Panel('a_intervolume.svg', 0, 0, 'a'), Panel('b_intervolume_nn.svg', 114, 0, 'b'),
                   Panel('c_lag.svg', 0, lag_y, 'c'), Panel('d_accuracy.svg', 0, score_y, 'd')])


FIGURES = {f.folder: f for f in [_fig3(), _fig4(), _supp_s2(), _supp_sensitivity(), _supp_tracker(), _supp_leifer_gt(),
                                 _supp_trace_fidelity(), _supp_trace_overlays('barlowtrack'),
                                 _supp_trace_overlays('fdnc'), _supp_motion()]}


# ---------------------------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------------------------

def _length_mm(value):
    m = re.fullmatch(r'\s*([0-9.eE+-]+)\s*([a-z]*)\s*', value)
    return float(m.group(1)) * UNIT_MM[m.group(2)]


def panel_size(path):
    """(width_mm, height_mm, viewBox) of a panel SVG."""
    root = etree.parse(str(path)).getroot()
    vb = [float(v) for v in re.split(r'[\s,]+', root.get('viewBox').strip())]
    return _length_mm(root.get('width')), _length_mm(root.get('height')), vb


def _prefix_ids(root, prefix):
    """Prefix every id in the panel and every reference to it, so panels cannot collide (matplotlib reuses
    figure_1, axes_1, patch_1, ... in every file)."""
    ids = {el.get('id') for el in root.iter() if isinstance(el.tag, str) and el.get('id')}
    url = re.compile(r'url\(\s*#([^)\s]+)\s*\)')

    def fix_url(text):
        return url.sub(lambda m: f'url(#{prefix}{m.group(1)})' if m.group(1) in ids else m.group(0), text)

    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        for k, v in el.attrib.items():
            if k == 'id':
                el.set(k, prefix + v)
            elif k in (f'{{{XLINK}}}href', 'href') and v.startswith('#') and v[1:] in ids:
                el.set(k, '#' + prefix + v[1:])
            elif 'url(' in v:
                el.set(k, fix_url(v))
        if el.tag == f'{{{SVG}}}style' and el.text and 'url(' in el.text:
            el.text = fix_url(el.text)


def build(fig, letters=True, panels_dir=None):
    """The assembled Inkscape SVG as an lxml tree. Read panels from the figure folder or an explicit directory."""
    panels_dir = PANELS / fig.folder if panels_dir is None else Path(panels_dir)
    root = etree.Element(f'{{{SVG}}}svg', nsmap=NSMAP)
    root.set('width', f'{fig.width:g}mm')
    root.set('height', f'{fig.height:g}mm')
    root.set('viewBox', f'0 0 {fig.width:g} {fig.height:g}')
    root.set('version', '1.1')
    nv = etree.SubElement(root, f'{{{SODI}}}namedview')
    nv.set(f'{{{INK}}}document-units', 'mm')
    nv.set('pagecolor', '#ffffff')
    nv.set('showgrid', 'false')
    for panel in fig.panels:
        path = panels_dir / panel.file
        w, h, (minx, miny, vbw, vbh) = panel_size(path)
        src = etree.parse(str(path)).getroot()
        key = panel.letter or Path(panel.file).stem
        _prefix_ids(src, f'{key}__')
        layer = etree.SubElement(root, f'{{{SVG}}}g')
        layer.set('id', f'layer_{key}')
        layer.set(f'{{{INK}}}groupmode', 'layer')
        layer.set(f'{{{INK}}}label', f'{panel.letter or "-"} {panel.file}')
        layer.set('transform', f'translate({panel.x:.4f},{panel.y:.4f})')
        content = etree.SubElement(layer, f'{{{SVG}}}g')
        content.set('id', f'panel_{key}')
        content.set(f'{{{INK}}}label', Path(panel.file).stem)
        sx, sy = panel.scale * w / vbw, panel.scale * h / vbh
        tf = f'scale({sx:.8f},{sy:.8f})'
        if minx or miny:
            tf += f' translate({-minx:g},{-miny:g})'
        content.set('transform', tf)
        for child in src:
            if isinstance(child.tag, str) and child.tag == f'{{{SVG}}}metadata':
                continue
            content.append(copy.deepcopy(child))
        if letters and panel.letter:
            t = etree.SubElement(layer, f'{{{SVG}}}text')
            t.set('id', f'letter_{key}')
            t.set(f'{{{INK}}}label', f'letter {panel.letter}')
            t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
            t.set('x', f'{LETTER_DX + panel.letter_dx:.3f}')
            t.set('y', f'{LETTER_DY + panel.letter_dy:.3f}')
            t.set('style', LETTER_STYLE)
            t.text = panel.letter
    return etree.ElementTree(root)


def _inkscape(*args):
    subprocess.run([INKSCAPE, *map(str, args)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def export(svg):
    out = svg.parent
    _inkscape(svg, '--export-text-to-path', '--export-plain-svg', '--export-type=svg',
              f'--export-filename={out / "assembled_outlined.svg"}')
    _inkscape(svg, '--export-area-page', '--export-type=pdf', f'--export-filename={out / "assembled.pdf"}')
    _inkscape(svg, '--export-area-page', '--export-type=png', '--export-dpi=300', '--export-background=white',
              '--export-background-opacity=1', f'--export-filename={out / "assembled.png"}')


# ---------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------

def _query_all(svg):
    """{id: (x, y, w, h)} in mm (Inkscape reports px at 96 dpi for an mm-viewBox page)."""
    res = subprocess.run([INKSCAPE, '--query-all', str(svg)], check=True, capture_output=True, text=True)
    out = {}
    for line in res.stdout.splitlines():
        parts = line.split(',')
        if len(parts) == 5:
            out[parts[0]] = tuple(float(v) * 25.4 / 96 for v in parts[1:])
    return out


def check(fig, svg, dpi=300, tol=0.3, dark=200):
    """Print overlaps, off-page panels, overflow beyond a panel's box, and ink under each letter."""
    problems, notes = [], []
    boxes = {}
    for p in fig.panels:
        w, h, _ = panel_size(PANELS / fig.folder / p.file)
        boxes[p.letter or Path(p.file).stem] = (p.x, p.y, p.x + w * p.scale, p.y + h * p.scale)
        if p.scale != 1:
            problems.append(f'{p.file}: scale {p.scale} (text no longer 7 pt)')
    names = list(boxes)
    for i, a in enumerate(names):
        x0, y0, x1, y1 = boxes[a]
        if x0 < -1e-6 or y0 < -1e-6 or x1 > fig.width + 1e-6 or y1 > fig.height + 1e-6:
            problems.append(f'panel {a} leaves the page: {tuple(round(v, 2) for v in boxes[a])}')
        for b in names[i + 1:]:
            u0, v0, u1, v1 = boxes[b]
            if min(x1, u1) - max(x0, u0) > 1e-6 and min(y1, v1) - max(y0, v0) > 1e-6:
                problems.append(f'panels {a} and {b} overlap')
    q = _query_all(svg)
    drawn = {}
    for k, (x0, y0, x1, y1) in boxes.items():
        bx, by, bw, bh = q[f'panel_{k}']
        drawn[k] = (bx, by, bx + bw, by + bh)
        over = [x0 - bx, y0 - by, bx + bw - x1, by + bh - y1]
        if max(over) > tol:  # a note only, unless it reaches another panel's box (below)
            notes.append(f'panel {k} draws outside its own box by up to {max(over):.2f} mm '
                         f'(left, top, right, bottom = {", ".join(f"{v:.2f}" for v in over)})')
        if min(bx, by) < -0.05 or bx + bw > fig.width + 0.05 or by + bh > fig.height + 0.05:
            problems.append(f'panel {k} content is clipped by the page edge')
    for a in names:
        for b in names:
            x0, y0, x1, y1 = drawn[a]
            u0, v0, u1, v1 = boxes[b]
            if a != b and min(x1, u1) - max(x0, u0) > 0.05 and min(y1, v1) - max(y0, v0) > 0.05:
                problems.append(f'panel {a} content reaches into the box of panel {b}')
    with tempfile.TemporaryDirectory() as tmp:
        bare_svg, bare_png = Path(tmp) / 'bare.svg', Path(tmp) / 'bare.png'
        build(fig, letters=False).write(str(bare_svg), xml_declaration=True, encoding='utf-8')
        _inkscape(bare_svg, '--export-area-page', '--export-type=png', f'--export-dpi={dpi}',
                  '--export-background=white', '--export-background-opacity=1', f'--export-filename={bare_png}')
        img = np.asarray(Image.open(bare_png).convert('L'))
    px = dpi / 25.4
    for p in fig.panels:
        if not p.letter:
            continue
        x, y, w, h = q[f'letter_{p.letter}']
        r0, r1 = int((y - tol) * px), int(np.ceil((y + h + tol) * px))
        c0, c1 = int((x - tol) * px), int(np.ceil((x + w + tol) * px))
        n = int((img[max(r0, 0):r1, max(c0, 0):c1] < dark).sum())
        if n:
            problems.append(f'letter {p.letter}: {n} dark pixels of panel content within {tol} mm')
        if x < -0.05 or y < -0.05:
            problems.append(f'letter {p.letter} is clipped by the page edge')
    print(f'{fig.folder}: page {fig.width:g} x {fig.height:g} mm, {len(fig.panels)} panels')
    for msg in problems:
        print('  PROBLEM: ' + msg)
    for msg in notes:
        print('  note: ' + msg)
    if not problems:
        print('  no overlaps, clipping or letter collisions')
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('figures', nargs='*', default=list(FIGURES), help=f'any of {list(FIGURES)}')
    ap.add_argument('--svg_only', action='store_true', help='write assembled.svg only, no Inkscape exports')
    ap.add_argument('--no_check', action='store_true', help='skip the layout checks')
    args = ap.parse_args()
    for name in args.figures:
        fig = FIGURES[name]
        svg = PANELS / fig.folder / 'assembled.svg'
        build(fig).write(str(svg), xml_declaration=True, encoding='utf-8', pretty_print=False)
        if not args.svg_only:
            export(svg)
        if not args.no_check:
            check(fig, svg)
        print(f'  wrote {svg}' + ('' if args.svg_only else ' (+ _outlined.svg, .pdf, .png)'))


if __name__ == '__main__':
    main()
