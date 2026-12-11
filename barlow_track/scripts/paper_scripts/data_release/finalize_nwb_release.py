#!/usr/bin/env python
"""
Release copies of the NWB files behind the BarlowTrack paper's results, with corrected metadata and untouched data.

Each source NWB in release_spec.yaml (next to this script) is copied to --out_dir and the copy is patched with h5py.
The spec lists every patched field with its value and its source (a citation or a file). Only metadata changes:
identity, units, voxel size, rates, optics text, and the centroid time axis, which goes from explicit volume-index
timestamps (labelled seconds) to the rate form the fixed wbfm exporter writes (starting_time = first volume / rate).
The one exception is the second Leifer file, built from the same raw source as the first: its segmentation is
replaced by the paper's StarDist masks (replace_segmentation) and its ground truth by the paper's filtered one
(filter_gt: StarDist IDs of the assigned clicks plus a per-click status table); everything else, images included,
is still verified byte-identical to the source.

After patching, each copy is verified:
- every dataset, attribute and link outside the allowlist of patched paths is byte-identical to the source: same
  dtype, shape and storage filters, and the same sha256 of the stored chunks (chunked datasets) or of the values;
  the changed paths are printed as old -> new;
- every allowlisted path holds its planned value (set fields, deletions, moves, links, rate-form series);
- the copy reads with pynwb (load_namespaces=True) and passes pynwb's validator with no error the source does not
  have; nwbinspector (if installed) is run and reported only;
- the copy loads with wbfm's NWB loader, and its volume index, GT centroids and segmentation IDs equal the source's;
- every series converted to the rate form gives the same volume indices as before, from the wbfm reader
  (_spatial_series_volume_index) and the barlow_track reader (gt_positions.centroid_volume_index);
- per-lab checks (rates, NRRD voxel size and missing volumes for Flavell, centroids inside the voxel grid), and unique
  identifiers across the release.

A rerun skips a file whose release copy and manifest exist, under the same spec entry, and whose sha256 matches
the manifest; it refuses any other existing release file.

A per-file <release_name>.manifest.json and the combined release_manifest.json in --out_dir record the source path
and sha256, the release sha256, the patched fields and their sources, and the git revisions of barlow_track and wbfm.

wbfm must be the version with the corrected NWB reader (wbfm PR #1184); put that checkout first on PYTHONPATH.

    python barlow_track/scripts/paper_scripts/data_release/finalize_nwb_release.py --out_dir REL --dry_run
    python barlow_track/scripts/paper_scripts/data_release/finalize_nwb_release.py --out_dir REL --only samuel_153
"""
import argparse
import copy
import datetime
import fnmatch
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')  # network file systems; set before HDF5 loads
import h5py  # noqa: E402
import numpy as np
import yaml

SPEC_PATH = Path(__file__).with_name('release_spec.yaml')
REPO_ROOT = Path(__file__).resolve().parents[4]
MANIFEST_NAME = 'release_manifest.json'
PARTIAL_SUFFIX = '.partial'
BLOCK = 64 * 2 ** 20


class ReleaseError(RuntimeError):
    """A precondition, patch or verification failed; the release copy must not be used."""


class _Missing:
    def __repr__(self):
        return '<absent>'


MISSING = _Missing()


def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------------- spec

def _import_ref(ref):
    """'package.module:NAME' -> the object."""
    module, _, name = ref.partition(':')
    obj = importlib.import_module(module)
    for part in name.split('.'):
        obj = getattr(obj, part)
    return obj


def _plain(value):
    """YAML-comparable form: datetimes as ISO strings, arrays and tuples as lists of floats."""
    if isinstance(value, datetime.datetime):
        return value.isoformat()
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def same_value(a, b):
    """Equality for patched values: strings exactly, numbers and number lists with NaN == NaN."""
    if a is MISSING or b is MISSING:
        return a is b
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, (list, tuple, np.ndarray)) and len(a) and isinstance(_plain(a)[0], str):
        return [str(x) for x in a] == [str(x) for x in b] if isinstance(b, (list, tuple, np.ndarray)) else False
    try:
        a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError):
        return a == b
    return a_arr.shape == b_arr.shape and bool(np.array_equal(a_arr, b_arr, equal_nan=True))


def resolve_field(key, field):
    """Check one spec field and resolve value_from; returns a copy with 'value' set (unless append / replace)."""
    field = dict(field)
    if not str(field.get('source', '')).strip():
        raise ReleaseError(f"{key}: every patched field needs a source")
    modes = [m for m in ('value', 'value_from', 'append', 'replace') if m in field]
    if not modes or ('append' in modes or 'replace' in modes) and len(modes) > 1:
        raise ReleaseError(f"{key}: give value (and/or value_from), append, or replace; found {modes}")
    if 'value_from' in field:
        imported = _plain(_import_ref(field['value_from']))
        if 'value' in field and not same_value(_plain(field['value']), imported):
            raise ReleaseError(f"{key}: value {field['value']!r} differs from {field['value_from']} = {imported!r}")
        field['value'] = imported
    if 'replace' in field and set(field['replace']) != {'old', 'new'}:
        raise ReleaseError(f"{key}: replace needs 'old' and 'new'")
    return field


def resolve_lab_rate(spec, lab):
    labs = spec.get('labs', {})
    if lab not in labs or 'rate_hz' not in labs[lab]:
        raise ReleaseError(f"No rate_hz for lab {lab!r} in the spec")
    return float(resolve_field(f'labs.{lab}.rate_hz', labs[lab]['rate_hz'])['value'])


def load_spec(path=SPEC_PATH):
    with open(path) as fh:
        spec = yaml.safe_load(fh)
    files = spec.get('files') or {}
    if not files:
        raise ReleaseError(f"No files in {path}")
    names = {}
    for name, entry in files.items():
        missing = [k for k in ('source', 'release_name', 'lab') if k not in entry]
        if missing:
            raise ReleaseError(f"{name}: missing {missing}")
        if entry['release_name'] in names:
            raise ReleaseError(f"{name} and {names[entry['release_name']]} share release_name {entry['release_name']}")
        names[entry['release_name']] = name
        entry.setdefault('structure', [])
        entry.setdefault('set', {})
        entry.setdefault('checks', {})
        for op in entry['structure']:
            if not str(op.get('source', '')).strip():
                raise ReleaseError(f"{name}: structure op {op} needs a source")
    return spec


# --------------------------------------------------------------------------------------------------- hdf5 helpers

def split_key(key):
    """'/a/b@unit' -> ('/a/b', 'unit'); '/a/b' -> ('/a/b', None)."""
    path, sep, attr = key.partition('@')
    return '/' + path.strip('/'), (attr if sep else None)


def join_key(path, attr):
    return f"{path}@{attr}" if attr is not None else path


def expand_pattern(f, pattern):
    """Concrete paths in f matching pattern; fnmatch wildcards match within one path segment."""
    paths = ['']
    for part in pattern.strip('/').split('/'):
        nxt = []
        for p in paths:
            if not any(c in part for c in '*?['):
                nxt.append(f"{p}/{part}")
                continue
            group = f.get(p or '/')
            if isinstance(group, h5py.Group):
                nxt += [f"{p}/{k}" for k in sorted(group.keys()) if fnmatch.fnmatchcase(k, part)]
        paths = nxt
    return paths


def _decode(v):
    return v.decode('utf-8') if isinstance(v, bytes) else v


def to_python(value):
    """h5py value -> str / list of str / float / np.ndarray."""
    value = _decode(value)
    if isinstance(value, np.ndarray):
        if value.dtype.kind in 'OSU':
            out = [_decode(v) for v in value.ravel()]
            return out if value.ndim else out[0]
        return value
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_field(f, path, attr):
    if path not in f:
        return MISSING
    obj = f[path]
    if attr is not None:
        return to_python(obj.attrs[attr]) if attr in obj.attrs else MISSING
    if isinstance(obj, h5py.Group):
        raise ReleaseError(f"{path} is a group, not a dataset")
    return to_python(obj[()])


def _is_vlen_str(dtype):
    info = h5py.check_string_dtype(dtype)
    return info is not None and info.length is None


def write_field(f, path, attr, value, create=False):
    """Write a dataset or attribute value, keeping the stored dtype (strings stay variable-length UTF-8)."""
    if attr is not None:
        obj = f[path]
        if attr not in obj.attrs:
            if not create:
                raise ReleaseError(f"{path}@{attr} does not exist (create: true to add it)")
            obj.attrs.create(attr, value, dtype=h5py.string_dtype() if isinstance(value, str) else None)
        elif isinstance(value, str):
            if _is_vlen_str(obj.attrs.get_id(attr).dtype):
                obj.attrs.modify(attr, value)
            else:
                obj.attrs.create(attr, value, dtype=h5py.string_dtype())
        else:
            old = np.asarray(obj.attrs[attr])
            new = np.asarray(value, dtype=old.dtype)
            if new.shape != old.shape:
                raise ReleaseError(f"{path}@{attr}: shape {old.shape} -> {new.shape} not allowed")
            obj.attrs.modify(attr, new)
        return
    if path not in f:
        if not create:
            raise ReleaseError(f"{path} does not exist (create: true to add it)")
        if isinstance(value, str) or (isinstance(value, list) and value and isinstance(value[0], str)):
            f.create_dataset(path, data=np.array(value, dtype=object), dtype=h5py.string_dtype())
        else:
            f.create_dataset(path, data=np.asarray(value, dtype=float))
        return
    ds = f[path]
    if h5py.check_string_dtype(ds.dtype) is not None or ds.dtype.kind == 'O':
        new = np.array(value, dtype=object)
        if new.shape == ds.shape:
            ds[()] = new if new.ndim else value
            return
        # A string array of another length: recreate it with the same dtype and attributes
        attrs = {k: ds.attrs[k] for k in ds.attrs}
        dtype = ds.dtype
        del f[path]
        ds = f.create_dataset(path, data=new, dtype=dtype)
        for k, v in attrs.items():
            ds.attrs[k] = v
        return
    new = np.asarray(value, dtype=ds.dtype)
    if new.shape != ds.shape:
        raise ReleaseError(f"{path}: shape {ds.shape} -> {new.shape} not allowed for numeric data")
    ds[()] = new


def preview_change(old, new, n=110):
    """old and new previews; for long strings, the text around the first difference."""
    if isinstance(old, str) and isinstance(new, str) and max(len(old), len(new)) > n:
        p = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
        start = max(0, p - 30)
        cut = (lambda s: ('...' if start else '') + s[start:start + n] + ('...' if len(s) > start + n else ''))
        return repr(cut(old)), repr(cut(new))
    return preview(old, n), preview(new, n)


def preview(value, n=110):
    if value is MISSING:
        return '<absent>'
    if isinstance(value, np.ndarray):
        value = value.tolist() if value.size <= 8 else f"array{value.shape} {value.dtype}"
    s = repr(value)
    return s if len(s) <= n else s[:n - 3] + '...'


def consecutive_volume_index(ts):
    """First volume of timestamps that must be consecutive integers (volume indices); else raise."""
    ts = np.asarray(ts, dtype=float)
    if ts.size == 0 or not np.all(np.isfinite(ts)) or not np.all(ts == np.round(ts)):
        raise ReleaseError(f"timestamps are not finite integers: {ts[:5]}")
    if ts.size > 1 and not np.all(np.diff(ts) == 1):
        bad = int(np.flatnonzero(np.diff(ts) != 1)[0])
        raise ReleaseError(f"timestamps are not consecutive at row {bad}: {ts[bad:bad + 2]}")
    return int(ts[0])


# ----------------------------------------------------------------------------------------------------------- plan

class Plan:
    """The resolved changes for one file, planned on the (read-only) source."""

    def __init__(self, name):
        self.name = name
        self.structure = []   # dicts with op, paths, old, new, source, id
        self.sets = []        # dicts with key, path, attr, old, new, create, source, id, changed
        self.moves = []       # (old prefix, new prefix)
        self.converted = []   # series paths converted to rate form
        self.allow_exact = {}  # snapshot key (source space) -> op id
        self.allow_prefix = []  # (path prefix in source space, op id)
        self.identifier = None
        self.checks = OrderedDict()  # name -> result
        self.payload = {}     # op id -> arrays a data op writes (kept out of the manifest)

    def to_src(self, path):
        for old, new in reversed(self.moves):
            if path == new or path.startswith(new + '/'):
                path = old + path[len(new):]
        return path

    def to_dst(self, path):
        for old, new in self.moves:
            if path == old or path.startswith(old + '/'):
                path = new + path[len(old):]
        return path

    def allow(self, key, op_id):
        self.allow_exact[key] = op_id

    def allowed_by(self, key):
        if key in self.allow_exact:
            return self.allow_exact[key]
        path = key[1]
        for prefix, op_id in self.allow_prefix:
            if path == prefix or path.startswith(prefix + '/'):
                return op_id
        return None


def plan_structure(f, plan, entry, rate):
    for i, op in enumerate(entry['structure']):
        op_id = f"structure[{i}] {op['op']}"
        kind = op['op']
        if kind == 'delete':
            path = op['path']
            if path not in f and not isinstance(f.get(path, getlink=True), h5py.SoftLink):
                raise ReleaseError(f"delete: {path} not in the source")
            plan.structure.append(dict(id=op_id, op=kind, path=path, source=op['source']))
            plan.allow_prefix.append((path, op_id))
        elif kind == 'move':
            src, dst = op['from'], op['to']
            if src not in f:
                raise ReleaseError(f"move: {src} not in the source")
            if dst in f:
                raise ReleaseError(f"move: {dst} already exists")
            plan.structure.append(dict(id=op_id, op=kind, path=src, new=dst, source=op['source']))
            plan.moves.append((src, dst))
        elif kind == 'delete_attr':
            attr = op['attr']
            paths = expand_pattern(f, plan.to_src(op['path']))
            if not paths:
                raise ReleaseError(f"delete_attr: {op['path']} matches nothing in the source")
            for src_path in paths:
                if src_path not in f or attr not in f[src_path].attrs:
                    raise ReleaseError(f"delete_attr: {src_path}@{attr} not in the source")
                old = to_python(f[src_path].attrs[attr])
                if 'expect_old' in op and not same_value(_plain(old), _plain(op['expect_old'])):
                    raise ReleaseError(f"delete_attr: {src_path}@{attr}: expected {op['expect_old']!r}, found {old!r}")
                plan.structure.append(dict(id=op_id, op=kind, path=plan.to_dst(src_path), attr=attr, old=old,
                                           new='<absent>', source=op['source']))
                plan.allow(('A', src_path, attr), op_id)
        elif kind == 'link':
            path, target = op['path'], op['target']
            link = f.get(path, getlink=True)
            if not isinstance(link, h5py.SoftLink):
                raise ReleaseError(f"link: {path} is not a soft link in the source ({link})")
            if plan.to_src(target) not in f:
                raise ReleaseError(f"link: target {target} does not exist")
            plan.structure.append(dict(id=op_id, op=kind, path=path, old=link.path, new=target, source=op['source']))
            plan.allow(('L', path), op_id)
        elif kind == 'timestamps_to_rate':
            op_rate = rate if op.get('rate', 'lab') == 'lab' else float(op['rate'])
            series = expand_pattern(f, op['series'])
            if not series:
                raise ReleaseError(f"timestamps_to_rate: no series match {op['series']}")
            for path in series:
                group = f[path]
                link = group.get('timestamps', getlink=True)
                if link is None or not isinstance(link, h5py.HardLink):
                    raise ReleaseError(f"{path}: no timestamps dataset to convert ({link})")
                if 'starting_time' in group:
                    raise ReleaseError(f"{path}: has both timestamps and starting_time")
                ts = group['timestamps'][()]
                n = group['data'].shape[0]
                if len(ts) != n:
                    raise ReleaseError(f"{path}: {len(ts)} timestamps for {n} rows")
                try:
                    first = consecutive_volume_index(ts)
                except ReleaseError as e:
                    raise ReleaseError(f"{path}: {e}") from None
                plan.structure.append(dict(id=op_id, op=kind, path=path, first=first, n=n, rate=op_rate,
                                           old=f"timestamps {first}..{first + n - 1}",
                                           new=f"starting_time {first / op_rate!r} s, rate {op_rate!r} Hz",
                                           source=op['source']))
                plan.converted.append(path)
                plan.allow_prefix.append((path + '/timestamps', op_id))
                plan.allow_prefix.append((path + '/starting_time', op_id))
        elif kind == 'replace_segmentation':
            plan_replace_segmentation(f, plan, op, op_id)
        elif kind == 'filter_gt':
            plan_filter_gt(f, plan, op, op_id)
        else:
            raise ReleaseError(f"Unknown structure op {kind!r}")
    check_planned_links(f, plan)


def _under(path, prefix):
    return path == prefix or path.startswith(prefix + '/')


def check_planned_links(f, plan):
    """Refuse a plan that would leave a soft link pointing into a deleted or moved subtree."""
    deleted = [s['path'] for s in plan.structure if s['op'] == 'delete']
    moved = [old for old, _ in plan.moves]
    relinked = {s['path']: s['new'] for s in plan.structure if s['op'] == 'link'}
    dangling = []

    def walk(group, path):
        for name in group:
            child = f"{path.rstrip('/')}/{name}"
            if any(_under(child, d) for d in deleted):
                continue
            link = group.get(name, getlink=True)
            if isinstance(link, h5py.SoftLink):
                target = relinked.get(child, link.path)  # as written into the copy
                if any(_under(target, d) for d in deleted) or any(_under(target, m) for m in moved):
                    dangling.append((child, target))
                continue
            obj = group.get(name)
            if isinstance(obj, h5py.Group):
                walk(obj, child)
    walk(f, '/')
    if dangling:
        raise ReleaseError(f"The plan would leave soft links pointing into deleted or moved paths: {dangling}")


def plan_sets(f, plan, entry):
    for key, field in entry['set'].items():
        field = resolve_field(key, field)
        pattern, attr = split_key(key)
        src_pattern = plan.to_src(pattern)
        paths = expand_pattern(f, src_pattern)
        if not paths:
            raise ReleaseError(f"{key}: matches nothing in the source")
        for src_path in paths:
            old = read_field(f, src_path, attr) if src_path in f else MISSING
            if src_path not in f and attr is not None:
                raise ReleaseError(f"{key}: {src_path} does not exist")
            if old is MISSING and not field.get('create'):
                raise ReleaseError(f"{join_key(src_path, attr)} does not exist in the source (create: true to add)")
            if 'expect_old' in field and not same_value(_plain(old), _plain(field['expect_old'])):
                raise ReleaseError(f"{join_key(src_path, attr)}: expected {field['expect_old']!r}, found {old!r}")
            if 'append' in field:
                if not isinstance(old, str):
                    raise ReleaseError(f"{join_key(src_path, attr)}: append needs a string, found {old!r}")
                new = old + field['append']
            elif 'replace' in field:
                if not isinstance(old, str) or old.count(field['replace']['old']) != 1:
                    raise ReleaseError(f"{join_key(src_path, attr)}: {field['replace']['old']!r} must occur exactly "
                                       f"once in {old!r}")
                new = old.replace(field['replace']['old'], field['replace']['new'])
            else:
                new = field['value']
            if isinstance(old, list) and isinstance(new, str):
                new = [new]
            changed = not same_value(_plain(old), _plain(new))
            dst_path = plan.to_dst(src_path)
            plan.sets.append(dict(id=key, key=join_key(dst_path, attr), path=dst_path, attr=attr, old=old, new=new,
                                  create=bool(field.get('create')), source=field['source'], changed=changed))
            snap_key = ('A', src_path, attr) if attr is not None else ('D', src_path)
            plan.allow(snap_key, key)
            if src_path == '/identifier':
                plan.identifier = new
    if plan.identifier is None:
        plan.identifier = read_field(f, '/identifier', None)


def run_precondition_checks(f, plan, entry):
    """Checks on the source, before anything is written (also in --dry_run)."""
    checks = entry.get('checks', {})
    if 'flavell_nrrd' in checks:
        plan.checks['flavell_nrrd'] = check_flavell_nrrd(f, entry, checks['flavell_nrrd'])
    if 'centroids_in_voxel_grid' in checks:  # the data are not patched, so the source answers for the copy
        plan.checks['centroids_in_voxel_grid (source)'] = check_centroids_in_grid(f, checks['centroids_in_voxel_grid'])
    in_masks = check_clicks_in_masks(f, plan, on_copy=False)
    if in_masks is not None:
        plan.checks['clicks_in_masks (zarr, every 25th volume)'] = in_masks
    for key in ('/session_start_time', '/timestamps_reference_time'):
        for s in plan.sets:
            if s['key'] == key:
                datetime.datetime.fromisoformat(s['new'])  # must parse, with a time zone
                if datetime.datetime.fromisoformat(s['new']).utcoffset() is None:
                    raise ReleaseError(f"{key} {s['new']} has no time zone")


def make_plan(f, name, entry, spec):
    plan = Plan(name)
    rate = resolve_lab_rate(spec, entry['lab'])
    plan_structure(f, plan, entry, rate)
    plan_sets(f, plan, entry)
    run_precondition_checks(f, plan, entry)
    return plan


def print_plan(plan, entry, out_path):
    log(f"PLAN {plan.name}: {entry['source']} -> {out_path}")
    print(f"  identifier: {plan.identifier!r}")
    for s in plan.structure:
        if s['op'] == 'timestamps_to_rate':
            continue
        where = s['path'] + (f"@{s['attr']}" if 'attr' in s else '')
        change = (f"  {s['old']!r} -> {s['new']}" if 'old' in s else f"  -> {s['new']}") if 'new' in s else ''
        print(f"  {s['op']:<8} {where}{change}"
              + f"\n           source: {s['source']}")
    if plan.converted:
        conv = [s for s in plan.structure if s['op'] == 'timestamps_to_rate']
        starts = sorted({(s['first'], s['n']) for s in conv})
        print(f"  timestamps_to_rate: {len(conv)} series ({conv[0]['path']} ...), volumes "
              f"{', '.join(f'{a}..{a + n - 1}' for a, n in starts)} -> rate {conv[0]['rate']} Hz")
    groups = OrderedDict()
    for s in plan.sets:
        groups.setdefault(s['id'], []).append(s)
    for key, rows in groups.items():
        changed = [r for r in rows if r['changed']]
        tag = 'set' if changed else 'ok'
        r = changed[0] if changed else rows[0]
        count = f" (x{len(rows)}, {len(changed)} changed)" if len(rows) > 1 else ''
        old, new = preview_change(r['old'], r['new'])
        print(f"  {tag:<8} {key}{count}\n           {old}\n        -> {new}\n           source: {r['source'][:150]}")
    for name, result in plan.checks.items():
        print(f"  check    {name}: {result}")


# ---------------------------------------------------------------------------------------------- lab-specific checks

class _ListingGlob:
    """glob.glob for patterns with wildcards only in the file name, listing each directory once.

    Same matches as glob.glob (fnmatch on the names, '*' does not match a leading '.'), so the converter's
    functions give the same answers; the converter lists the 3200-file NRRD folder once per volume and channel,
    which takes many minutes on a network file system.
    """

    def __init__(self):
        self._names = {}

    def glob(self, pattern):
        import glob as _glob
        folder, name = os.path.split(pattern)
        if _glob.has_magic(folder):
            return _glob.glob(pattern)
        if folder not in self._names:
            self._names[folder] = os.listdir(folder) if os.path.isdir(folder) else []
        names = self._names[folder]
        if not _glob.has_magic(name):
            return [pattern] if name in names else []
        return [os.path.join(folder, n) for n in names
                if fnmatch.fnmatch(n, name) and (name.startswith('.') or not n.startswith('.'))]


def check_flavell_nrrd(f, entry, spec_check):
    """The voxel size, recording name, start time and missing volumes, derived as the fixed converter does."""
    from wbfm.utils.nwb import convert_flavell_data
    base = spec_check['nrrd_dir']
    real_glob = convert_flavell_data.glob
    convert_flavell_data.glob = _ListingGlob()
    try:
        return _check_flavell_nrrd(f, entry, spec_check, base)
    finally:
        convert_flavell_data.glob = real_glob


def _check_flavell_nrrd(f, entry, spec_check, base):
    from wbfm.utils.nwb.convert_flavell_data import (find_min_max_timepoint, flavell_recording_name,
                                                      flavell_session_start_time, missing_flavell_frames,
                                                      read_flavell_grid_spacing)
    grid = read_flavell_grid_spacing(base)
    want = entry['set']['/general/optophysiology/CalciumImVol/grid_spacing']['value']
    if not np.allclose(grid, want, rtol=0, atol=1e-6):
        raise ReleaseError(f"NRRD voxel size {grid} in {base} differs from the spec {want}")
    name = flavell_recording_name(base)
    if name != spec_check['recording_name']:
        raise ReleaseError(f"Recording name {name!r} in {base} differs from the spec {spec_check['recording_name']!r}")
    start = flavell_session_start_time(name).isoformat()
    if start != entry['set']['/session_start_time']['value']:
        raise ReleaseError(f"Start time {start} from {name} differs from the spec")
    bounds = [find_min_max_timepoint(base, 1, False), find_min_max_timepoint(base, 2, False),
              find_min_max_timepoint(base, segmentation=True)]
    first, end = min(b[0] for b in bounds), max(b[1] for b in bounds) + 1
    n_vol = f['acquisition/CalciumImageSeries/data'].shape[0]
    if end - first != n_vol:
        raise ReleaseError(f"NRRD volumes {first}..{end - 1} do not match the {n_vol} NWB volumes")
    missing = {'red': missing_flavell_frames(base, first, end, 2),
               'green': missing_flavell_frames(base, first, end, 1),
               'segmentation': missing_flavell_frames(base, first, end, segmentation=True)}
    if missing != {k: list(spec_check['missing_volumes'][k]) for k in missing}:
        raise ReleaseError(f"Missing volumes from the NRRD files {missing} differ from the spec "
                           f"{spec_check['missing_volumes']}")
    # The comments state these lists, in the converter's words
    for key, kinds in (('/acquisition/CalciumImageSeries@comments', ('red', 'green')),
                       ('/processing/CalciumActivity/CalciumSeriesSegmentationUntracked@comments', ('segmentation',))):
        text = entry['set'][key]['value']
        for k in kinds:
            if f"Volumes (0-based) with no {k} source file, written as zeros: {missing[k]}." not in text:
                raise ReleaseError(f"{key} does not list the missing {k} volumes {missing[k]}")
    return dict(grid_spacing=list(grid), recording_name=name, nrrd_volumes=[first, end - 1], missing=missing)


def check_zero_volumes(f, spec_check):
    """Volumes without a source file must be all zero in the copy (the converter zero-filled them)."""
    missing = spec_check['missing_volumes']
    image = f['acquisition/CalciumImageSeries/data']
    seg = f['processing/CalciumActivity/CalciumSeriesSegmentationUntracked/data']
    bad = []
    for channel, idx in (('red', 0), ('green', 1)):
        bad += [(channel, t) for t in missing[channel] if np.any(image[t, ..., idx])]
    bad += [('segmentation', t) for t in missing['segmentation'] if np.any(seg[t])]
    if bad:
        raise ReleaseError(f"Volumes listed as missing are not all zero: {bad}")
    return {k: len(v) for k, v in missing.items()}


def check_rates(f, rate):
    found = {}

    def visit(name, obj):
        if 'rate' in obj.attrs:
            found['/' + name] = float(obj.attrs['rate'])
    f.visititems(visit)
    bad = {k: v for k, v in found.items() if not np.isclose(v, rate, rtol=0, atol=1e-9)}
    if bad:
        raise ReleaseError(f"Rates differ from {rate} Hz: {bad}")
    return f"{len(found)} rate attributes, all {rate} Hz"


def check_centroids_in_grid(f, spec_check):
    shape = f[spec_check['image']].shape[1:4]
    pts = np.concatenate([f[p]['data'][()] for p in expand_pattern(f, spec_check['series'])])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    inside = np.all((pts >= -0.5) & (pts <= np.asarray(shape) - 0.5), axis=1)
    frac = float(inside.mean()) if len(pts) else 1.0
    if frac < spec_check['min_fraction']:
        raise ReleaseError(f"Only {frac:.6f} of the centroids lie in the voxel grid {shape}: not voxel indices?")
    return f"{int(inside.sum())}/{len(pts)} finite centroids inside the voxel grid {tuple(shape)}"


def check_links_resolve(f):
    dangling = []

    def walk(group, path):
        for name in group:
            child = f"{path.rstrip('/')}/{name}"
            link = group.get(name, getlink=True)
            if isinstance(link, h5py.SoftLink):
                if link.path not in f:
                    dangling.append((child, link.path))
                continue
            obj = group.get(name)
            if isinstance(obj, h5py.Group):
                walk(obj, child)
    walk(f, '/')
    if dangling:
        raise ReleaseError(f"Dangling soft links: {dangling}")
    return 'all soft links resolve'


def remaining_timestamps(f):
    left = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and name.endswith('/timestamps'):
            left.append('/' + name)
    f.visititems(visit)
    return left


# ---------------------------------------------------------------------------------------------------------- patch

def apply_plan(f, plan):
    """Write the planned changes to an open (r+) copy, then read every set field back."""
    for s in plan.structure:
        if s['op'] == 'delete':
            del f[s['path']]
        elif s['op'] == 'move':
            f.move(s['path'], s['new'])
        elif s['op'] == 'delete_attr':
            del f[s['path']].attrs[s['attr']]
        elif s['op'] == 'link':
            del f[s['path']]
            f[s['path']] = h5py.SoftLink(s['new'])
        elif s['op'] == 'timestamps_to_rate':
            group = f[s['path']]
            del group['timestamps']
            # As pynwb writes a series with rate: a scalar float64 starting_time with attributes rate and unit
            ds = group.create_dataset('starting_time', data=np.float64(s['first'] / s['rate']))
            ds.attrs.create('rate', np.float64(s['rate']))
            ds.attrs.create('unit', 'seconds', dtype=h5py.string_dtype())
        elif s['op'] == 'replace_segmentation':
            apply_replace_segmentation(f, s)
        elif s['op'] == 'filter_gt':
            apply_filter_gt(f, s, plan.payload[s['id']], plan.identifier)
    for s in plan.sets:
        if s['changed']:
            write_field(f, s['path'], s['attr'], s['new'], create=s['create'])
    check_planned_values(f, plan)


def check_planned_values(f, plan):
    """Every planned change is in the file: set values, deletions, moves, links and rate-form series."""
    for s in plan.sets:
        got = read_field(f, s['path'], s['attr'])
        if not same_value(_plain(got), _plain(s['new'])):
            raise ReleaseError(f"{s['key']}: planned {s['new']!r}, found {got!r}")
    for s in plan.structure:
        op, path = s['op'], s['path']
        if op == 'delete' and f.get(path, getlink=True) is not None:
            raise ReleaseError(f"{path} should be deleted")
        elif op == 'delete_attr' and path in f and s['attr'] in f[path].attrs:
            raise ReleaseError(f"{path}@{s['attr']} should be deleted")
        elif op == 'move' and (s['new'] not in f or path in f):
            raise ReleaseError(f"{path} should have moved to {s['new']}")
        elif op == 'link':
            link = f.get(path, getlink=True)
            if not isinstance(link, h5py.SoftLink) or link.path != s['new']:
                raise ReleaseError(f"{path} should link to {s['new']}, found {link}")
        elif op == 'timestamps_to_rate':
            group = f[path]
            st = group.get('starting_time')
            if 'timestamps' in group or st is None or float(st[()]) != s['first'] / s['rate'] \
                    or float(st.attrs.get('rate', np.nan)) != s['rate']:
                raise ReleaseError(f"{path}: expected starting_time {s['first'] / s['rate']!r} s at {s['rate']!r} Hz")
        elif op == 'filter_gt' and (s['new_table'] not in f or s['strict_table'] not in f):
            raise ReleaseError(f"{s['new_table']} and {s['strict_table']} should exist")
    return f"{len(plan.sets)} set fields and {len(plan.structure)} structure changes as planned"


# ------------------------------------------------------------------------- data replacement (second Leifer file)
# Two structure ops that change data, used only to build the Leifer file the paper's numbers come from from the same
# raw source as the first Leifer file. Their inputs are the StarDist project's masks and the paper's click status;
# everything else in the file stays byte-identical to the source.

def _open_zarr(path):
    import zarr
    if not Path(path).exists():
        raise ReleaseError(f"zarr {path} does not exist")
    return zarr.open(str(path), mode='r')


def plan_replace_segmentation(f, plan, op, op_id):
    """op: path (the segmentation data), zarr (masks), transpose (zarr axes -> the dataset's), source."""
    path, zpath = op['path'], op['zarr']
    axes = [int(a) for a in op['transpose']]
    if path not in f or not isinstance(f[path], h5py.Dataset):
        raise ReleaseError(f"replace_segmentation: {path} is not a dataset in the source")
    z = _open_zarr(zpath)
    ds = f[path]
    shape = tuple(z.shape[a] for a in axes)
    if axes[0] != 0 or sorted(axes) != list(range(len(axes))):
        raise ReleaseError(f"replace_segmentation: transpose {axes} must keep time first")
    if shape != ds.shape or np.dtype(z.dtype) != ds.dtype:
        raise ReleaseError(f"replace_segmentation: {zpath} {z.shape} {z.dtype} transposed {axes} gives {shape} "
                           f"{z.dtype}; {path} is {ds.shape} {ds.dtype}")
    plan.structure.append(dict(id=op_id, op='replace_segmentation', path=path, zarr=str(zpath), transpose=axes,
                               old=f"array{ds.shape} {ds.dtype} ({ds.id.get_storage_size() / 2 ** 20:.0f} MiB)",
                               new=f"{zpath} {tuple(z.shape)}, axes {axes}", inputs={str(zpath): input_digest(zpath)},
                               source=op['source']))
    plan.allow(('D', path), op_id)


def _copy_attrs(src_attrs, dst_attrs, skip=()):
    for k in src_attrs:
        if k not in skip:
            dst_attrs.create(k, src_attrs[k], dtype=src_attrs.get_id(k).dtype)


def _volume_xyz(z, t, axes):
    """Volume t of the zarr, in the dataset's axis order (axes includes time first)."""
    return np.ascontiguousarray(np.transpose(z[t], [a - 1 for a in axes[1:]]))


def apply_replace_segmentation(f, s):
    old = f[s['path']]
    shape, dtype, attrs_owner = old.shape, old.dtype, old
    opts = dict(chunks=old.chunks, compression=old.compression, compression_opts=old.compression_opts,
                shuffle=old.shuffle, fletcher32=old.fletcher32)
    attrs = {k: (attrs_owner.attrs[k], attrs_owner.attrs.get_id(k).dtype) for k in attrs_owner.attrs}
    del f[s['path']]
    new = f.create_dataset(s['path'], shape=shape, dtype=dtype, **opts)
    for k, (v, dt) in attrs.items():
        new.attrs.create(k, v, dtype=dt)
    z = _open_zarr(s['zarr'])
    for t in range(shape[0]):
        new[t] = _volume_xyz(z, t, s['transpose'])


def check_replaced_segmentation(f, s):
    """The copy's segmentation equals the zarr, volume by volume."""
    z = _open_zarr(s['zarr'])
    ds = f[s['path']]
    h = hashlib.sha256()
    n_labels = 0
    for t in range(ds.shape[0]):
        want = _volume_xyz(z, t, s['transpose'])
        got = ds[t]
        if not np.array_equal(got, want):
            raise ReleaseError(f"{s['path']} volume {t} differs from {s['zarr']}")
        h.update(want.tobytes())
        n_labels += len(np.unique(want)) - int((want == 0).any())
    return dict(volumes=int(ds.shape[0]), objects=int(n_labels), sha256_of_volumes=h.hexdigest())


def _git_rev_of(prov):
    rev = str(prov.get('barlow_track_git') or '').split()
    return rev[0] if rev else None


def _backup_of(path):
    path = Path(path)
    return path.with_name(path.stem + '.xy0p3226' + path.suffix)


def check_gt_rebuilt(prov_path, commit, data_path):
    """Refuse a GT product written before `commit` (the Leifer voxel-size fix), or one whose data file or provenance
    equals its pre-fix backup (<name>.xy0p3226<ext>, written by rebuild_leifer_gt_units.sbatch)."""
    prov_path = Path(prov_path)
    if not prov_path.exists():
        raise ReleaseError(f"{prov_path} does not exist")
    prov = json.loads(prov_path.read_text())
    rev = _git_rev_of(prov)
    if rev is None:
        raise ReleaseError(f"{prov_path} records no barlow_track_git")
    rc = subprocess.run(['git', '-C', str(REPO_ROOT), 'merge-base', '--is-ancestor', commit, rev],
                        capture_output=True).returncode
    if rc == 1:
        raise ReleaseError(f"{prov_path} was written at barlow_track {rev}, before {commit} (the Leifer 0.25 um "
                           f"voxel-size fix): run rebuild_leifer_gt_units.sbatch first")
    if rc != 0:
        raise ReleaseError(f"{prov_path}: barlow_track_git {rev} is unknown to {REPO_ROOT} (git fetch?)")
    for p in (prov_path, Path(data_path)):
        backup = _backup_of(p)
        if backup.exists() and backup.read_bytes() == p.read_bytes():
            raise ReleaseError(f"{p} equals its pre-fix backup {backup.name}")
    return dict(provenance=str(prov_path), data=str(data_path), barlow_track_git=rev, created=prov.get('created'))


def _sha256_small(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_digest(path):
    """sha256 of an input file, or of a directory (zarr): every file's relative path and bytes, in sorted order."""
    path = Path(path)
    if path.is_file():
        return _sha256_small(path)
    if not path.is_dir():
        raise ReleaseError(f"input {path} does not exist")
    h = hashlib.sha256()
    for p in sorted(q for q in path.rglob('*') if q.is_file()):
        h.update(str(p.relative_to(path)).encode() + b'\0')
        with open(p, 'rb') as fh:
            for block in iter(lambda: fh.read(BLOCK), b''):
                h.update(block)
    return h.hexdigest()


def _decoded(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.asarray(values).ravel()]


def _series_volumes(group):
    """Volume index of each row of a source centroid series (explicit timestamps, as in the raw file)."""
    if 'timestamps' not in group:
        raise ReleaseError(f"{group.name}: filter_gt expects explicit volume-index timestamps in the source")
    return np.asarray(group['timestamps'][()])


def plan_filter_gt(f, plan, op, op_id):
    """op: table (NeuronSegmentationID), centroids (NeuronCentroids), new_table (per-click status table), status
    (gt_tracks_from_clicks-format _status.npz), gt_h5 (the GT project's tracks, must equal the status labels),
    strict_status / strict_table / strict_table_description (the strict GT the paper matches identities on, written
    as labels), require_commit, new_table_description, source.

    The table's columns become the status file's labels (StarDist IDs of the assigned clicks, NaN elsewhere); the
    status codes of every click go into new_table. Refused unless the status file matches the source's clicks one
    to one and both GT products were written after require_commit.
    """
    import pandas as pd
    table, cpath, new_table = op['table'], op['centroids'], op['new_table']
    status_path, gt_path = Path(op['status']), Path(op['gt_h5'])
    status_prov = status_path.with_name(status_path.name.replace('_status.npz', '_provenance.json'))
    gt_prov = gt_path.with_name(gt_path.stem + '_provenance.json')
    strict_path = Path(op['strict_status'])
    strict_prov = strict_path.with_name(strict_path.name.replace('_status.npz', '_provenance.json'))
    gates = [check_gt_rebuilt(status_prov, op['require_commit'], status_path),
             check_gt_rebuilt(gt_prov, op['require_commit'], gt_path),
             check_gt_rebuilt(strict_prov, op['require_commit'], strict_path)]
    status, label, names, codes = _load_status(status_path)
    strict, strict_label, strict_names, strict_codes = _load_status(strict_path)
    if strict_names != names or strict.shape != status.shape:
        raise ReleaseError(f"filter_gt: {strict_path} has other neurons or volumes than {status_path}")
    if not np.array_equal(strict == strict_codes['no_click'], status == codes['no_click']):
        raise ReleaseError(f"filter_gt: {strict_path} and {status_path} have different clicks")
    if not np.array_equal(np.isfinite(strict_label), strict == strict_codes['assigned']):
        raise ReleaseError(f"filter_gt: {strict_path}: labels are not finite exactly at the assigned clicks")
    both = np.isfinite(strict_label) & np.isfinite(label)
    if not np.array_equal(strict_label[both], label[both]):
        raise ReleaseError("filter_gt: a click has different StarDist labels in the strict and paper status files")
    if table not in f or cpath not in f:
        raise ReleaseError(f"filter_gt: {table} or {cpath} not in the source")
    for p in (new_table, op['strict_table']):
        if p in f:
            raise ReleaseError(f"filter_gt: {p} already exists")
    colnames = _decoded(f[table].attrs['colnames'])
    if sorted(colnames) != sorted(names) or sorted(f[cpath]) != sorted(names):
        raise ReleaseError(f"filter_gt: the status neurons differ from {table} / {cpath}")
    n_vol = status.shape[0]
    if status.shape != label.shape or status.shape[1] != len(names):
        raise ReleaseError(f"filter_gt: status {status.shape} / label {label.shape} / {len(names)} names")
    if not np.array_equal(np.asarray(f[table]['id'][()]), np.arange(n_vol)):
        raise ReleaseError(f"filter_gt: {table}/id is not the volume index 0..{n_vol - 1}")
    no_click, assigned = codes['no_click'], codes['assigned']
    for j, name in enumerate(names):
        g = f[cpath][name]
        if not np.array_equal(_series_volumes(g), np.arange(n_vol)):
            raise ReleaseError(f"filter_gt: {g.name} rows are not volumes 0..{n_vol - 1}")
        clicked = np.isfinite(g['data'][()]).all(axis=1)
        if not np.array_equal(clicked, status[:, j] != no_click):
            raise ReleaseError(f"filter_gt: {name}: the status file's clicks differ from the source's")
        if f[table][name].shape != (n_vol,):
            raise ReleaseError(f"filter_gt: {table}/{name} has shape {f[table][name].shape}")
    if not np.array_equal(np.isfinite(label), status == assigned):
        raise ReleaseError("filter_gt: labels are not finite exactly at the assigned clicks")
    gt = pd.read_hdf(gt_path)
    ids = gt.xs('raw_segmentation_id', level=1, axis=1).reindex(columns=names).reindex(index=range(n_vol))
    ids = ids.to_numpy(dtype=float)
    if not (np.array_equal(np.isfinite(ids), np.isfinite(label)) and np.array_equal(ids[np.isfinite(ids)],
                                                                                    label[np.isfinite(label)])):
        raise ReleaseError(f"filter_gt: {gt_path} raw_segmentation_id differs from the status labels")
    counts = {k: int((status == v).sum()) for k, v in codes.items()}
    expected = json.loads(status_prov.read_text()).get('summary', {}).get('status_counts')
    if expected is not None and expected != counts:
        raise ReleaseError(f"filter_gt: status counts {counts} differ from the provenance's {expected}")
    plan.payload[op_id] = dict(status=status.astype(np.int8), label=label.astype(np.float64), names=names,
                               codes=codes, description=op['new_table_description'],
                               strict_label=strict_label.astype(np.float64),
                               strict_description=op['strict_table_description'])
    plan.structure.append(dict(
        id=op_id, op='filter_gt', path=table, new_table=new_table, strict_table=op['strict_table'], centroids=cpath,
        counts=counts, strict_assigned=int(np.isfinite(strict_label).sum()),
        old=f"{table}: an ID for every click", new=f"StarDist IDs of the {counts['assigned']} assigned clicks; "
                                                 f"every click's status in {new_table}",
        inputs={str(p): input_digest(p) for p in (status_path, gt_path, strict_path, status_prov, gt_prov, strict_prov)},
        gates=gates, source=op['source']))
    for name in names:
        plan.allow(('D', f"{table}/{name}"), op_id)
    plan.allow_prefix.append((new_table, op_id))
    plan.allow_prefix.append((op['strict_table'], op_id))


def _load_status(path):
    with np.load(path, allow_pickle=False) as z:
        return z['status'], z['label'], _decoded(z['names']), json.loads(str(z['codes']))


def _object_id(identifier, path):
    """Deterministic NWB object_id for an object this script creates."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"barlow_track-release/{identifier}{path}"))


def _table_like(f, template, path, description, columns, column_description, identifier):
    """A copy of the DynamicTable `template` at `path` with new column data, descriptions and object_ids."""
    f.copy(template, path)
    new = f[path]
    new.attrs['description'] = description
    new.attrs['object_id'] = _object_id(identifier, new.name)
    new['id'].attrs['object_id'] = _object_id(identifier, new.name + '/id')
    for name, data in columns.items():
        old = new[name]
        attrs = {k: (old.attrs[k], old.attrs.get_id(k).dtype) for k in old.attrs}
        del new[name]
        ds = new.create_dataset(name, data=data)
        for k, (v, dt) in attrs.items():
            ds.attrs.create(k, v, dtype=dt)
        ds.attrs['description'] = column_description.format(name=name)
        ds.attrs['object_id'] = _object_id(identifier, ds.name)


def apply_filter_gt(f, s, payload, identifier):
    table = f[s['path']]
    names = payload['names']
    for j, name in enumerate(names):
        table[name][...] = payload['label'][:, j]
    _table_like(f, table, s['new_table'], payload['description'],
                {n: payload['status'][:, j] for j, n in enumerate(names)},
                "Click status of {name} per volume (codes in the table description)", identifier)
    _table_like(f, table, s['strict_table'], payload['strict_description'],
                {n: payload['strict_label'][:, j] for j, n in enumerate(names)},
                "Strict StarDist label of {name}'s click per volume (NaN: not assigned under the strict rule)",
                identifier)


def _same_labels(got, want):
    return np.array_equal(np.isfinite(got), np.isfinite(want)) and np.array_equal(got[np.isfinite(got)],
                                                                                  want[np.isfinite(want)])


def check_filtered_gt(f, s, payload):
    """The ID columns hold the paper labels, the status table the codes, the strict table the strict labels."""
    for j, name in enumerate(payload['names']):
        if not _same_labels(f[s['path']][name][()], payload['label'][:, j]):
            raise ReleaseError(f"{s['path']}/{name} differs from the status labels")
        if not np.array_equal(f[s['new_table']][name][()], payload['status'][:, j]):
            raise ReleaseError(f"{s['new_table']}/{name} differs from the status codes")
        if not _same_labels(f[s['strict_table']][name][()], payload['strict_label'][:, j]):
            raise ReleaseError(f"{s['strict_table']}/{name} differs from the strict labels")
    ids = []
    for t in (s['new_table'], s['strict_table']):
        ids += [f[t].attrs['object_id']] + [f[t][k].attrs['object_id'] for k in f[t]]
    if len(set(ids)) != len(ids):
        raise ReleaseError("filter_gt: the new tables' object_ids are not unique")
    return dict(neurons=len(payload['names']), counts=s['counts'], strict_assigned=s['strict_assigned'])


def clicks_in_masks(get_volume, f, centroids, names, label, volumes):
    """Assigned clicks (finite label) whose rounded voxel holds their label: the masks and clicks share a grid."""
    inside = total = 0
    xyz = np.stack([f[centroids][n]['data'][()] for n in names], axis=1)  # (T, N, 3), x, y, z voxels
    for t in volumes:
        js = np.flatnonzero(np.isfinite(label[t]))
        if not len(js):
            continue
        vol = get_volume(t)
        vox = np.clip(np.round(xyz[t, js]).astype(int), 0, np.asarray(vol.shape) - 1)
        inside += int((vol[vox[:, 0], vox[:, 1], vox[:, 2]] == label[t, js]).sum())
        total += len(js)
    return dict(volumes=len(volumes), assigned_clicks=total, inside_their_mask=inside)


def check_clicks_in_masks(f, plan, on_copy):
    """Precondition (sampled, from the zarr) or verification (every volume, from the copy)."""
    rep = [s for s in plan.structure if s['op'] == 'replace_segmentation']
    gts = [s for s in plan.structure if s['op'] == 'filter_gt']
    if len(rep) != 1 or len(gts) != 1:
        return None
    rep, gt = rep[0], gts[0]
    payload = plan.payload[gt['id']]
    n_vol = payload['label'].shape[0]
    if on_copy:
        ds = f[rep['path']]
        get_volume, volumes = (lambda t: ds[t]), range(n_vol)
    else:
        z = _open_zarr(rep['zarr'])
        get_volume, volumes = (lambda t: _volume_xyz(z, t, rep['transpose'])), range(0, n_vol, 25)
    res = clicks_in_masks(get_volume, f, gt['centroids'], payload['names'], payload['label'], list(volumes))
    if res['inside_their_mask'] != res['assigned_clicks']:
        raise ReleaseError(f"Assigned clicks outside their StarDist mask: {res}")
    return res


# --------------------------------------------------------------------------------------------------- byte identity

def _digest_values(values):
    return hashlib.sha256(repr(values).encode('utf-8')).hexdigest()


def _hash_elements(h, values):
    """Hash object / string values element by element as bytes (repr would truncate long arrays)."""
    arr = np.asarray(values, dtype=object) if not isinstance(values, np.ndarray) else values
    for v in arr.ravel() if arr.ndim else [arr[()]]:
        if isinstance(v, str):
            b = b's' + v.encode('utf-8')
        elif isinstance(v, bytes):
            b = b'b' + v
        elif isinstance(v, np.ndarray):
            v = np.ascontiguousarray(v)
            b = b'a' + f"{v.dtype.str}{v.shape}".encode() + v.tobytes()
        else:
            b = b'r' + repr(v).encode('utf-8')
        h.update(len(b).to_bytes(8, 'little'))
        h.update(b)


def _chunk_offsets(ds):
    offsets = []
    try:
        ds.id.chunk_iter(lambda info: offsets.append(tuple(info.chunk_offset)))
    except AttributeError:  # h5py < 3.8: walk the chunk grid
        import itertools
        grid = [range(0, n, c) for n, c in zip(ds.shape, ds.chunks)]
        for off in itertools.product(*grid):
            try:
                ds.id.read_direct_chunk(off)
                offsets.append(off)
            except (OSError, ValueError, KeyError):
                pass  # not allocated
    return sorted(offsets)


def dataset_fingerprint(f, ds):
    """dtype, shape, storage filters and the sha256 of the contents.

    Chunked datasets are hashed chunk by chunk over the stored (compressed) bytes, in logical order: equal hashes
    mean equal storage, which implies equal values. Others are hashed over their values, in blocks along axis 0.
    """
    dt = ds.dtype
    meta = dict(dtype=dt.str if dt.kind != 'O' else repr(h5py.check_dtype(vlen=dt) or h5py.check_dtype(ref=dt)),
                shape=ds.shape, chunks=ds.chunks, compression=ds.compression, opts=ds.compression_opts,
                shuffle=ds.shuffle, fletcher32=ds.fletcher32, scaleoffset=ds.scaleoffset)
    h = hashlib.sha256()
    small = None
    if h5py.check_dtype(ref=dt) is not None:
        values = [f[r].name if r else None for r in np.asarray(ds[()]).ravel()]
        h.update(repr(values).encode())
    elif dt.kind == 'O' or h5py.check_string_dtype(dt) is not None:
        raw = ds[()]
        _hash_elements(h, raw)
        small = to_python(raw)
    elif ds.chunks is not None:
        for off in _chunk_offsets(ds):
            mask, raw = ds.id.read_direct_chunk(off)
            h.update(repr((off, mask, len(raw))).encode())
            h.update(raw)
    else:
        if ds.ndim == 0 or ds.size <= 16:
            small = to_python(ds[()])
        if ds.ndim == 0:
            h.update(np.asarray(ds[()]).tobytes())
        else:
            step = max(1, BLOCK // max(1, ds.dtype.itemsize * int(np.prod(ds.shape[1:]))))
            for i in range(0, ds.shape[0], step):
                h.update(np.ascontiguousarray(ds[i:i + step]).tobytes())
    meta['sha256'] = h.hexdigest()
    meta['preview'] = preview(small) if small is not None else f"array{ds.shape} {dt} sha256:{meta['sha256'][:12]}"
    return meta


def attr_fingerprint(f, attrs, name):
    value = attrs[name]
    dtype = attrs.get_id(name).dtype
    if isinstance(value, h5py.Reference):
        value = ('ref', f[value].name if value else None)
    elif isinstance(value, np.ndarray) and h5py.check_dtype(ref=value.dtype) is not None:
        value = ('ref', [f[r].name if r else None for r in value.ravel()])
    else:
        value = to_python(value)
    dt = repr(h5py.check_string_dtype(dtype)) if h5py.check_string_dtype(dtype) else dtype.str
    v = value.tolist() if isinstance(value, np.ndarray) else value
    return dict(dtype=dt, sha256=_digest_values((dt, v)), preview=preview(value))


def snapshot(f, to_src=lambda p: p):
    """Fingerprint of every group, dataset, attribute and link, keyed in source space (to_src maps moved paths)."""
    entries = {}

    def add_attrs(obj, path):
        for name in obj.attrs:
            entries[('A', to_src(path), name)] = attr_fingerprint(f, obj.attrs, name)

    def walk(group, path):
        entries[('G', to_src(path))] = dict(sha256='group', preview='<group>')
        add_attrs(group, path)
        for name in group:
            child = f"{path.rstrip('/')}/{name}"
            link = group.get(name, getlink=True)
            if isinstance(link, h5py.SoftLink):
                entries[('L', to_src(child))] = dict(sha256=to_src(link.path), preview=f"-> {link.path}")
            elif isinstance(link, h5py.ExternalLink):
                entries[('L', to_src(child))] = dict(sha256=f"{link.filename}:{link.path}",
                                                     preview=f"-> {link.filename}:{link.path}")
            elif isinstance(group[name], h5py.Group):
                walk(group[name], child)
            else:
                entries[('D', to_src(child))] = dataset_fingerprint(f, group[name])
                add_attrs(group[name], child)

    walk(f, '/')
    return entries


def _fp_equal(a, b):
    keys = [k for k in a if k != 'preview']
    return all(a.get(k) == b.get(k) for k in keys) and set(a) == set(b)


def key_str(key):
    kind, path = key[0], key[1]
    return f"{path}@{key[2]}" if kind == 'A' else (f"{path} (link)" if kind == 'L' else path)


def compare_snapshots(src, dst, plan):
    """Changed entries inside the allowlist, and violations (changes outside it)."""
    changed, violations = [], []
    for key in sorted(set(src) | set(dst), key=lambda k: (k[1], k[0], k[2:])):
        a, b = src.get(key), dst.get(key)
        if a is not None and b is not None and _fp_equal(a, b):
            continue
        op_id = plan.allowed_by(key)
        row = (key, a['preview'] if a else '<absent>', b['preview'] if b else '<absent>', op_id)
        (changed if op_id is not None else violations).append(row)
    return changed, violations


def print_change_table(changed, plan):
    """Changed paths as old -> new, grouped by the spec entry that allows them."""
    groups = OrderedDict()
    for row in changed:
        groups.setdefault(row[3], []).append(row)
    log(f"Changed paths ({len(changed)} entries, {len(groups)} spec entries):")
    for op_id, rows in groups.items():
        key, old, new, _ = rows[0]
        more = f"  (+{len(rows) - 1} more)" if len(rows) > 1 else ''
        moved = plan.to_dst(key[1])
        where = key_str(key) + (f"  (now {moved})" if moved != key[1] else '')
        print(f"  [{op_id}]{more}\n    {where}\n      {old}\n   -> {new}")


# ---------------------------------------------------------------------------------------------------- read checks

def pynwb_validate(path):
    from pynwb import NWBHDF5IO, validate
    with NWBHDF5IO(str(path), 'r', load_namespaces=True) as io:
        io.read()
        result = validate(io=io)
    errors = result[0] if isinstance(result, tuple) else result
    return sorted(str(e) for e in errors)


def run_nwbinspector(path, limit=15):
    try:
        from nwbinspector import inspect_nwbfile
    except ImportError:
        return dict(installed=False)
    counts = OrderedDict()
    for msg in inspect_nwbfile(nwbfile_path=str(path), skip_validate=True):
        key = f"{msg.importance.name} {msg.check_function_name}"
        counts.setdefault(key, []).append(f"{msg.location}: {msg.message}")
    for key, msgs in counts.items():
        print(f"  nwbinspector {key} x{len(msgs)}: {msgs[0][:200]}")
    return dict(installed=True, counts={k: len(v) for k, v in counts.items()},
                examples={k: v[:3] for k, v in list(counts.items())[:limit]})


def check_volume_index_readers(src, dst, series_paths):
    """Both readers give the same volume indices for every converted series, before and after."""
    from pynwb import NWBHDF5IO
    from wbfm.utils.nwb.utils_nwb_export import _spatial_series_volume_index
    from barlow_track.scripts.paper_scripts.revision.gt_positions import centroid_volume_index
    if not series_paths:
        return 'no series converted'
    wbfm_index = {}
    for label, path in (('src', src), ('dst', dst)):
        with h5py.File(path, 'r') as f:
            ids = {p: f[p].attrs['object_id'] for p in series_paths}
            barlow = {p: centroid_volume_index(f[p]) for p in series_paths}
        with NWBHDF5IO(str(path), 'r', load_namespaces=True) as io:
            nwb = io.read()
            wbfm = {}
            for p in series_paths:
                series = nwb.objects[_decode(ids[p])]
                wbfm[p] = np.asarray(_spatial_series_volume_index(series, series.data.shape[0]))
        wbfm_index[label] = (wbfm, barlow)
    for p in series_paths:
        ref = wbfm_index['src'][0][p]
        for label, (wbfm, barlow) in wbfm_index.items():
            for reader, got in (('wbfm', wbfm[p]), ('barlow_track', barlow[p])):
                if not np.array_equal(np.asarray(got, dtype=float), np.asarray(ref, dtype=float)):
                    raise ReleaseError(f"{p}: {reader} volume index of {label} differs from the source's")
    return f"{len(series_paths)} series: same volume indices from both readers, before and after"


def _shape(x):
    return None if x is None else tuple(int(n) for n in x.shape)


def load_with_wbfm(path):
    from wbfm.utils.projects.finished_project_data import ProjectData
    project = ProjectData.load_final_project_data_from_nwb(str(path), lazy_segmentation=True, load_traces=False)
    try:
        units = project.physical_unit_conversion
        return dict(tracks=project.final_tracks, red=_shape(project.red_data),
                    segmentation=_shape(getattr(project, 'segmentation', None)),
                    raw_segmentation=_shape(getattr(project, 'raw_segmentation', None)),
                    units=None if units is None else dict(
                        volumes_per_second=float(units.volumes_per_second),
                        um_per_pixel_xy=float(units.zimmer_fluroscence_um_per_pixel_xy),
                        um_per_pixel_z=float(units.zimmer_um_per_pixel_z)))
    finally:
        io = getattr(project, '_nwb_io', None)
        if io is not None:
            io.close()


def check_wbfm_load(src, dst, expected_ids=None):
    """GT centroids, their volume index and segmentation IDs from wbfm's loader: copy == source.

    expected_ids (names, label array (volumes, neurons)): the copy's segmentation IDs were replaced (filter_gt); they
    must equal label instead, and every other field must still equal the source's.
    """
    a, b = load_with_wbfm(src), load_with_wbfm(dst)
    ta, tb = a['tracks'], b['tracks']
    if ta is None or tb is None:
        raise ReleaseError(f"wbfm loaded no tracks (source: {ta is not None}, copy: {tb is not None})")
    if not np.array_equal(np.asarray(ta.index), np.asarray(tb.index)):
        raise ReleaseError("wbfm: the volume index of the GT tracks differs")
    if list(ta.columns) != list(tb.columns):
        raise ReleaseError("wbfm: the GT track columns differ")
    if expected_ids is None:
        if not ta.equals(tb):
            raise ReleaseError("wbfm: the GT centroids or segmentation IDs differ")
    else:
        names, label = expected_ids
        id_fields = {'raw_segmentation_id', 'raw_neuron_ind_in_list'}
        other = [c for c in ta.columns if c[1] not in id_fields]
        if not ta[other].equals(tb[other]):
            raise ReleaseError("wbfm: the GT centroids differ from the source's")
        got = tb.xs('raw_segmentation_id', level=1, axis=1).reindex(columns=names)
        got = got.reindex(index=range(label.shape[0])).to_numpy(dtype=float)
        if not (np.array_equal(np.isfinite(got), np.isfinite(label))
                and np.array_equal(got[np.isfinite(got)], label[np.isfinite(label)])):
            raise ReleaseError("wbfm: the GT segmentation IDs differ from the filtered GT")
    for k in ('red', 'segmentation', 'raw_segmentation'):
        if a[k] != b[k]:
            raise ReleaseError(f"wbfm: {k} shape {a[k]} -> {b[k]}")
    fields = sorted({c[1] for c in ta.columns})
    return dict(volumes=[int(ta.index.min()), int(ta.index.max())], n_volumes=len(ta), n_neurons=len({c[0] for c in ta.columns}),
                fields=fields, red=a['red'], raw_segmentation=a['raw_segmentation'],
                units_source=a['units'], units_release=b['units'])


# --------------------------------------------------------------------------------------------------- provenance

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(BLOCK), b''):
            h.update(block)
    return h.hexdigest()


def copy_with_sha256(src, dst):
    """Copy src to dst; returns the sha256 of the bytes copied."""
    h = hashlib.sha256()
    with open(src, 'rb') as fi, open(dst, 'wb') as fo:
        for block in iter(lambda: fi.read(BLOCK), b''):
            h.update(block)
            fo.write(block)
    return h.hexdigest()


def git_revision(path):
    path = Path(path)
    try:
        commit = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, check=True).stdout.strip()
        top = subprocess.run(['git', '-C', str(path), 'rev-parse', '--show-toplevel'], capture_output=True, text=True,
                             check=True).stdout.strip()
        return dict(path=top, commit=commit, modified_tracked_files=bool(dirty))
    except (subprocess.CalledProcessError, FileNotFoundError):
        return dict(path=str(path), commit=None)


def code_revisions():
    import wbfm
    return dict(barlow_track=git_revision(REPO_ROOT), wbfm=git_revision(Path(wbfm.__file__).resolve().parent))


def require_fixed_wbfm():
    """The release must be verified with the corrected NWB reader (wbfm PR #1184)."""
    import wbfm
    from wbfm.utils.nwb import utils_nwb_export
    if not hasattr(utils_nwb_export, '_spatial_series_volume_index'):
        raise ReleaseError(f"wbfm at {wbfm.__file__} lacks the corrected NWB reader (wbfm PR #1184); put that "
                           f"checkout first on PYTHONPATH")
    return wbfm.__file__


def require_dependencies():
    """Import everything the verification needs now, before any copy: a stale checkout fails at once."""
    require_fixed_wbfm()
    import pynwb  # noqa: F401
    from pynwb import NWBHDF5IO, validate  # noqa: F401
    from wbfm.utils.projects.finished_project_data import ProjectData  # noqa: F401
    try:
        from barlow_track.scripts.paper_scripts.revision.gt_positions import centroid_volume_index  # noqa: F401
    except ImportError as e:
        raise ReleaseError(f"barlow_track at {REPO_ROOT} lacks gt_positions.centroid_volume_index ({e}); update the "
                           f"checkout") from None
    if not hasattr(ProjectData, 'load_final_project_data_from_nwb'):
        raise ReleaseError("wbfm ProjectData lacks load_final_project_data_from_nwb; update the wbfm checkout")


def json_default(o):
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if o is MISSING:
        return None
    return str(o)


def write_json(path, data):
    tmp = Path(f"{path}.{os.getpid()}.tmp")  # several jobs may share one out_dir
    with open(tmp, 'w') as fh:
        json.dump(data, fh, indent=1, default=json_default)
    os.replace(tmp, path)


def rebuild_manifest(out_dir, spec_path):
    """release_manifest.json from the per-file manifests in out_dir; identifiers must be unique."""
    files = OrderedDict()
    for p in sorted(Path(out_dir).glob('*.manifest.json')):
        with open(p) as fh:
            entry = json.load(fh)
        release = Path(out_dir) / Path(entry['release']).name
        if not release.exists() or release.stat().st_size != entry['release_bytes']:
            raise ReleaseError(f"{p.name} describes {release}, which is missing or has another size; delete the "
                               f"stale manifest or rebuild the file")
        files[entry['name']] = entry
    ids = {}
    for name, entry in files.items():
        if entry['identifier'] in ids:
            raise ReleaseError(f"Identifier {entry['identifier']!r} of {name} also in {ids[entry['identifier']]}")
        ids[entry['identifier']] = name
    manifest = dict(created=datetime.datetime.now().astimezone().isoformat(), spec=str(spec_path),
                    identifiers_unique=True, files=files)
    write_json(Path(out_dir) / MANIFEST_NAME, manifest)
    return manifest


# ---------------------------------------------------------------------------------------------------------- driver

def check_out_dir(out_dir, spec):
    out = Path(out_dir).resolve()
    for name, entry in spec['files'].items():
        src = Path(entry['source']).resolve()
        if out == src.parent:
            raise ReleaseError(f"--out_dir {out} is the source directory of {name}; choose a separate release dir")
        if (out / entry['release_name']).resolve() == src:
            raise ReleaseError(f"{name}: the release path would overwrite the source")


def check_unique_identifiers(plans_or_ids):
    seen = {}
    for name, ident in plans_or_ids.items():
        if ident in seen:
            raise ReleaseError(f"Identifier {ident!r} used by both {seen[ident]} and {name}")
        seen[ident] = name


def expected_identifier(entry):
    field = entry['set'].get('/identifier')
    if field is not None:
        return resolve_field('/identifier', field)['value']
    with h5py.File(entry['source'], 'r') as f:
        return read_field(f, '/identifier', None)


def spec_entry_digest(entry, spec):
    """sha256 of the file's spec entry and its lab rate: a finished release is reused only under the same spec."""
    data = dict(entry=entry, rate=spec.get('labs', {}).get(entry['lab']))
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def manifest_path(out_dir, entry):
    return Path(out_dir) / f"{entry['release_name']}.manifest.json"


def finished_release(name, entry, spec, out_dir):
    """The manifest of a finished release that a rerun may skip; None if there is no release file yet.

    Raises if a release file exists but cannot be trusted: no manifest, another source or spec, or a sha256 that
    differs from the manifest's.
    """
    final = Path(out_dir) / entry['release_name']
    if not final.exists():
        return None
    mpath = manifest_path(out_dir, entry)
    if not mpath.exists():
        raise ReleaseError(f"{final} exists but {mpath.name} does not (an interrupted run?); delete {final} to "
                           f"rebuild it")
    with open(mpath) as fh:
        manifest = json.load(fh)
    problems = []
    if manifest.get('name') != name or manifest.get('source') != str(entry['source']):
        problems.append(f"the manifest is for {manifest.get('name')} from {manifest.get('source')}")
    if manifest.get('spec_entry_sha256') != spec_entry_digest(entry, spec):
        problems.append("the spec entry changed since it was released")
    for s in manifest.get('structure', []):  # data inputs (StarDist masks, GT files) must be unchanged too
        for path, digest in (s.get('inputs') or {}).items():
            try:
                now = input_digest(path)
            except ReleaseError as e:
                now = str(e)
            if now != digest:
                problems.append(f"its input {path} changed since it was released")
    if not problems:
        log(f"{name}: {final} exists; checking its sha256 against {mpath.name}")
        if sha256_file(final) != manifest.get('release_sha256'):
            problems.append("its sha256 differs from the manifest's")
    if problems:
        raise ReleaseError(f"{final} exists but cannot be reused: {'; '.join(problems)}. Delete it and "
                           f"{mpath.name} to rebuild it")
    return manifest


def release_one(name, entry, spec, out_dir, dry_run=False, skip_copy_if_identical=False, run_wbfm=True,
                run_inspector=True):
    src = Path(entry['source'])
    final = Path(out_dir) / entry['release_name']
    work = Path(str(final) + PARTIAL_SUFFIX)
    t0 = time.time()
    with h5py.File(src, 'r') as f:
        plan = make_plan(f, name, entry, spec)
    print_plan(plan, entry, final)
    if dry_run:
        if final.exists():
            log(f"{name}: {final} exists; a real run reuses it only if its manifest and sha256 match")
        return dict(name=name, plan=plan)
    done = finished_release(name, entry, spec, out_dir)
    if done is not None:
        log(f"{name}: already released ({final}, sha256 matches the manifest); skipping")
        return done

    # ---- copy
    src_sha = None
    reuse = False
    if skip_copy_if_identical and work.exists() and work.stat().st_size == src.stat().st_size:
        src_sha = sha256_file(src)
        reuse = sha256_file(work) == src_sha
    if reuse:
        log(f"{name}: {work} is byte-identical to the source; skipping the copy")
    else:
        log(f"{name}: copying {src} ({src.stat().st_size / 2 ** 30:.2f} GiB)")
        src_sha = copy_with_sha256(src, work)

    # ---- patch
    log(f"{name}: patching")
    with h5py.File(work, 'r+') as f:
        apply_plan(f, plan)

    # ---- verify
    result = verify_release(src, work, plan, entry, spec, run_wbfm=run_wbfm, run_inspector=run_inspector)
    release_sha = sha256_file(work)
    os.replace(work, final)
    manifest = OrderedDict(
        name=name, source=str(src), source_sha256=src_sha, source_bytes=src.stat().st_size,
        release=str(final.resolve()), release_sha256=release_sha, release_bytes=final.stat().st_size,
        identifier=plan.identifier, lab=entry['lab'], notes=entry.get('notes'),
        patched_fields=[dict(key=s['key'], old=_plain(s['old']), new=_plain(s['new']), source=s['source'])
                        for s in plan.sets if s['changed']],
        already_correct=[dict(key=s['key'], value=_plain(s['new']), source=s['source'])
                         for s in plan.sets if not s['changed']],
        structure=[{k: v for k, v in s.items() if k not in ('first', 'n')} for s in plan.structure
                   if s['op'] != 'timestamps_to_rate'],
        converted_series=[dict(path=s['path'], volumes=[s['first'], s['first'] + s['n'] - 1], rate_hz=s['rate'],
                               starting_time=s['first'] / s['rate'], source=s['source'])
                          for s in plan.structure if s['op'] == 'timestamps_to_rate'],
        verification=result, code=code_revisions(), spec=str(SPEC_PATH),
        spec_entry_sha256=spec_entry_digest(entry, spec),
        finished=datetime.datetime.now().astimezone().isoformat(), seconds=round(time.time() - t0, 1))
    write_json(manifest_path(out_dir, entry), manifest)
    log(f"{name}: released {final} ({time.time() - t0:.0f} s)")
    return manifest


def verify_release(src, dst, plan, entry, spec, run_wbfm=True, run_inspector=True):
    log(f"{plan.name}: verifying byte identity outside the allowlist")
    with h5py.File(src, 'r') as fs:
        snap_src = snapshot(fs)
    with h5py.File(dst, 'r') as fd:
        snap_dst = snapshot(fd, to_src=plan.to_src)
    changed, violations = compare_snapshots(snap_src, snap_dst, plan)
    print_change_table(changed, plan)
    if violations:
        for key, old, new, _ in violations[:50]:
            print(f"  VIOLATION {key_str(key)}: {old} -> {new}")
        raise ReleaseError(f"{plan.name}: {len(violations)} entries outside the allowlist differ from the source")
    n_data = sum(1 for k in snap_src if k[0] == 'D')
    result = OrderedDict(byte_identity=dict(datasets_compared=n_data, entries_compared=len(snap_src),
                                            changed_entries=len(changed), violations=0))
    log(f"{plan.name}: {len(snap_src)} entries ({n_data} datasets) compared; {len(changed)} changed, all allowlisted")

    with h5py.File(dst, 'r') as f:
        checks = entry.get('checks', {})
        result['checks'] = OrderedDict(plan.checks)
        result['checks']['planned_values'] = check_planned_values(f, plan)  # the allowlisted paths hold the plan
        if checks.get('rates'):
            result['checks']['rates'] = check_rates(f, resolve_lab_rate(spec, entry['lab']))
        if 'centroids_in_voxel_grid' in checks:
            result['checks']['centroids_in_voxel_grid'] = check_centroids_in_grid(f, checks['centroids_in_voxel_grid'])
        if 'flavell_nrrd' in checks:
            result['checks']['zero_volumes'] = check_zero_volumes(f, checks['flavell_nrrd'])
        result['checks']['links'] = check_links_resolve(f)
        for s in plan.structure:
            if s['op'] == 'replace_segmentation':
                log(f"{plan.name}: comparing {s['path']} with {s['zarr']}")
                result['checks']['segmentation_equals_zarr'] = check_replaced_segmentation(f, s)
            elif s['op'] == 'filter_gt':
                result['checks']['filtered_gt'] = check_filtered_gt(f, s, plan.payload[s['id']])
        in_masks = check_clicks_in_masks(f, plan, on_copy=True)
        if in_masks is not None:
            result['checks']['clicks_in_masks'] = in_masks
        result['checks']['identifier'] = read_field(f, '/identifier', None)
        if result['checks']['identifier'] != plan.identifier:
            raise ReleaseError(f"identifier {result['checks']['identifier']!r} != planned {plan.identifier!r}")
        result['remaining_explicit_timestamps'] = remaining_timestamps(f)
    for k, v in result['checks'].items():
        log(f"{plan.name}: check {k}: {v}")
    if result['remaining_explicit_timestamps']:
        log(f"{plan.name}: series still with explicit timestamps: {result['remaining_explicit_timestamps']}")

    result['volume_index_readers'] = check_volume_index_readers(src, dst, plan.converted)
    log(f"{plan.name}: {result['volume_index_readers']}")

    log(f"{plan.name}: pynwb validation")
    err_src, err_dst = pynwb_validate(src), pynwb_validate(dst)
    new_errors = sorted(set(err_dst) - set(err_src))
    result['pynwb_validation'] = dict(errors_release=err_dst, errors_source=err_src, new_errors=new_errors)
    log(f"{plan.name}: pynwb validator: {len(err_dst)} errors in the release ({len(err_src)} in the source)")
    for e in err_dst[:10]:
        print(f"  pynwb: {e}")
    if new_errors:
        raise ReleaseError(f"{plan.name}: patching introduced pynwb validation errors: {new_errors}")

    if run_inspector:
        log(f"{plan.name}: nwbinspector (report only)")
        result['nwbinspector'] = run_nwbinspector(dst)
    if run_wbfm:
        log(f"{plan.name}: loading source and release with wbfm's NWB loader")
        gt_ops = [s for s in plan.structure if s['op'] == 'filter_gt']
        expected = None if not gt_ops else (plan.payload[gt_ops[0]['id']]['names'], plan.payload[gt_ops[0]['id']]['label'])
        result['wbfm_load'] = check_wbfm_load(src, dst, expected_ids=expected)
        log(f"{plan.name}: wbfm: {result['wbfm_load']}")
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_dir', required=True, help='Release directory (never a source directory)')
    p.add_argument('--spec', default=str(SPEC_PATH), help='Release spec YAML (default: next to this script)')
    p.add_argument('--only', nargs='+', default=None, help='Release only these spec names (default: all)')
    p.add_argument('--exclude', nargs='+', default=[], help='Skip these spec names')
    p.add_argument('--dry_run', action='store_true', help='Print the planned changes per file; write nothing')
    p.add_argument('--skip_copy_if_identical', action='store_true',
                   help='Reuse an unpatched copy (<release>.partial) that is byte-identical to the source')
    p.add_argument('--skip_wbfm_load', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--skip_nwbinspector', action='store_true', help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    spec = load_spec(args.spec)
    names = list(spec['files'])
    if args.only:
        unknown = sorted(set(args.only) - set(names))
        if unknown:
            raise ReleaseError(f"Unknown names {unknown}; the spec has {names}")
        names = [n for n in names if n in args.only]
    unknown = sorted(set(args.exclude) - set(spec['files']))
    if unknown:
        raise ReleaseError(f"Unknown names {unknown} in --exclude")
    names = [n for n in names if n not in args.exclude]
    check_out_dir(args.out_dir, spec)
    wbfm_file = require_fixed_wbfm()
    require_dependencies()
    log(f"wbfm: {wbfm_file}")
    check_unique_identifiers({n: expected_identifier(e) for n, e in spec['files'].items()})
    if not args.dry_run:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    results = OrderedDict()
    for name in names:
        results[name] = release_one(name, spec['files'][name], spec, args.out_dir, dry_run=args.dry_run,
                                    skip_copy_if_identical=args.skip_copy_if_identical,
                                    run_wbfm=not args.skip_wbfm_load, run_inspector=not args.skip_nwbinspector)
    if args.dry_run:
        log(f"Dry run: {len(names)} files planned, nothing written")
        return results
    manifest = rebuild_manifest(args.out_dir, args.spec)
    log(f"Manifest: {Path(args.out_dir) / MANIFEST_NAME} ({len(manifest['files'])} files, identifiers unique)")
    return results


if __name__ == '__main__':
    main()
