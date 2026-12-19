"""Viewer for the experiment 3 level model (training.py / test.py): every test scan of VerSe test (67, split.csv) and
RSNA2022 (87), side by side:

  ground truth | zero-shot TotalSegmentator | level model on the ground-truth vertebrae (test.py --mode gt) |
  [stage-1 vertebrae, unnamed (optional)] | level model on experiment 2's stage-1 vertebrae (test.py --mode stage1)

Nothing is predicted here (no GPU): it shows the level maps test.py saved
(<out>/<run>/predictions/<checkpoint>/<test set>/<mode>/<scan>.nii.gz), the saved zero-shot TotalSegmentator
predictions (training.py PATHS 'ts'), the stage-1 instances (<stage1>/<test set>/instances) and the scores of
evaluation/<run>/<checkpoint>/<test set>/<mode>/per_scan.csv + per_vertebra.csv (test.py's scoring: a ground-truth
vertebra is right when the vertebra holding most of it carries its level).

  uv run python vis.py                                # training.RUN (level_no_sacrum), best -> http://127.0.0.1:9097
  uv run python vis.py --run-name level_c1_l5         # no sacrum token, sacrum landmark features still read
  uv run python vis.py --run-name level               # the first run (with the sacrum token)
  uv run python vis.py --checkpoint final --port 9098
  uv run python vis.py -c                             # cluster paths (default: the Spark)

Filters: test set, anatomy (normal / L6 / T13 / 11T), result (fail filters: a scan fails when at least one of its
ground-truth vertebrae is wrong: level model with gt vertebrae, with stage-1 vertebrae, zero-shot TotalSegmentator,
any of them, or one right and the other wrong), sort by the number of wrong vertebrae.

Colours = levels (VerSe numbers), the same in every column: 12 colours cycled along the anatomical order (C1 .. C7,
T1 .. T12, T13, L1 .. L6, S1, sacrum), so neighbours always differ and a one-level shift shows as a colour shift. The
level name is written on each vertebra; in the prediction columns red = the ground-truth vertebra it mostly lies on
has another level ([GT x] = that level), grey = no ground-truth vertebra under it. Stage-1 pieces are numbered from
the top (own colours, no levels).
  2D: sagittal (top row) and coronal (bottom row) slice over the CT; 'project masks' shows the masks projected through
      the volume (sagittal: left-right, coronal: front-back) over a CT maximum-intensity projection instead (curved /
      scoliotic spines).
  3D: one surface per vertebra; clicking a level in the legend hides / shows it in all columns.
Volumes are cropped to the labelled region + MARGIN_MM (VerSe whole-body scans reach 1.4 G voxels at 0.7 mm); one scan
is kept in memory at a time.
"""
import argparse
import base64
import io
import os
import threading

import dash
import nibabel as nib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html
from PIL import Image
from plotly.subplots import make_subplots
from scipy import ndimage
from skimage import measure

import training as tr

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, 'evaluation')
PORT = 9097
SPACING = tr.SRC_SPACING                # mm, prepared volumes: axis 0 superior -> inferior, 1 anterior -> posterior,
                                        # 2 right -> left
CT_WINDOW = (-200.0, 1000.0)            # HU shown black .. white
MARGIN_MM = 30.0                        # kept around the labelled region
MESH_CACHE = 30                         # (test set, scan, column) surfaces kept in memory
MIN_MATCH = 0.1                         # a predicted vertebra lies on a ground-truth one if >= this share overlaps
MIN_TEXT_PX = 20                        # level names only on mask pieces of at least this many pixels

TEST_SETS = {'verse_test': ('verse', 'VerSe test'), 'rsna': ('rsna', 'RSNA2022')}
MODES = ('gt', 'stage1')
COLUMNS = [('gt', 'ground truth'), ('ts', 'zero-shot TotalSegmentator'), ('level_gt', 'level model · gt vertebrae'),
           ('pieces', 'stage-1 vertebrae (unnamed)'), ('level_stage1', 'level model · stage-1 vertebrae')]
COLUMN_NAME = dict(COLUMNS)
DEFAULT_COLUMNS = ['gt', 'ts', 'level_gt', 'level_stage1']
LEVEL_COLUMNS = ('ts', 'level_gt', 'level_stage1')     # compared with the ground truth
MODE_OF = {'level_gt': 'gt', 'level_stage1': 'stage1'}

# anatomical order of the VerSe numbers; colour = position in it, cycled
ORDER = list(range(1, 8)) + list(range(8, 20)) + [28] + list(range(20, 26)) + [26, 27]
PALETTE = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c',
           '#fabebe', '#008080', '#9a6324']


def hex_rgb(c):
    return [int(c[i:i + 2], 16) for i in (1, 3, 5)]


def level_colour(v):
    return PALETTE[ORDER.index(v) % len(PALETTE)] if v in ORDER else '#888888'


LEVEL_LUT = np.full((256, 3), 136, np.float32)
for _v in ORDER:
    LEVEL_LUT[_v] = hex_rgb(level_colour(_v))
PIECE_LUT = np.array([hex_rgb(PALETTE[(k - 1) % len(PALETTE)]) for k in range(256)], np.float32)
BG = '#181825'
RED, GREY, WHITE = '#ff6b81', '#a6adc8', '#ffffff'


def name(v):
    return tr.VERSE_NAME.get(int(v), str(int(v))) if v else 'missed'


def label_name(column, v):
    return f'piece {int(v)}' if column == 'pieces' else name(v)


# ----------------------------------------------------------------------------------------------- data
def load_ct(path, roi):
    """CT inside roi -> int16 HU, read in slabs along the last axis (as training.load_labels)."""
    img = nib.load(path, keep_file_open=True)
    shape = img.shape[:3]
    a0, a1, a2 = roi
    out = np.empty((a0.stop - a0.start, a1.stop - a1.start, a2.stop - a2.start), np.int16)
    step = max(1, int(tr.SLAB_BYTES // (shape[0] * shape[1] * 4)))
    for a in range(a2.start, a2.stop, step):
        b = min(a + step, a2.stop)
        c = np.asarray(img.dataobj[:, :, a:b])[a0, a1]
        out[:, :, a - a2.start:b - a2.start] = np.clip(np.rint(c), -32768, 32767)
    return out


class TestSet:
    """Scans, scores and (cropped) volumes of one test set; the volumes of one scan kept at a time."""

    def __init__(self, key, paths, run, checkpoint, split_rows):
        self.key = key
        self.dataset, self.title = TEST_SETS[key]
        self.paths = paths
        self.split_rows = split_rows
        p = paths[self.dataset]
        self.folders = {'ct': p['image'], 'gt': p['gt'], 'ts': p['ts'],
                        'pieces': os.path.join(paths['stage1'], key, 'instances')}
        pred = os.path.join(paths['out'], run, 'predictions', checkpoint, key)
        for c, m in MODE_OF.items():
            self.folders[c] = os.path.join(pred, m)
        self.scan_rows, self.vert_rows = {}, {}
        for m in MODES:
            d = os.path.join(EVAL_DIR, run, checkpoint, key, m)
            if os.path.exists(os.path.join(d, 'per_scan.csv')):
                self.scan_rows[m] = pd.read_csv(os.path.join(d, 'per_scan.csv'), dtype={'scan': str},
                                                keep_default_na=False).set_index('scan')
                self.vert_rows[m] = pd.read_csv(os.path.join(d, 'per_vertebra.csv'), dtype={'scan': str},
                                                keep_default_na=False)
        if not self.scan_rows:
            raise FileNotFoundError(f'no test.py results for {key} in {os.path.join(EVAL_DIR, run, checkpoint)}')
        first = self.scan_rows.get('gt', next(iter(self.scan_rows.values())))
        self.scans = list(first.index) + [s for m in self.scan_rows.values() for s in m.index if s not in first.index]
        self.scans = list(dict.fromkeys(self.scans))
        self.meta = {s: self._meta(s) for s in self.scans}
        self._vol, self._mesh, self._proj = {}, {}, {}
        self.match = {}
        self.lock = threading.RLock()          # the callbacks run in parallel threads: load a scan once

    def _meta(self, s):
        m = dict(anatomy='normal', fov='', reason='', moved='', n_gt=0)
        if self.key == 'verse_test' and s in self.split_rows:
            r = self.split_rows[s]
            m.update(anatomy=r['anatomy'], fov=r['fov'], reason=r.get('exp2_test_reason', ''), moved=r['moved'])
        for mode, df in self.scan_rows.items():
            if s not in df.index:
                continue
            r = df.loc[s]
            if mode == 'gt' or 'ts_wrong' not in m:
                m.update(n_gt=int(r['n_gt']), fov=m['fov'] or r['fov'], ts_wrong=int(r['n_gt']) - int(r['ts_right']),
                         ts_missed=sum(x == 'missed' for x in str(r['ts']).split()))
            m[f'{mode}_wrong'] = int(r['n_gt']) - int(r['right'])
            m[f'{mode}_missed'] = int(r['missed'])
            m[f'{mode}_tokens'] = int(r['n_tokens'])
        return m

    def fails(self, s):
        """{gt, stage1, ts: True (a wrong vertebra) / False / None (not tested)}."""
        m = self.meta[s]
        return {k: (m[f'{k}_wrong'] > 0 if f'{k}_wrong' in m else None) for k in ('gt', 'stage1', 'ts')}

    def path(self, column, s):
        return tr.find_volume(self.folders[column], s)

    def vertebra_table(self, s):
        """Rows (level, ts, ts right, gt-mode pred, right, stage1 pred, right) per ground-truth vertebra."""
        rows = {}
        for mode, df in self.vert_rows.items():
            for r in df[df['scan'] == s].itertuples():
                d = rows.setdefault(int(r.number), dict(level=r.level, ts=r.ts_pred, ts_right=int(r.ts_right)))
                d[mode] = r.pred
                d[f'{mode}_right'] = int(r.right)
                d[f'{mode}_p'] = r.p_true
        return [rows[k] for k in sorted(rows, key=lambda v: ORDER.index(v) if v in ORDER else 99)]

    # --- volumes
    def volumes(self, s):
        """{'ct': int16, column: uint8 label volume or None} cropped to the labelled region (+ 'roi', 'shape')."""
        with self.lock:
            if s not in self._vol:
                self._vol.clear()
                self._proj.clear()
                self._vol[s] = self._load(s)
            return self._vol[s]

    def _load(self, s):
        ct_path = self.path('ct', s)
        shape = nib.load(ct_path).shape[:3]
        full = {}
        for c, _ in COLUMNS:
            p = self.path(c, s)
            full[c] = tr.load_labels(p) if p else None
            if full[c] is not None and full[c].shape != tuple(shape):
                print(f'  {s}: {c} {full[c].shape} vs CT {shape}: not shown', flush=True)
                full[c] = None
        m = np.zeros(shape, bool)
        for v in full.values():
            if v is not None:
                m |= v > 0
        margin = int(round(MARGIN_MM / SPACING))
        roi = []
        for ax in range(3):
            nz = np.nonzero(m.any(axis=tuple(a for a in range(3) if a != ax)))[0]
            lo, hi = (nz[0], nz[-1] + 1) if len(nz) else (0, shape[ax])
            roi.append(slice(max(0, lo - margin), min(shape[ax], hi + margin)))
        roi = tuple(roi)
        del m
        vols = {c: None if v is None else np.ascontiguousarray(v[roi]) for c, v in full.items()}
        del full
        vols['ct'] = load_ct(ct_path, roi)
        vols['roi'], vols['shape'] = roi, shape
        self.match[s] = {c: self._match(vols[c], vols['gt']) for c in LEVEL_COLUMNS}
        return vols

    @staticmethod
    def _match(pred, gt):
        """{predicted label: ground-truth label it mostly lies on (0: none)}."""
        if pred is None or gt is None:
            return {}
        cnt = np.bincount(pred.ravel(), minlength=256)
        both = (pred > 0) & (gt > 0)
        pairs = np.bincount(pred[both].astype(np.int32) * 256 + gt[both], minlength=65536).reshape(256, 256)
        out = {}
        for lab in np.nonzero(cnt[1:])[0] + 1:
            row = pairs[lab]
            out[int(lab)] = int(row.argmax()) if row.max() >= MIN_MATCH * cnt[lab] else 0
        return out

    def projection(self, s, key, axis):
        """Label projection (max) or CT maximum-intensity projection along axis."""
        with self.lock:
            k = (s, key, axis)
            if k not in self._proj:
                v = self.volumes(s)[key]
                self._proj[k] = None if v is None else v.max(axis=axis)
            return self._proj[k]

    def meshes(self, s, column):
        """{label: (vertices in mm (axis 0, 1, 2), faces)} of one column."""
        key = (s, column)
        if key not in self._mesh:
            if len(self._mesh) >= MESH_CACHE:
                self._mesh.pop(next(iter(self._mesh)))
            vol = self.volumes(s)[column]
            out = {}
            if vol is not None:
                step = 2 if vol.size < 2e8 else 3
                for lab, box in enumerate(ndimage.find_objects(vol), 1):
                    if box is None:
                        continue
                    sub = np.pad(vol[box] == lab, 1).astype(np.uint8)
                    if sub.sum() < 50:
                        continue
                    v, f, _, _ = measure.marching_cubes(sub, 0.5, step_size=step)
                    out[lab] = ((v + np.array([b.start - 1 for b in box])) * SPACING, f)
            self._mesh[key] = out
        return self._mesh[key]

    def centre(self, s):
        """(coronal index on axis 1, sagittal index on axis 2) through the spine of the ground truth."""
        vols = self.volumes(s)
        vol = vols['gt'] if vols['gt'] is not None else vols['ct'] > 150
        if not vol.any():
            return vol.shape[1] // 2, vol.shape[2] // 2
        c = ndimage.center_of_mass(vol[::2, ::2, ::2] > 0)
        return int(round(c[1] * 2)), int(round(c[2] * 2))


def column_title(data, s, column):
    m = data.meta[s]
    t = f'<b>{COLUMN_NAME[column]}</b><br>'
    if column == 'gt':
        return t + f'{m["n_gt"]} vertebrae'
    if column == 'pieces':
        vol = data.volumes(s)['pieces']
        return t + ('not saved' if vol is None else f'{len(np.unique(vol)) - 1} pieces')
    k = 'ts' if column == 'ts' else MODE_OF[column]
    if f'{k}_wrong' not in m:
        return t + 'not tested'
    n, w = m['n_gt'], m[f'{k}_wrong']
    col = RED if w else '#a6e3a1'
    return t + f'<span style="color:{col}">{n - w}/{n} right</span> · {m[f"{k}_missed"]} missed'


# ----------------------------------------------------------------------------------------------- 2D
def render(ct2d, lab2d, lut, opacity, show_ct):
    """CT slice (rows = axis 0, superior at the top) + labels -> RGB uint8."""
    if show_ct:
        lo, hi = CT_WINDOW
        g = np.clip((ct2d.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255
        rgb = np.repeat(g[..., None], 3, 2)
        a = opacity
    else:
        rgb = np.empty(ct2d.shape + (3,), np.float32)
        rgb[:] = hex_rgb(BG)
        a = 1.0
    if lab2d is not None:
        m = lab2d > 0
        if m.any():
            rgb[m] = rgb[m] * (1 - a) + lut[lab2d[m]] * a
    return rgb.astype(np.uint8)


def png_uri(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def text_marks(data, s, column, lab2d):
    """[(x, y, text, colour)]: the label name at the centre of each mask piece of a 2D label image."""
    if lab2d is None:
        return []
    labs, cnt = np.unique(lab2d, return_counts=True)
    keep = [int(l) for l, n in zip(labs, cnt) if l and n >= MIN_TEXT_PX]
    if not keep:
        return []
    centres = ndimage.center_of_mass(lab2d > 0, lab2d, keep)
    match = data.match.get(s, {}).get(column, {})
    out = []
    for lab, (y, x) in zip(keep, centres):
        txt, col = label_name(column, lab), WHITE
        if column in LEVEL_COLUMNS:
            g = match.get(lab, 0)
            if not g:
                col = GREY
            elif g != lab:
                txt, col = f'{txt} [GT {name(g)}]', RED
        out.append((x, y, txt, col))
    return out


def figure_2d(data, s, columns, cor_idx, sag_idx, opacity, show_ct, project, show_text):
    vols = data.volumes(s)
    ct = vols['ct']
    cor_idx = int(np.clip(cor_idx or 0, 0, ct.shape[1] - 1))
    sag_idx = int(np.clip(sag_idx or 0, 0, ct.shape[2] - 1))
    n = len(columns)
    fig = make_subplots(rows=2, cols=n, horizontal_spacing=0.008, vertical_spacing=0.03,
                        subplot_titles=[column_title(data, s, c) for c in columns] + [''] * n)
    views = []                                  # (row, CT 2D, axis)
    if project:
        views = [(1, data.projection(s, 'ct', 2), 2), (2, data.projection(s, 'ct', 1), 1)]
    else:
        views = [(1, ct[:, :, sag_idx], 2), (2, ct[:, cor_idx, :], 1)]
    for col, c in enumerate(columns, 1):
        vol = vols[c]
        lut = PIECE_LUT if c == 'pieces' else LEVEL_LUT
        for row, c2d, axis in views:
            if vol is None:
                l2d = None
            elif project:
                l2d = data.projection(s, c, axis)
            else:
                l2d = vol[:, :, sag_idx] if axis == 2 else vol[:, cor_idx, :]
            fig.add_trace(go.Image(source=png_uri(render(c2d, l2d, lut, opacity, show_ct)), hoverinfo='skip'),
                          row=row, col=col)
            idx = (row - 1) * n + col
            ax = '' if idx == 1 else str(idx)
            if show_text:
                for x, y, txt, colour in text_marks(data, s, c, l2d):
                    fig.add_annotation(x=x, y=y, xref=f'x{ax}', yref=f'y{ax}', text=txt, showarrow=False,
                                       font=dict(color=colour, size=10), bgcolor='rgba(0,0,0,0.55)', borderpad=1)
            if vol is None and row == 1:
                fig.add_annotation(text='not saved', showarrow=False, font=dict(color=RED),
                                   xref=f'x{ax} domain', yref=f'y{ax} domain', x=0.5, y=0.5)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(title_text='sagittal' + (' (projection)' if project else ''), row=1, col=1)
    fig.update_yaxes(title_text='coronal' + (' (projection)' if project else ''), row=2, col=1)
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color='#cdd6f4', size=12),
                      margin=dict(l=30, r=5, t=60, b=5), uirevision=f'{data.key}-{s}-{project}')
    return fig


# ----------------------------------------------------------------------------------------------- 3D
def figure_3d(data, s, columns, opacity):
    n = len(columns)
    fig = make_subplots(rows=1, cols=n, specs=[[{'type': 'scene'}] * n], horizontal_spacing=0.005,
                        subplot_titles=[column_title(data, s, c) for c in columns])
    shown = set()
    for col, c in enumerate(columns, 1):
        match = data.match.get(s, {}).get(c, {})
        for lab, (v, f) in sorted(data.meshes(s, c).items()):
            nm = label_name(c, lab)
            colour = PALETTE[(lab - 1) % len(PALETTE)] if c == 'pieces' else level_colour(lab)
            hover = nm
            if c in LEVEL_COLUMNS and match.get(lab) and match[lab] != lab:
                hover = f'{nm} (ground truth {name(match[lab])})'
            fig.add_trace(go.Mesh3d(
                x=v[:, 1], y=v[:, 2], z=-v[:, 0], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=colour, opacity=opacity,
                name=nm, legendgroup=nm, showlegend=nm not in shown, hovertext=hover, hoverinfo='text',
                lighting=dict(ambient=0.45, diffuse=0.85, specular=0.35, roughness=0.4, fresnel=0.25),
                lightposition=dict(x=100, y=200, z=300)), row=1, col=col)
            shown.add(nm)
    axis = dict(showgrid=False, zeroline=False, showticklabels=False, title='', backgroundcolor=BG, visible=False)
    scene = dict(bgcolor=BG, xaxis=axis, yaxis=axis, zaxis=axis, aspectmode='data',
                 camera=dict(eye=dict(x=0.2, y=-2.0, z=0.3), up=dict(x=0, y=0, z=1)))
    fig.update_layout(**{f'scene{i if i > 1 else ""}': scene for i in range(1, n + 1)})
    fig.update_annotations(font_size=12)
    fig.update_layout(paper_bgcolor=BG, font=dict(color='#cdd6f4'), margin=dict(l=0, r=0, t=60, b=0),
                      legend=dict(title='level', bgcolor='#1e1e2e', bordercolor='#313244', borderwidth=1,
                                  font=dict(size=12)),
                      uirevision=f'{data.key}-{s}')
    return fig


# ----------------------------------------------------------------------------------------------- app
PANEL = dict(width='330px', minWidth='330px', background='#1e1e2e', padding='18px', display='flex',
             flexDirection='column', gap='9px', overflowY='auto')
LBL = dict(color='#cdd6f4', fontSize='13px', fontFamily='monospace')
HEAD = dict(color='#89b4fa', fontSize='11px', fontWeight='bold', letterSpacing='1px', textTransform='uppercase',
            margin='0')
NAV_BTN = dict(background='#313244', color='#cdd6f4', border='none', borderRadius='6px', padding='6px 10px',
               cursor='pointer', fontSize='14px')
RADIO = dict(inputStyle=dict(marginRight='6px', accentColor='#89b4fa'),
             labelStyle=dict(**LBL, display='flex', alignItems='center', marginBottom='4px'))
# result filters: f = fails(scan) {gt, stage1, ts}: True = at least one ground-truth vertebra wrong
RESULTS = [
    ('all', 'all scans', lambda f: True),
    ('any', 'fails: any of the three', lambda f: bool(f['gt'] or f['stage1'] or f['ts'])),
    ('gt', 'fails: level model, gt vertebrae', lambda f: bool(f['gt'])),
    ('stage1', 'fails: level model, stage-1 vertebrae', lambda f: bool(f['stage1'])),
    ('model', 'fails: level model, gt or stage-1', lambda f: bool(f['gt'] or f['stage1'])),
    ('ts', 'fails: zero-shot TotalSegmentator', lambda f: bool(f['ts'])),
    ('gt_not_ts', 'level model (gt) fails, zero-shot right', lambda f: f['gt'] is True and f['ts'] is False),
    ('ts_not_gt', 'zero-shot fails, level model (gt) right', lambda f: f['ts'] is True and f['gt'] is False),
    ('stage1_not_gt', 'stage-1 fails, gt vertebrae right', lambda f: f['stage1'] is True and f['gt'] is False),
    ('ok', 'all three right', lambda f: not (f['gt'] or f['stage1'] or f['ts'])),
]
RESULT_FN = {k: fn for k, _, fn in RESULTS}
SORTS = [('eval', 'evaluation order'), ('gt', 'level model (gt) wrong vertebrae, most first'),
         ('stage1', 'level model (stage-1) wrong vertebrae, most first'),
         ('ts', 'zero-shot wrong vertebrae, most first'),
         ('gain', 'zero-shot − level model (gt) errors, largest first')]


def hd(txt):
    return html.P(txt, style=HEAD)


def hr():
    return html.Hr(style=dict(borderColor='#313244', margin='2px 0'))


def anatomies(data):
    return sorted({m['anatomy'] for m in data.meta.values()},
                  key=lambda a: (('normal', 'L6', 'T13', '11T', 'L6+11T') + (a,)).index(a))


def filtered(data, anatomy, result):
    return [s for s in data.scans if (anatomy == 'all' or data.meta[s]['anatomy'] == anatomy)
            and RESULT_FN[result](data.fails(s))]


def anatomy_options(data):
    opts = [{'label': f'all ({len(data.scans)})', 'value': 'all'}]
    for a in anatomies(data):
        opts.append({'label': f'{a} ({sum(m["anatomy"] == a for m in data.meta.values())})', 'value': a})
    return opts


def result_options(data, anatomy):
    return [{'label': f'{t} ({len(filtered(data, anatomy, k))})', 'value': k} for k, t, _ in RESULTS]


def wrong_str(m, k):
    return f'{m["n_gt"] - m[f"{k}_wrong"]}/{m["n_gt"]}' if f'{k}_wrong' in m else '-'


def scan_options(data, anatomy, result, sort):
    keep = filtered(data, anatomy, result)
    g = lambda s, k: data.meta[s].get(f'{k}_wrong', -1)              # noqa: E731
    if sort in ('gt', 'stage1', 'ts'):
        keep = sorted(keep, key=lambda s: -g(s, sort))
    elif sort == 'gain':
        keep = sorted(keep, key=lambda s: -(g(s, 'ts') - g(s, 'gt')))
    opts = []
    for i, s in enumerate(keep, 1):
        m = data.meta[s]
        short = s if len(s) < 22 else '…' + s[-12:]
        mark = ' ✗' if any(data.fails(s).values()) else ''
        opts.append({'label': f'[{i}/{len(keep)}] {short}{mark} · gt {wrong_str(m, "gt")} · '
                              f's1 {wrong_str(m, "stage1")} · ts {wrong_str(m, "ts")}', 'value': s})
    return opts


def scan_info(data, s):
    m = data.meta[s]
    vols = data.volumes(s)
    roi = vols['roi']
    lines = [html.Div(f'{data.title} · {s}', style=dict(color='#cba6f7'))]
    if data.key == 'verse_test':
        lines.append(html.Div(f'anatomy {m["anatomy"]} · FOV {m["fov"]} · {m["reason"] or "-"}'
                              + (' · moved' if str(m['moved']) == '1' else '')))
    else:
        lines.append(html.Div(f'FOV {m["fov"]}'))
    lines.append(html.Div(f'crop {"×".join(str(r.stop - r.start) for r in roi)} of '
                          f'{"×".join(str(x) for x in vols["shape"])} voxels', style=dict(color='#6c7086')))
    cell = dict(padding='1px 6px', textAlign='left')
    head = html.Tr([html.Th(t, style={**cell, 'color': '#89b4fa'}) for t in ('GT', 'TS', 'lvl gt', 'lvl s1')])
    body = []
    for r in data.vertebra_table(s):
        tds = [html.Td(r['level'], style=cell)]
        for k, rk in (('ts', 'ts_right'), ('gt', 'gt_right'), ('stage1', 'stage1_right')):
            if k not in r:
                tds.append(html.Td('-', style=cell))
                continue
            col = '#a6e3a1' if r[rk] else (GREY if r[k] == 'missed' else RED)
            tip = f'P(true level) {r.get(f"{k}_p", "")}' if k != 'ts' else ''
            tds.append(html.Td(r[k], title=tip, style={**cell, 'color': col}))
        body.append(html.Tr(tds))
    lines.append(html.Table([head] + body, style=dict(borderCollapse='collapse', marginTop='4px', fontSize='12px')))
    for k, t in (('gt', 'gt vertebrae'), ('stage1', 'stage-1 vertebrae')):
        if f'{k}_tokens' in m:
            lines.append(html.Div(f'{t}: {m[f"{k}_tokens"]} vertebrae in the input', style=dict(color='#6c7086')))
    return lines


def create_app(sets):
    first_key = next(iter(sets))
    first = sets[first_key]
    app = dash.Dash(__name__, title='Experiment 3 · levels')
    chips = [html.Div(name(v), style=dict(background=level_colour(v), color='#111', fontSize='11px', fontWeight='bold',
                                          borderRadius='3px', padding='1px 4px', fontFamily='monospace'))
             for v in ORDER]
    opts = scan_options(first, 'all', 'all', 'eval')
    app.layout = html.Div(style=dict(display='flex', height='100vh', background=BG, fontFamily='sans-serif'), children=[
        html.Div(style=PANEL, children=[
            html.H1('Level model viewer', style=dict(color='#cba6f7', fontSize='16px', fontWeight='bold',
                                                      margin='0 0 2px 0')),
            hd('TEST SET'),
            dcc.RadioItems(id='testset', value=first_key, **RADIO, options=[
                {'label': f'  {d.title} ({len(d.scans)} scans)', 'value': k} for k, d in sets.items()]),
            hd('ANATOMY'),
            dcc.Dropdown(id='anatomy', value='all', clearable=False, style=dict(fontSize='12px'),
                         options=anatomy_options(first)),
            hd('RESULT (fail = a wrong vertebra)'),
            dcc.Dropdown(id='result', value='all', clearable=False, style=dict(fontSize='12px'), optionHeight=36,
                         options=result_options(first, 'all')),
            hd('SORT'),
            dcc.Dropdown(id='sort', value='eval', clearable=False, style=dict(fontSize='12px'), optionHeight=36,
                         options=[{'label': t, 'value': k} for k, t in SORTS]),
            html.Div(style=dict(display='flex', gap='6px', alignItems='center'), children=[
                html.Button('<', id='prev', n_clicks=0, style=NAV_BTN),
                dcc.Dropdown(id='scan', options=opts, value=opts[0]['value'] if opts else None, clearable=False,
                             optionHeight=44, style=dict(flex=1, fontSize='12px')),
                html.Button('>', id='next', n_clicks=0, style=NAV_BTN)]),
            html.Div('right vertebrae: gt = level model on gt vertebrae, s1 = on stage-1 vertebrae, ts = zero-shot; '
                     '✗ = something fails', style={**LBL, 'color': '#6c7086', 'fontSize': '11px'}),
            html.Div(id='scan-info', style={**LBL, 'fontSize': '12px', 'lineHeight': '1.5'}),
            hr(),
            hd('COLUMNS'),
            dcc.Checklist(id='columns', value=DEFAULT_COLUMNS, **RADIO,
                          options=[{'label': f'  {t}', 'value': c} for c, t in COLUMNS]),
            hd('VIEW'),
            dcc.RadioItems(id='mode', value='2d', **RADIO, options=[{'label': '  2D slices', 'value': '2d'},
                                                                   {'label': '  3D surfaces', 'value': '3d'}]),
            html.Div(id='slice-panel', children=[
                dcc.Checklist(id='options', value=['ct', 'text'], **RADIO, options=[
                    {'label': '  CT underneath', 'value': 'ct'},
                    {'label': '  level names on the masks', 'value': 'text'},
                    {'label': '  project masks (no slice)', 'value': 'project'}]),
                hd('SAGITTAL SLICE (left-right)'),
                dcc.Slider(id='sag', min=0, max=1, step=1, value=0, updatemode='drag', marks=None,
                           tooltip={'placement': 'bottom'}),
                hd('CORONAL SLICE (front-back)'),
                dcc.Slider(id='cor', min=0, max=1, step=1, value=0, updatemode='drag', marks=None,
                           tooltip={'placement': 'bottom'})]),
            hd('MASK OPACITY'),
            dcc.Slider(id='opacity', min=0.1, max=1.0, step=0.05, value=0.55, updatemode='mouseup',
                       marks={0.1: '10%', 0.5: '50%', 1.0: '100%'}),
            hr(),
            hd('LEVEL COLOURS'),
            html.Div(chips, style=dict(display='flex', flexWrap='wrap', gap='3px')),
            html.Div('names: red = wrong level ([GT x] = true level), grey = no ground-truth vertebra under it',
                     style={**LBL, 'color': '#6c7086', 'fontSize': '11px'}),
            dcc.Loading(type='circle', color='#89b4fa', children=html.Div(id='loading-target')),
        ]),
        html.Div(style=dict(flex=1, display='flex', flexDirection='column'), children=[
            dcc.Loading(type='default', color='#89b4fa', parent_style=dict(flex=1, height='100%'), children=[
                dcc.Graph(id='viewer', style=dict(height='100vh'), config=dict(scrollZoom=True))])]),
    ])

    @app.callback(Output('anatomy', 'options'), Output('anatomy', 'value'), Input('testset', 'value'),
                  State('anatomy', 'value'))
    def on_testset(testset, anatomy):
        opts = anatomy_options(sets[testset])
        return opts, anatomy if anatomy in [o['value'] for o in opts] else 'all'

    @app.callback(Output('result', 'options'), Input('testset', 'value'), Input('anatomy', 'value'))
    def on_anatomy(testset, anatomy):
        return result_options(sets[testset], anatomy)

    @app.callback(Output('scan', 'options'), Output('scan', 'value'),
                  Input('testset', 'value'), Input('anatomy', 'value'), Input('result', 'value'),
                  Input('sort', 'value'), Input('prev', 'n_clicks'), Input('next', 'n_clicks'), State('scan', 'value'))
    def choose(testset, anatomy, result, sort, _p, _n, current):
        options = scan_options(sets[testset], anatomy, result, sort)
        values = [o['value'] for o in options]
        if not values:
            return options, None
        if current not in values:
            return options, values[0]
        i = values.index(current)
        if dash.ctx.triggered_id == 'prev':
            i = (i - 1) % len(values)
        elif dash.ctx.triggered_id == 'next':
            i = (i + 1) % len(values)
        return options, values[i]

    @app.callback(Output('slice-panel', 'style'), Input('mode', 'value'))
    def panels(mode):
        return dict(display='block' if mode == '2d' else 'none')

    @app.callback(Output('sag', 'max'), Output('sag', 'value'), Output('cor', 'max'), Output('cor', 'value'),
                  Output('scan-info', 'children'), Input('scan', 'value'), State('testset', 'value'))
    def on_scan(s, testset):
        data = sets[testset]
        if not s or s not in data.meta:
            return 1, 0, 1, 0, ''
        shape = data.volumes(s)['ct'].shape
        cor, sag = data.centre(s)
        return shape[2] - 1, sag, shape[1] - 1, cor, scan_info(data, s)

    @app.callback(Output('viewer', 'figure'), Output('loading-target', 'children'),
                  Input('scan', 'value'), Input('mode', 'value'), Input('sag', 'value'), Input('cor', 'value'),
                  Input('opacity', 'value'), Input('options', 'value'), Input('columns', 'value'),
                  State('testset', 'value'))
    def draw(s, mode, sag, cor, opacity, options, columns, testset):
        data = sets[testset]
        if not s or s not in data.meta:            # test set switched, scan list not updated yet
            return (go.Figure() if not s else dash.no_update), ''
        columns = [c for c, _ in COLUMNS if c in (columns or [])] or ['gt']
        if mode == '3d':
            return figure_3d(data, s, columns, opacity), ''
        options = options or []
        return figure_2d(data, s, columns, cor, sag, opacity, 'ct' in options, 'project' in options,
                         'text' in options), ''

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-c', '--cluster', action='store_true', help='cluster paths (default: the Spark)')
    p.add_argument('--run-name', default=tr.RUN, help=f'run folder (default {tr.RUN})')
    p.add_argument('--checkpoint', default='best', choices=('best', 'final', 'latest'))
    p.add_argument('--port', type=int, default=PORT)
    args = p.parse_args()
    paths = tr.PATHS['cluster' if args.cluster else 'spark']
    _, rows = tr.read_split()
    sets = {}
    for key in TEST_SETS:
        try:
            sets[key] = TestSet(key, paths, args.run_name, args.checkpoint, rows)
        except FileNotFoundError as e:
            print(f'skipped: {e}', flush=True)
    if not sets:
        p.error(f'no test.py results in {os.path.join(EVAL_DIR, args.run_name, args.checkpoint)} '
                f'(run test.py -s --run-name {args.run_name} first)')
    for d in sets.values():
        saved = {c: sum(d.path(c, s) is not None for s in d.scans) for c in ('ts', 'level_gt', 'level_stage1',
                                                                           'pieces')}
        n_fail = sum(any(d.fails(s).values()) for s in d.scans)
        print(f'{d.title}: {len(d.scans)} scans ({n_fail} with a failure); volumes saved: '
              + ', '.join(f'{c} {n}' for c, n in saved.items()), flush=True)
    print(f'Ready -> http://127.0.0.1:{args.port}', flush=True)
    create_app(sets).run(debug=False, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
