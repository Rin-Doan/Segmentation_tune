"""Viewer of the vertebra pipeline (stage1.py + stage2.py): every VerSe test scan (113: the official VerSe 2019 + 2020
test sets) and every RSNA2022 study (87, external test set), five columns side by side:

  components | four_colour input | four_colour output | level model | TotalSegmentator      [+ ground truth, optional]

  components          stage 1's components decoder on the CT: body / arch / spinous (<stage1>/<set>/components)
  four_colour input   that mask without the bone under TotalSegmentator's C1 / C2 / S1 / sacrum, as stage1.py step 1
                      builds it (the levels of stage 1's run.json 'mask_levels' that TS found with >= MIN_INST_ML); the
                      removed bone is grey, named with the TS level that removed it
  four_colour output  stage 1's vertebrae (<stage1>/<set>/instances): four_colour's colours turned into vertebrae
                      (numbered from the top) + TS's C1 / C2 / S1 + sacrum as their own vertebrae (marked TS). The four
                      colours themselves are not saved. Each vertebra is named with the ground-truth vertebrae it holds
                      >= SHARE of: red = two or more (merged), orange = one of them is spread over several vertebrae
                      (split), grey = none
  level model         stage 2's level map (<stage2>/levels/<level run>/<checkpoint>/<set>): the level the level model gave
                      each stage-2 vertebra (the sacrum is not labelled)
  TotalSegmentator    stage 1's TS decoder (zero-shot TotalSegmentator, Dataset292) in VerSe numbers
                      (<stage1>/<set>/totalsegmentator): the TotalSegmentator row of the pipeline summaries
  ground truth        (optional) the levels of the ground truth

Nothing is predicted here (no GPU): it reads the saved masks and the scores of evaluation/pipeline (stage1/<set>,
stage2/<level run>/<checkpoint>/<set>) and of experiment3/level/evaluation/<level run>/<checkpoint>/<set>/gt (the level
model on the ground-truth vertebrae).

  uv run python vis.py                          # level run level_no_sacrum_official, best -> http://127.0.0.1:9099
  uv run python vis.py --port 9100
  uv run python vis.py -c                       # cluster paths (default: the Spark)

Filters: test set, anatomy (normal / L6 / T13 / 11T), result (pipeline wrong = at least one ground-truth vertebra with
the wrong level or missed; TotalSegmentator wrong; one right and the other wrong; stage-1 cause = pipeline wrong while
the level model names the ground-truth vertebrae right; four_colour output not all clean), sort by errors.

Level colours (level model, TotalSegmentator, ground truth): 12 colours cycled along the anatomical order (C1 .. C7,
T1 .. T12, T13, L1 .. L6, S1, sacrum), so neighbours always differ and a one-level shift shows as a colour shift. The
level is written on each vertebra: red = the ground-truth vertebra it mostly lies on has another level ([GT x] = that
level), grey = no ground-truth vertebra under it.
  2D: sagittal (top row) and coronal (bottom row) slice over the CT; 'project masks' shows the masks projected through
      the volume over a CT maximum-intensity projection instead (curved / scoliotic spines).
  3D: one surface per label; clicking a name in the legend hides / shows it in all columns.
Volumes are cropped to the labelled region + MARGIN_MM; one scan is kept in memory at a time.
"""
import argparse
import base64
import io
import json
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

import stage2 as s2         # stage 1 / stage 2 folders and experiment 3's level code (paths, level names, label reading)

s1, ltr = s2.s1, s2.ltr

PORT = 9099
DEFAULT_LEVEL_RUN = 'level_no_sacrum_official'
SPACING = s1.SRC_SPACING                # mm; volumes: axis 0 superior -> inferior, 1 anterior -> posterior, 2 R -> L
CT_WINDOW = (-200.0, 1000.0)            # HU shown black .. white
MARGIN_MM = 30.0                        # kept around the labelled region
MESH_CACHE = 30                         # (scan, column) surfaces kept in memory
MIN_MATCH = 0.1                         # a level-map vertebra lies on a ground-truth one if >= this share overlaps
MIN_TEXT_PX = 20                        # names only on mask pieces of at least this many pixels
SHARE = 0.2                             # a stage-1 vertebra holds a ground-truth vertebra: >= this share of it (the
                                        # split / merged threshold of stage1.py's scores)
TEST_SETS = ('verse_test', 'rsna')

COLUMNS = [('components', 'components (stage 1)'), ('fc_input', 'four_colour input'),
           ('instances', 'four_colour output · vertebrae'), ('levels', 'level model (stage 2)'),
           ('ts', 'TotalSegmentator'), ('gt', 'ground truth')]
COLUMN_NAME = dict(COLUMNS)
DEFAULT_COLUMNS = ['components', 'fc_input', 'instances', 'levels', 'ts']
FILE_COLUMNS = ('gt', 'components', 'instances', 'ts', 'levels')      # read from disk; fc_input is built
LEVEL_COLUMNS = ('levels', 'ts')        # compared with the ground truth
PART_COLUMNS = ('components', 'fc_input')
MASKED = 4                              # fc_input: bone removed under TS's C1 / C2 / S1 / sacrum

# anatomical order of the VerSe numbers; colour = position in it, cycled
ORDER = list(range(1, 8)) + list(range(8, 20)) + [28] + list(range(20, 26)) + [26, 27]
PALETTE = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c',
           '#fabebe', '#008080', '#9a6324']
PART_NAME = {1: 'body', 2: 'arch', 3: 'spinous', MASKED: 'masked (TS)'}
PART_COLOUR = {1: '#4f8ef7', 2: '#f5a742', 3: '#55d17a', MASKED: '#7f849c'}
BG = '#181825'
RED, ORANGE, GREY, WHITE, GREEN = '#ff6b81', '#fab387', '#a6adc8', '#ffffff', '#a6e3a1'


def hex_rgb(c):
    return [int(c[i:i + 2], 16) for i in (1, 3, 5)]


def level_colour(v):
    return PALETTE[ORDER.index(v) % len(PALETTE)] if v in ORDER else '#888888'


def piece_colour(k):
    return PALETTE[(k - 1) % len(PALETTE)]


LEVEL_LUT = np.full((256, 3), 136, np.float32)
for _v in ORDER:
    LEVEL_LUT[_v] = hex_rgb(level_colour(_v))
PIECE_LUT = np.array([hex_rgb(piece_colour(k)) for k in range(256)], np.float32)
PART_LUT = np.full((256, 3), 136, np.float32)
for _k, _c in PART_COLOUR.items():
    PART_LUT[_k] = hex_rgb(_c)
LUT = {'components': PART_LUT, 'fc_input': PART_LUT, 'instances': PIECE_LUT}


def name(v):
    return ltr.VERSE_NAME.get(int(v), str(int(v))) if v else 'missed'


def truthy(x):
    return str(x).strip() in ('True', 'true', '1', '1.0')


def level_key(n):
    """Sort key of a level name (C1 .. sacrum)."""
    inv = {name(v): v for v in ORDER}
    return ORDER.index(inv[n]) if n in inv else 99


# ----------------------------------------------------------------------------------------------- data
def load_ct(path, roi):
    """CT inside roi -> int16 HU, read in slabs along the last axis."""
    img = nib.load(path, keep_file_open=True)
    shape = img.shape[:3]
    a0, a1, a2 = roi
    out = np.empty((a0.stop - a0.start, a1.stop - a1.start, a2.stop - a2.start), np.int16)
    step = max(1, int(ltr.SLAB_BYTES // (shape[0] * shape[1] * 4)))
    for a in range(a2.start, a2.stop, step):
        b = min(a + step, a2.stop)
        c = np.asarray(img.dataobj[:, :, a:b])[a0, a1]
        out[:, :, a - a2.start:b - a2.start] = np.clip(np.rint(c), -32768, 32767)
    return out


def bbox(vol):
    """(lo, hi) per axis of the labelled voxels, or None."""
    out = []
    for ax in range(3):
        nz = np.nonzero(vol.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        if not len(nz):
            return None
        out.append((int(nz[0]), int(nz[-1]) + 1))
    return out


def read_csv(path, index=True):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, dtype={'scan': str}, keep_default_na=False)
    return df.set_index('scan', drop=False) if index else df


class TestSet:
    """Scans, scores and (cropped) volumes of one test set; the volumes of one scan kept at a time."""

    def __init__(self, key, where, level_run, checkpoint):
        self.key = key
        self.dataset, self.title = s1.DATASET[key], s1.TITLE[key]
        p = ltr.PATHS[where][self.dataset]
        st1 = os.path.join(s1.OUT[where], key)
        self.folders = {'ct': p['image'], 'gt': p['gt'],
                        'components': os.path.join(st1, 'components'), 'instances': os.path.join(st1, 'instances'),
                        'ts': os.path.join(st1, 'totalsegmentator'),
                        'levels': os.path.join(s2.OUT[where], 'levels', level_run, checkpoint, key)}
        e1 = os.path.join(s1.EVAL_DIR, key)
        e2 = os.path.join(s2.EVAL_DIR, 'stage2', level_run, checkpoint, key)
        eg = os.path.join(s1.EXP3, 'evaluation', level_run, checkpoint, key, 'gt')
        self.st1, self.st2, self.gtm = (read_csv(os.path.join(d, 'per_scan.csv')) for d in (e1, e2, eg))
        self.v1 = read_csv(os.path.join(e1, 'per_vertebra.csv'), index=False)
        self.v2 = read_csv(os.path.join(e2, 'per_vertebra.csv'), index=False)
        if self.st2 is None or self.st1 is None:
            raise FileNotFoundError(f'{key}: no stage 1 / stage 2 results ({e1}, {e2})')
        with open(os.path.join(e1, 'run.json')) as f:
            run = json.load(f)
        by_name = {v: k for k, v in s1.LEVEL_NAMES.items()}
        self.mask_levels = [by_name[n] for n in run.get('mask_levels', [])]
        self.min_vox = s1.fc_tr.min_vox(SPACING)
        self.scans = list(self.st2.index) + [s for s in self.st1.index if s not in self.st2.index]
        self.meta = {s: self._meta(s) for s in self.scans}
        self._vol, self._mesh, self._proj = {}, {}, {}
        self.match, self.inst_text = {}, {}
        self.lock = threading.RLock()          # the callbacks run in parallel threads: load a scan once

    def _meta(self, s):
        m = dict(anatomy='normal', fov='', reason='', n_gt=0, ts_ids={})
        if s in self.st2.index:
            r = self.st2.loc[s]
            m.update(anatomy=r['anatomy'] or 'normal', fov=r['fov'], reason=r['reason'], n_gt=int(r['n_gt']),
                     pipe_wrong=int(r['n_gt']) - int(r['right']), pipe_missed=int(r['missed']),
                     ts_wrong=int(r['n_gt']) - int(r['ts_right']),
                     ts_missed=sum(x == 'missed' for x in str(r['ts']).split()), n_tokens=int(r['n_tokens']))
        if self.gtm is not None and s in self.gtm.index:
            r = self.gtm.loc[s]
            m['gt_wrong'] = int(r['n_gt']) - int(r['right'])
        if s in self.st1.index:
            r = self.st1.loc[s]
            m.update(n_pred=int(r['n_pred']) if str(r['n_pred']) else 0, all_clean=truthy(r['all_clean']),
                     steps_bad=r['steps_bad'], masked_ml=float(r['masked_bone_ml'] or 0),
                     comp_dice={k: r[f'comp_dice_{k}'] for k in ('body', 'arch', 'spinous', 'mean')},
                     fov=m['fov'] or r['fov'])
            ids = {}
            for tok in str(r['ts_instances']).split():
                lv, _, i = tok.partition('=')
                ids.setdefault(int(i), []).append(lv)
            m['ts_ids'] = {i: '+'.join(v) for i, v in ids.items()}
        if self.v1 is not None:
            v = self.v1[(self.v1['scan'] == s) & self.v1['kept'].map(truthy)]
            m.update(kept=len(v), clean=int(v['clean'].map(truthy).sum()), split=int(v['split'].map(truthy).sum()),
                     merged=int(v['merged'].map(truthy).sum()))
        return m

    def fails(self, s):
        """{pipeline, ts, gt (level model on gt vertebrae), stage1 (not all clean): True / False / None (no result)}."""
        m = self.meta[s]
        out = {k: (m[f'{k}_wrong'] > 0 if f'{k}_wrong' in m else None) for k in ('pipe', 'ts', 'gt')}
        out['stage1'] = (not m['all_clean']) if 'all_clean' in m else None
        return out

    def path(self, column, s):
        return ltr.find_volume(self.folders[column], s)

    def vertebra_table(self, s):
        """Rows per ground-truth vertebra: level, stage 1 (clean / split / merged), pipeline level, TS level."""
        rows = []
        st1 = {}
        if self.v1 is not None:
            for r in self.v1[self.v1['scan'] == s].itertuples():
                if truthy(r.kept):
                    st1[r.name] = ('clean' if truthy(r.clean) else 'merged' if truthy(r.merged) else
                                   'split' if truthy(r.split) else 'unclean')
                else:
                    st1[r.name] = 'not kept'
        if self.v2 is not None:
            for r in self.v2[self.v2['scan'] == s].itertuples():
                rows.append(dict(level=r.level, stage1=st1.get(r.level, '-'), pred=r.pred, right=int(r.right),
                                 ts=r.ts_pred, ts_right=int(r.ts_right), p=r.p_true))
        return sorted(rows, key=lambda d: level_key(d['level']))

    # --- volumes
    def volumes(self, s):
        """{column: uint8 label volume or None, 'ct': int16, 'fc_text', 'roi', 'shape'}, cropped to the labelled
        region."""
        with self.lock:
            if s not in self._vol:
                self._vol.clear()
                self._proj.clear()
                self._vol[s] = self._load(s)
            return self._vol[s]

    def _load(self, s):
        ct_path = self.path('ct', s)
        shape = tuple(nib.load(ct_path).shape[:3])
        parts = {}          # column: None (not saved), () (nothing labelled) or (labelled box, its voxels): one full
        for c in FILE_COLUMNS:                  # volume in memory at a time
            p = self.path(c, s)
            if p is None:
                parts[c] = None
                continue
            v = ltr.load_labels(p)
            if v.shape != shape:
                print(f'  {s}: {c} {v.shape} vs CT {shape}: not shown', flush=True)
                parts[c] = None
                continue
            b = bbox(v > 0)
            parts[c] = () if b is None else (b, np.ascontiguousarray(v[tuple(slice(lo, hi) for lo, hi in b)]))
            del v
        boxes = [x[0] for x in parts.values() if x]
        margin = int(round(MARGIN_MM / SPACING))
        if boxes:
            roi = tuple(slice(max(0, min(b[ax][0] for b in boxes) - margin),
                              min(shape[ax], max(b[ax][1] for b in boxes) + margin)) for ax in range(3))
        else:
            roi = tuple(slice(0, n) for n in shape)
        size = tuple(r.stop - r.start for r in roi)
        vols = {}
        for c in FILE_COLUMNS:
            if not parts[c]:
                vols[c] = None if parts[c] is None else np.zeros(size, np.uint8)
                continue
            b, sub = parts[c]
            out = np.zeros(size, np.uint8)
            out[tuple(slice(lo - r.start, hi - r.start) for (lo, hi), r in zip(b, roi))] = sub
            vols[c] = out
        del parts
        # four_colour input (stage1.py step 1): the bone under TS's masked levels (found with >= MIN_INST_ML) removed
        comp, ts = vols['components'], vols['ts']
        vols['fc_input'] = vols['fc_text'] = None
        if comp is not None and ts is not None:
            n_ts = np.bincount(ts.ravel(), minlength=256)  # the crop holds every TS voxel
            lut = np.zeros(256, bool)
            lut[[lv for lv in self.mask_levels if n_ts[lv] >= self.min_vox]] = True
            gone = (comp > 0) & lut[ts]
            vols['fc_input'] = np.where(gone, MASKED, comp).astype(np.uint8)
            vols['fc_text'] = np.where(gone, ts, 0).astype(np.uint8)
        vols['ct'] = load_ct(ct_path, roi)
        vols['roi'], vols['shape'] = roi, shape
        self.match[s] = {c: self._match(vols[c], vols['gt']) for c in LEVEL_COLUMNS}
        self.inst_text[s] = self._instance_text(vols['instances'], vols['gt'], self.meta[s]['ts_ids'])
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

    @staticmethod
    def _instance_text(inst, gt, ts_ids):
        """{stage-1 vertebra: (name, colour)}: '#k [TS C1] -> C3+C4', the ground-truth vertebrae it holds >= SHARE of."""
        if inst is None:
            return {}
        cnt_i = np.bincount(inst.ravel(), minlength=256)
        labs = [int(k) for k in np.nonzero(cnt_i[1:])[0] + 1]
        holds, split = {k: [] for k in labs}, set()
        if gt is not None:
            both = (inst > 0) & (gt > 0)
            pairs = np.bincount(inst[both].astype(np.int32) * 256 + gt[both], minlength=65536).reshape(256, 256)
            cnt_g = np.bincount(gt.ravel(), minlength=256)
            for g in np.nonzero(cnt_g[1:])[0] + 1:
                owners = [k for k in labs if pairs[k, g] >= SHARE * cnt_g[g]]
                for k in owners:
                    holds[k].append(int(g))
                if len(owners) > 1:
                    split.add(int(g))
        out = {}
        for k in labs:
            gs = sorted(holds[k], key=lambda g: ORDER.index(g) if g in ORDER else 99)
            txt = f'#{k}' + (f' TS {ts_ids[k]}' if k in ts_ids else '')
            if gt is None:
                out[k] = (txt, WHITE)
                continue
            txt += ' → ' + ('+'.join(name(g) for g in gs) if gs else 'none')
            col = RED if len(gs) > 1 else ORANGE if any(g in split for g in gs) else GREY if not gs else WHITE
            out[k] = (txt, col)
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
        with self.lock:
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
        """(coronal index on axis 1, sagittal index on axis 2) through the spine."""
        vols = self.volumes(s)
        vol = next((vols[c] for c in ('gt', 'instances', 'ts') if vols[c] is not None and vols[c].any()), None)
        if vol is None:
            return vols['ct'].shape[1] // 2, vols['ct'].shape[2] // 2
        c = ndimage.center_of_mass(vol[::2, ::2, ::2] > 0)
        return int(round(c[1] * 2)), int(round(c[2] * 2))


def label_name(data, s, column, v):
    if column in PART_COLUMNS:
        return PART_NAME.get(int(v), str(int(v)))
    if column == 'instances':
        return data.inst_text.get(s, {}).get(int(v), (f'#{int(v)}', WHITE))[0]
    return name(v)


def label_colour(column, v):
    if column in PART_COLUMNS:
        return PART_COLOUR.get(int(v), '#888888')
    if column == 'instances':
        return piece_colour(int(v))
    return level_colour(int(v))


def fmt(x, d=3):
    try:
        return f'{float(x):.{d}f}'
    except (TypeError, ValueError):
        return '-'


def column_title(data, s, column):
    m = data.meta[s]
    t = f'<b>{COLUMN_NAME[column]}</b><br>'
    vols = data.volumes(s)
    if vols.get(column) is None:
        return t + 'not saved'
    if column == 'components':
        d = m.get('comp_dice', {})
        return t + f'Dice body {fmt(d.get("body"), 2)} · arch {fmt(d.get("arch"), 2)} · spinous {fmt(d.get("spinous"), 2)}'
    if column == 'fc_input':
        masked = ', '.join(v for _, v in sorted(m['ts_ids'].items())) or 'nothing'
        return t + f'masked by TS: {masked} ({m.get("masked_ml", 0):.0f} ml bone)'
    if column == 'instances':
        n_ts = len(m['ts_ids'])
        if 'kept' not in m or not m['kept']:
            return t + f'{m.get("n_pred", 0)} vertebrae + {n_ts} TS'
        col = GREEN if m['clean'] == m['kept'] else RED
        return t + (f'<span style="color:{col}">{m["clean"]}/{m["kept"]} clean</span> · {m["split"]} split · '
                    f'{m["merged"]} merged · +{n_ts} TS')
    if column == 'gt':
        return t + f'{m["n_gt"]} vertebrae'
    k = 'pipe' if column == 'levels' else 'ts'
    if f'{k}_wrong' not in m:
        return t + 'not scored'
    n, w = m['n_gt'], m[f'{k}_wrong']
    col = RED if w else GREEN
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
    """[(x, y, text, colour)]: a name at the centre of each mask piece of a 2D label image."""
    if lab2d is None:
        return []
    labs, cnt = np.unique(lab2d, return_counts=True)
    keep = [int(lab) for lab, n in zip(labs, cnt) if lab and n >= MIN_TEXT_PX]
    if not keep:
        return []
    centres = ndimage.center_of_mass(lab2d > 0, lab2d, keep)
    match = data.match.get(s, {}).get(column, {})
    texts = data.inst_text.get(s, {})
    out = []
    for lab, (y, x) in zip(keep, centres):
        if column == 'fc_input':                # lab2d = the TS level that removed the bone
            txt, col = f'TS {name(lab)}', WHITE
        elif column == 'instances':
            txt, col = texts.get(lab, (f'#{lab}', WHITE))
        else:
            txt, col = name(lab), WHITE
            if column in LEVEL_COLUMNS:
                g = match.get(lab, 0)
                if not g:
                    col = GREY
                elif g != lab:
                    txt, col = f'{txt} [GT {name(g)}]', RED
        out.append((x, y, txt, col))
    return out


def text_source(data, s, column, axis, project, sag_idx, cor_idx):
    """2D label image the names are taken from (fc_input: the masked TS levels; components: none)."""
    if column == 'components':
        return None
    key = 'fc_text' if column == 'fc_input' else column
    vol = data.volumes(s)[key]
    if vol is None:
        return None
    if project:
        return data.projection(s, key, axis)
    return vol[:, :, sag_idx] if axis == 2 else vol[:, cor_idx, :]


def figure_2d(data, s, columns, cor_idx, sag_idx, opacity, show_ct, project, show_text):
    vols = data.volumes(s)
    ct = vols['ct']
    cor_idx = int(np.clip(cor_idx or 0, 0, ct.shape[1] - 1))
    sag_idx = int(np.clip(sag_idx or 0, 0, ct.shape[2] - 1))
    n = len(columns)
    fig = make_subplots(rows=2, cols=n, horizontal_spacing=0.006, vertical_spacing=0.03,
                        subplot_titles=[column_title(data, s, c) for c in columns] + [''] * n)
    if project:
        views = [(1, data.projection(s, 'ct', 2), 2), (2, data.projection(s, 'ct', 1), 1)]
    else:
        views = [(1, ct[:, :, sag_idx], 2), (2, ct[:, cor_idx, :], 1)]
    for col, c in enumerate(columns, 1):
        vol = vols[c]
        lut = LUT.get(c, LEVEL_LUT)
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
            if show_text and vol is not None:
                t2d = text_source(data, s, c, axis, project, sag_idx, cor_idx)
                for x, y, txt, colour in text_marks(data, s, c, t2d):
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
            nm = label_name(data, s, c, lab)
            legend = nm.split(' → ')[0] if c == 'instances' else nm
            hover = f'{COLUMN_NAME[c]}: {nm}'
            if c in LEVEL_COLUMNS and match.get(lab) and match[lab] != lab:
                hover += f' (ground truth {name(match[lab])})'
            fig.add_trace(go.Mesh3d(
                x=v[:, 1], y=v[:, 2], z=-v[:, 0], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=label_colour(c, lab),
                opacity=opacity, name=legend, legendgroup=legend, showlegend=legend not in shown, hovertext=hover,
                hoverinfo='text', lighting=dict(ambient=0.45, diffuse=0.85, specular=0.35, roughness=0.4,
                                                fresnel=0.25),
                lightposition=dict(x=100, y=200, z=300)), row=1, col=col)
            shown.add(legend)
    axis = dict(showgrid=False, zeroline=False, showticklabels=False, title='', backgroundcolor=BG, visible=False)
    scene = dict(bgcolor=BG, xaxis=axis, yaxis=axis, zaxis=axis, aspectmode='data',
                 camera=dict(eye=dict(x=0.2, y=-2.0, z=0.3), up=dict(x=0, y=0, z=1)))
    fig.update_layout(**{f'scene{i if i > 1 else ""}': scene for i in range(1, n + 1)})
    fig.update_annotations(font_size=12)
    fig.update_layout(paper_bgcolor=BG, font=dict(color='#cdd6f4'), margin=dict(l=0, r=0, t=60, b=0),
                      legend=dict(bgcolor='#1e1e2e', bordercolor='#313244', borderwidth=1, font=dict(size=12)),
                      uirevision=f'{data.key}-{s}')
    return fig


# ----------------------------------------------------------------------------------------------- app
PANEL = dict(width='340px', minWidth='340px', background='#1e1e2e', padding='18px', display='flex',
             flexDirection='column', gap='9px', overflowY='auto')
LBL = dict(color='#cdd6f4', fontSize='13px', fontFamily='monospace')
HEAD = dict(color='#89b4fa', fontSize='11px', fontWeight='bold', letterSpacing='1px', textTransform='uppercase',
            margin='0')
NAV_BTN = dict(background='#313244', color='#cdd6f4', border='none', borderRadius='6px', padding='6px 10px',
               cursor='pointer', fontSize='14px')
RADIO = dict(inputStyle=dict(marginRight='6px', accentColor='#89b4fa'),
             labelStyle=dict(**LBL, display='flex', alignItems='center', marginBottom='4px'))
# result filters: f = fails(scan) {pipe, ts, gt, stage1}: True = at least one ground-truth vertebra wrong / not clean
RESULTS = [
    ('all', 'all scans', lambda f: True),
    ('pipe', 'pipeline wrong', lambda f: bool(f['pipe'])),
    ('ts', 'TotalSegmentator wrong', lambda f: bool(f['ts'])),
    ('pipe_not_ts', 'pipeline wrong, TotalSegmentator right', lambda f: f['pipe'] is True and f['ts'] is False),
    ('ts_not_pipe', 'TotalSegmentator wrong, pipeline right', lambda f: f['ts'] is True and f['pipe'] is False),
    ('stage1_cause', 'pipeline wrong, level model right on GT vertebrae (stage-1 error)',
     lambda f: f['pipe'] is True and f['gt'] is False),
    ('level_cause', 'pipeline wrong, level model wrong on GT vertebrae too', lambda f: f['pipe'] is True and f['gt']),
    ('unclean', 'four_colour output not all clean (split / merged / partial)', lambda f: bool(f['stage1'])),
    ('ok', 'pipeline and TotalSegmentator right', lambda f: f['pipe'] is False and f['ts'] is False),
]
RESULT_FN = {k: fn for k, _, fn in RESULTS}
SORTS = [('eval', 'evaluation order'), ('pipe', 'pipeline wrong vertebrae, most first'),
         ('ts', 'TotalSegmentator wrong vertebrae, most first'),
         ('clean', 'four_colour output: fewest clean vertebrae first'),
         ('gain', 'pipeline − TotalSegmentator errors, largest first')]


def hd(txt):
    return html.P(txt, style=HEAD)


def hr():
    return html.Hr(style=dict(borderColor='#313244', margin='2px 0'))


def anatomies(data):
    known = ('normal', 'L6', 'T13', '11T', 'L6+11T')
    return sorted({m['anatomy'] for m in data.meta.values()},
                  key=lambda a: known.index(a) if a in known else len(known))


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


def right_str(m, k):
    return f'{m["n_gt"] - m[f"{k}_wrong"]}/{m["n_gt"]}' if f'{k}_wrong' in m else '-'


def scan_options(data, anatomy, result, sort):
    keep = filtered(data, anatomy, result)
    g = lambda s, k: data.meta[s].get(f'{k}_wrong', -1)              # noqa: E731
    if sort in ('pipe', 'ts'):
        keep = sorted(keep, key=lambda s: -g(s, sort))
    elif sort == 'gain':
        keep = sorted(keep, key=lambda s: -(g(s, 'pipe') - g(s, 'ts')))
    elif sort == 'clean':
        keep = sorted(keep, key=lambda s: data.meta[s].get('clean', 0) / max(1, data.meta[s].get('kept', 0)))
    opts = []
    for i, s in enumerate(keep, 1):
        m = data.meta[s]
        short = s if len(s) < 22 else '…' + s[-12:]
        f = data.fails(s)
        mark = ' ✗' if f['pipe'] or f['ts'] else ''
        opts.append({'label': f'[{i}/{len(keep)}] {short}{mark} · pipe {right_str(m, "pipe")} · '
                              f'ts {right_str(m, "ts")} · clean {m.get("clean", "-")}/{m.get("kept", "-")}',
                     'value': s})
    return opts


def scan_info(data, s):
    m = data.meta[s]
    vols = data.volumes(s)
    roi = vols['roi']
    lines = [html.Div(f'{data.title} · {s}', style=dict(color='#cba6f7'))]
    lines.append(html.Div(f'anatomy {m["anatomy"]} · FOV {m["fov"] or "-"}'
                          + (f' · {m["reason"]}' if m['reason'] else '')))
    if 'gt_wrong' in m:
        lines.append(html.Div(f'level model on GT vertebrae: {right_str(m, "gt")} right',
                              style=dict(color=RED if m['gt_wrong'] else GREEN)))
    lines.append(html.Div(f'four_colour: {m.get("n_pred", "-")} vertebrae counted, colour steps off '
                          f'{m.get("steps_bad", "-")} · stage 2: {m.get("n_tokens", "-")} vertebrae in the sequence',
                          style=dict(color='#6c7086')))
    lines.append(html.Div(f'crop {"×".join(str(r.stop - r.start) for r in roi)} of '
                          f'{"×".join(str(x) for x in vols["shape"])} voxels', style=dict(color='#6c7086')))
    cell = dict(padding='1px 6px', textAlign='left')
    head = html.Tr([html.Th(t, style={**cell, 'color': '#89b4fa'}) for t in ('GT', 'stage 1', 'pipeline', 'TS')])
    body = []
    for r in data.vertebra_table(s):
        s1col = {'clean': GREEN, 'not kept': '#6c7086', '-': '#6c7086'}.get(r['stage1'], RED)
        pcol = GREEN if r['right'] else (GREY if r['pred'] == 'missed' else RED)
        tcol = GREEN if r['ts_right'] else (GREY if r['ts'] == 'missed' else RED)
        body.append(html.Tr([html.Td(r['level'], style=cell), html.Td(r['stage1'], style={**cell, 'color': s1col}),
                             html.Td(r['pred'], title=f'P(true level) {r["p"]}', style={**cell, 'color': pcol}),
                             html.Td(r['ts'], style={**cell, 'color': tcol})]))
    lines.append(html.Table([head] + body, style=dict(borderCollapse='collapse', marginTop='4px', fontSize='12px')))
    lines.append(html.Div('stage 1 = the ground-truth vertebra in the four_colour output (C1 / C2 / cut vertebrae: not '
                          'kept, from TS)', style=dict(color='#6c7086', fontSize='11px')))
    return lines


def create_app(sets):
    first_key = next(iter(sets))
    first = sets[first_key]
    app = dash.Dash(__name__, title='Vertebra pipeline')
    chip = dict(color='#111', fontSize='11px', fontWeight='bold', borderRadius='3px', padding='1px 4px',
                fontFamily='monospace')
    level_chips = [html.Div(name(v), style=dict(background=level_colour(v), **chip)) for v in ORDER]
    part_chips = [html.Div(PART_NAME[k], style=dict(background=PART_COLOUR[k], **chip)) for k in PART_NAME]
    opts = scan_options(first, 'all', 'all', 'eval')
    app.layout = html.Div(style=dict(display='flex', height='100vh', background=BG, fontFamily='sans-serif'), children=[
        html.Div(style=PANEL, children=[
            html.H1('Vertebra pipeline viewer', style=dict(color='#cba6f7', fontSize='16px', fontWeight='bold',
                                                            margin='0 0 2px 0')),
            hd('TEST SET'),
            dcc.RadioItems(id='testset', value=first_key, **RADIO, options=[
                {'label': f'  {d.title} ({len(d.scans)} scans)', 'value': k} for k, d in sets.items()]),
            hd('ANATOMY'),
            dcc.Dropdown(id='anatomy', value='all', clearable=False, style=dict(fontSize='12px'),
                         options=anatomy_options(first)),
            hd('RESULT (wrong = a vertebra with the wrong level or missed)'),
            dcc.Dropdown(id='result', value='all', clearable=False, style=dict(fontSize='12px'), optionHeight=40,
                         options=result_options(first, 'all')),
            hd('SORT'),
            dcc.Dropdown(id='sort', value='eval', clearable=False, style=dict(fontSize='12px'), optionHeight=36,
                         options=[{'label': t, 'value': k} for k, t in SORTS]),
            html.Div(style=dict(display='flex', gap='6px', alignItems='center'), children=[
                html.Button('<', id='prev', n_clicks=0, style=NAV_BTN),
                dcc.Dropdown(id='scan', options=opts, value=opts[0]['value'] if opts else None, clearable=False,
                             optionHeight=44, style=dict(flex=1, fontSize='12px')),
                html.Button('>', id='next', n_clicks=0, style=NAV_BTN)]),
            html.Div('right vertebrae: pipe = pipeline (stage 1 + level model), ts = TotalSegmentator; clean = '
                     'ground-truth vertebrae clean in the four_colour output; ✗ = pipeline or TS wrong',
                     style={**LBL, 'color': '#6c7086', 'fontSize': '11px'}),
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
                    {'label': '  names on the masks', 'value': 'text'},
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
            hd('PARTS (components, four_colour input)'),
            html.Div(part_chips, style=dict(display='flex', flexWrap='wrap', gap='3px')),
            hd('LEVEL COLOURS (level model, TS, ground truth)'),
            html.Div(level_chips, style=dict(display='flex', flexWrap='wrap', gap='3px')),
            html.Div('level names: red = wrong level ([GT x] = true level), grey = no ground-truth vertebra under it. '
                     'four_colour output: #k → ground-truth vertebrae it holds ≥ 20 % of; red = merged, orange = '
                     'split, grey = none',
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
        columns = [c for c, _ in COLUMNS if c in (columns or [])] or DEFAULT_COLUMNS
        if mode == '3d':
            return figure_3d(data, s, columns, opacity), ''
        options = options or []
        return figure_2d(data, s, columns, cor, sag, opacity, 'ct' in options, 'project' in options,
                         'text' in options), ''

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-c', '--cluster', action='store_true', help='cluster paths (default: the Spark)')
    p.add_argument('--level-run', default=DEFAULT_LEVEL_RUN, help=f'stage 2 level run (default {DEFAULT_LEVEL_RUN})')
    p.add_argument('--checkpoint', default='best', choices=('best', 'final', 'latest'))
    p.add_argument('--port', type=int, default=PORT)
    args = p.parse_args()
    where = 'cluster' if args.cluster else 'spark'
    sets = {}
    for key in TEST_SETS:
        try:
            sets[key] = TestSet(key, where, args.level_run, args.checkpoint)
        except FileNotFoundError as e:
            print(f'skipped: {e}', flush=True)
    if not sets:
        p.error('no stage 1 / stage 2 results (run stage1.py and stage2.py first)')
    for d in sets.values():
        saved = {c: sum(d.path(c, s) is not None for s in d.scans) for c in FILE_COLUMNS}
        f = [d.fails(s) for s in d.scans]
        print(f'{d.title}: {len(d.scans)} scans (pipeline wrong {sum(bool(x["pipe"]) for x in f)}, TotalSegmentator '
              f'wrong {sum(bool(x["ts"]) for x in f)}); volumes saved: '
              + ', '.join(f'{c} {n}' for c, n in saved.items()), flush=True)
    print(f'Ready -> http://127.0.0.1:{args.port}', flush=True)
    create_app(sets).run(debug=False, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
