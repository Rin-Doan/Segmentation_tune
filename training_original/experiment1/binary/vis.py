"""Viewer for the binary-input nnU-Net (training.py, run 'binary'): ground truth | zero-shot TotalSegmentator | binary
model, side by side, on the two validation sets:

  RSNA val  18 val studies of split.csv (full scans + cuts 1..7), predictions saved by training.py's evaluation
            (<run>/eval/<output>[/cut<j>]/<study>.nii.gz, scores <run>/eval/per_study.csv).
  VerSe     all 374 prepared VerSe scans (full scans + cuts 1..7), scores verse/per_study.csv of evaluation.py.
            evaluation.py saved no volumes, so the viewer predicts a VerSe scan version the first time it is shown, with
            evaluation.py's own code (sliding window, top-first order, trilinear upsampling to 0.7 mm: the same labels
            that were scored), and keeps it in <run>/verse_vis/<output>[/cut<j>]/<scan>.nii.gz. Needs the GPU (a few
            seconds to ~3 min per version; the largest scans need ~50 GB, checked against free RAM first).

  uv run python vis.py                          # http://127.0.0.1:9096
  uv run python vis.py --precompute full        # predict every VerSe full scan not saved yet, then exit
  uv run python vis.py --precompute all         # same for the cut scans too (~2,800 versions: hours)
  uv run python vis.py --no-gpu                 # view only: VerSe versions not saved yet stay empty

Filters: validation set, full / cut scans, zero-shot failure (as in the evaluation summaries: fails = a vertebra with
ordered Dice < 0.9; numbering wrong = top vertebra wrong or vertebrae found but numbered wrongly; mask fails = matched
Dice < 0.9, whatever the number), sort by Dice.

Labels are class-agnostic as in training and evaluation (1 = top vertebra of the scan version, ground truth renumbered
the same way, a vertebra needs >= 300 voxels at 1.5 mm); the same number has the same colour in every column, so a
numbering shift shows as a colour shift. zero_shot = TotalSegmentator on the 1.5 mm CT, renumbered from the top (the
scored reference output); binary = the network on the binarised zero-shot mask.
  2D: sagittal (top row) and coronal (bottom row) slice of every column, over the CT; in a cut scan the part above the
      cut (not in the scan) is dimmed and the cut is a red line.
  3D: one surface per vertebra; clicking a number in the legend hides / shows it in all columns.
Run it on the Spark (GPU = system RAM: do not predict VerSe scans while another GPU job runs).
"""
import argparse
import base64
import io
import math
import os
import threading
import time

import dash
import nibabel as nib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from dash import Input, Output, State, dcc, html
from PIL import Image
from plotly.subplots import make_subplots
from scipy import ndimage
from skimage import measure

import evaluation as ev
import training as net

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(net.SPARK_OUT, net.RUN)
RSNA_CACHE = os.path.join(net.SPARK_OUT, 'cache_1.5mm')               # training.py's caches (args.out)
RSNA_BINARY_CACHE = os.path.join(net.SPARK_OUT, 'binary_cache_1.5mm')
VERSE_CSV = os.path.join(HERE, 'verse', 'per_study.csv')
PORT = 9096
SPACING = 0.7                       # mm, prepared volumes (axis 0 superior -> inferior, 1 anterior -> posterior,
                                    # 2 right -> left), RSNA and VerSe alike
CT_WINDOW = (-200.0, 1000.0)        # HU shown black .. white
DIM_ABOVE_CUT = 0.3                 # CT brightness above the cut (outside the cut scan)
MESH_CACHE = 30                     # (dataset, scan, column) surfaces kept in memory
SPARE_GB = 8                        # free RAM left beyond a VerSe prediction's estimate

COLUMNS = [('gt', 'ground truth'), ('zero_shot', 'zero-shot'), ('nnunet', 'binary')]
PRED = [c for c, _ in COLUMNS if c != 'gt']
SETS = {'rsna': 'RSNA val', 'verse': 'VerSe'}

# vertebra k from the top -> colour (k = 1 first); distinct neighbours so a shift by one is visible
PALETTE = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c',
           '#fabebe', '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000', '#aaffc3']
PALETTE_RGB = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in PALETTE], dtype=np.float32)
BG = '#181825'
CUT_RGB = (255, 60, 60)


# ----------------------------------------------------------------------------------------------- prediction (VerSe)
class Predictor:
    """The trained network + frozen TotalSegmentator on the GPU, loaded on first use; one prediction at a time."""

    def __init__(self, enabled):
        self.enabled = enabled and torch.cuda.is_available()
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        if self.model is None:
            device = torch.device('cuda')
            torch.backends.cudnn.benchmark = True
            model = net.BinaryNnUNet(net.SPARK_TS).to(device)
            ck = torch.load(os.path.join(RUN_DIR, 'checkpoint_final.pth'), map_location=device, weights_only=False)
            model.load_trainable(ck['model'])
            self.model = model.eval()
        return self.model

    @torch.no_grad()
    def verse(self, scan, cut, out_path):
        """Predict one VerSe scan version with evaluation.py's code, save zero_shot and nnunet (0.7 mm, class-agnostic,
        voxels above the cut = 0). Returns an error message or None."""
        if not self.enabled:
            return 'not predicted yet (viewer started without a GPU / --no-gpu)'
        need = ev.need_gb(scan, VerseSet.cache)
        if net.free_gb() < need + SPARE_GB:
            return f'not predicted: needs ~{need:.0f} GB + {SPARE_GB} spare, {net.free_gb():.0f} GB free'
        with self.lock:
            if all(os.path.exists(out_path(o, scan, cut)) for o in PRED):         # done by another request meanwhile
                return None
            t0 = time.time()
            model = self.load()
            device = torch.device('cuda')
            st = ev.VerseScan(scan, VerseSet.cache, VerseSet.binary_cache, device)
            tops = dict(net.scan_versions(st))
            if cut not in tops:
                return f'{scan} has no cut {cut}'
            top = tops[cut]
            binary, ct = net.version(st, top)
            first = 0 if top is None else net.native_first_kept(top, st.shape[0], st.native_shape[0])
            affine = nib.load(net.find_volume(os.path.join(VerseSet.root, 'segmentations_nii'), scan)).affine
            for name, fn, x, pad in (('zero_shot', lambda w: model.ts(w)[0], ct, net.AIR),
                                     ('nnunet', lambda w: model(w)[0][0], binary, 0.0)):
                p = ev.sliding(fn, x, pad)
                pred = ev.to_native(p, ev.top_first_order(p), st.native_shape, st.shape[0])
                del p
                pred[:first] = 0
                path = out_path(name, scan, cut)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = path[:-7] + f'.tmp{os.getpid()}.nii.gz'
                nib.save(nib.Nifti1Image(pred, affine), tmp)
                os.replace(tmp, path)
                del pred
            del st, binary, ct
            torch.cuda.empty_cache()
            print(f'  predicted {scan} cut {cut} in {time.time() - t0:.0f} s', flush=True)
        return None


# ----------------------------------------------------------------------------------------------- data
class DataSet:
    """Scans, scores and volumes of one validation set; volumes of one scan version kept at a time."""
    key = ''
    images = ''

    def __init__(self, csv_path):
        df = pd.read_csv(csv_path, dtype={'study_id': str})
        df = df[df['output'].isin(PRED)]
        self.scans = list(dict.fromkeys(zip(df['study_id'], df['cut'].astype(int))))   # evaluation order
        self.scores = df.set_index(['study_id', 'cut', 'output'])
        wide = df.pivot_table(index=['study_id', 'cut'], columns='output', values='dice_ordered')
        self.dice = {k: (float(r['nnunet']), float(r['zero_shot'])) for k, r in wide.iterrows()}
        # zero-shot failures as in the evaluation summaries (frozen_head, binary): any = a failing vertebra (ordered
        # Dice < 0.9, n_fail: includes numbering errors), numbering = top vertebra wrong (top_ok 0) or vertebrae found
        # but numbered wrongly (n_shifted), shape = a failing mask whatever its number (matched Dice < 0.9,
        # n_fail_shape)
        zs = df[df['output'] == 'zero_shot'].set_index(['study_id', 'cut'])
        self.zs_fail = {k: {'any': int(r['n_fail']) > 0,
                            'numbering': int(r['top_ok']) == 0 or int(r['n_shifted']) > 0,
                            'shape': int(r['n_fail_shape']) > 0} for k, r in zs.iterrows()}
        self._ct, self._vol, self._mesh, self._st = {}, {}, {}, {}
        self.first = {}
        self.errors = {}
        self.lock = threading.RLock()          # the 2D / info callbacks run in parallel threads: load a volume once

    # --- per dataset
    def study(self, study):
        """training.Study / evaluation.VerseScan on the CPU (ground truth numbering, cut positions)."""
        raise NotImplementedError

    def levels_path(self, study):
        raise NotImplementedError

    def pred_path(self, output, study, cut):
        raise NotImplementedError

    def ensure(self, study, cut):
        """Make sure the prediction files exist (VerSe: predict). Returns an error message or None."""
        return None

    # --- common
    def _scan(self, study):
        if study not in self._st:
            self._st.clear()
            self._st[study] = self.study(study)
        return self._st[study]

    def first_slice(self, study, cut):
        if cut == 0:
            return 0
        with self.lock:
            if (study, cut) in self.first:
                return self.first[(study, cut)]
            st = self._scan(study)
            top = dict(net.scan_versions(st)).get(cut)
            self.first[(study, cut)] = 0 if top is None else net.native_first_kept(top, st.shape[0],
                                                                                    st.native_shape[0])
            return self.first[(study, cut)]

    def ct(self, study):
        with self.lock:
            return self._load_ct(study)

    def _load_ct(self, study):
        if study not in self._ct:
            self._ct.clear()
            self._ct[study] = np.asanyarray(nib.load(net.find_volume(self.images, study)).dataobj)
        return self._ct[study]

    def volumes(self, study, cut):
        """{column: label volume (uint8) or None}; ground truth numbered as in the evaluation (native_truth)."""
        key = (study, cut)
        with self.lock:
            return self._volumes(key)

    def _volumes(self, key):
        study, cut = key
        if key not in self._vol:
            self._vol.clear()
            self.errors[key] = self.ensure(study, cut)
            st = self._scan(study)
            lev = np.asanyarray(nib.load(self.levels_path(study)).dataobj)
            lev = (np.rint(lev) if lev.dtype.kind == 'f' else lev).astype(np.uint8)
            top = dict(net.scan_versions(st)).get(cut)
            vols = {'gt': net.native_truth(st, lev, top)[0]}
            del lev
            for o in PRED:
                p = self.pred_path(o, study, cut)
                vols[o] = np.asanyarray(nib.load(p).dataobj).astype(np.uint8) if os.path.exists(p) else None
            self._vol[key] = vols
        return self._vol[key]

    def meshes(self, study, cut, column):
        """{label: (vertices in mm (axis 0, 1, 2), faces)} of one column of one scan version."""
        key = (study, cut, column)
        if key not in self._mesh:
            if len(self._mesh) >= MESH_CACHE:
                self._mesh.pop(next(iter(self._mesh)))
            vol = self.volumes(study, cut)[column]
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
                    v = (v + np.array([s.start - 1 for s in box])) * SPACING
                    out[lab] = (v, f)
            self._mesh[key] = out
        return self._mesh[key]

    def centre(self, study, cut):
        """(coronal index on axis 1, sagittal index on axis 2) through the spine of the ground truth."""
        vol = self.volumes(study, cut)['gt']
        if not vol.any():
            return vol.shape[1] // 2, vol.shape[2] // 2
        c = ndimage.center_of_mass(vol[::2, ::2, ::2] > 0)
        return int(round(c[1] * 2)), int(round(c[2] * 2))


class RsnaSet(DataSet):
    key = 'rsna'
    images = os.path.join(net.SPARK_AGG, 'images_nii')

    def __init__(self):
        super().__init__(os.path.join(RUN_DIR, 'eval', 'per_study.csv'))
        cuts = os.path.join(RUN_DIR, 'eval', 'cuts.csv')
        if os.path.exists(cuts):
            for r in pd.read_csv(cuts, dtype={'study_id': str}).itertuples():
                self.first[(r.study_id, int(r.cut))] = int(r.first_slice)

    def study(self, study):
        return net.Study(study, RSNA_CACHE, RSNA_BINARY_CACHE, 'cpu', with_ct=False)

    def levels_path(self, study):
        return net.find_volume(os.path.join(net.SPARK_AGG, 'segmentations_nii'), study)

    def pred_path(self, output, study, cut):
        return net.prediction_path(os.path.join(RUN_DIR, 'eval'), output, study, cut)


class VerseSet(DataSet):
    key = 'verse'
    root = ev.SPARK_VERSE
    images = os.path.join(ev.SPARK_VERSE, 'images_nii')
    cache = os.path.join(RUN_DIR, 'verse_cache_1.5mm')
    binary_cache = os.path.join(RUN_DIR, 'verse_binary_cache_1.5mm')
    out_dir = os.path.join(RUN_DIR, 'verse_vis')

    def __init__(self, predictor):
        super().__init__(VERSE_CSV)
        self.predictor = predictor

    def study(self, study):
        return ev.VerseScan(study, self.cache, self.binary_cache, 'cpu')

    def levels_path(self, study):
        return net.find_volume(os.path.join(self.root, 'segmentations_nii'), study)

    def pred_path(self, output, study, cut):
        return net.prediction_path(self.out_dir, output, study, cut)

    def ensure(self, study, cut):
        if all(os.path.exists(self.pred_path(o, study, cut)) for o in PRED):
            return None
        return self.predictor.verse(study, cut, self.pred_path)

    def saved(self, study, cut):
        return all(os.path.exists(self.pred_path(o, study, cut)) for o in PRED)


def scan_label(study, cut):
    if cut == 0:
        return f'{study} · full'
    return f'{study} · cut {cut}'


def title(data, study, cut, column, vols):
    name = dict(COLUMNS)[column]
    if column == 'gt':
        try:
            n = int(data.scores.loc[(study, cut, 'nnunet')]['n_gt'])
        except KeyError:
            n = int(vols['gt'].max())
        return f'<b>{name}</b><br>{n} vertebrae (numbered from the top)'
    try:
        r = data.scores.loc[(study, cut, column)]
    except KeyError:
        return f'<b>{name}</b>'
    top = '' if int(r['top_ok']) else ' · <span style="color:#f38ba8">top wrong</span>'
    return (f'<b>{name}</b><br>ordered {r["dice_ordered"]:.3f} · matched {r["dice_matched"]:.3f} · '
            f'{int(r["n_pred"])} / {int(r["n_gt"])} vertebrae · {int(r["n_fail"])} failing{top}')


# ----------------------------------------------------------------------------------------------- 2D
def render(ct2d, lab2d, first_row, opacity, show_ct):
    """CT slice (rows = axis 0, superior at the top) + labels -> RGB uint8."""
    if show_ct:
        lo, hi = CT_WINDOW
        g = np.clip((ct2d.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255
        rgb = np.repeat(g[..., None], 3, 2).astype(np.float32)
        a = opacity
    else:
        rgb = np.empty(ct2d.shape + (3,), np.float32)
        rgb[:] = [int(BG[i:i + 2], 16) for i in (1, 3, 5)]
        a = 1.0
    if first_row > 0:
        rgb[:first_row] *= DIM_ABOVE_CUT
    m = lab2d > 0
    if m.any():
        rgb[m] = rgb[m] * (1 - a) + PALETTE_RGB[(lab2d[m].astype(np.int64) - 1) % len(PALETTE)] * a
    if first_row > 0:
        rgb[max(first_row - 1, 0):first_row + 1] = CUT_RGB
    return rgb.astype(np.uint8)


def png_uri(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def figure_2d(data, study, cut, cor_idx, sag_idx, opacity, show_ct):
    ct = data.ct(study)
    vols = data.volumes(study, cut)
    first = data.first_slice(study, cut)
    cor_idx = int(np.clip(cor_idx or 0, 0, ct.shape[1] - 1))
    sag_idx = int(np.clip(sag_idx or 0, 0, ct.shape[2] - 1))
    n = len(COLUMNS)
    fig = make_subplots(rows=2, cols=n, horizontal_spacing=0.01, vertical_spacing=0.03,
                        subplot_titles=[title(data, study, cut, c, vols) for c, _ in COLUMNS] + [''] * n)
    for col, (c, _) in enumerate(COLUMNS, 1):
        vol = vols[c]
        for row, (c2d, l2d) in enumerate([(ct[:, :, sag_idx], None if vol is None else vol[:, :, sag_idx]),
                                          (ct[:, cor_idx, :], None if vol is None else vol[:, cor_idx, :])], 1):
            if l2d is None:
                l2d = np.zeros(c2d.shape, np.uint8)
            fig.add_trace(go.Image(source=png_uri(render(c2d, l2d, first, opacity, show_ct)), hoverinfo='skip'),
                          row=row, col=col)
        if vol is None:
            msg = data.errors.get((study, cut)) or 'prediction file missing'
            fig.add_annotation(text=msg, showarrow=False, font=dict(color='#f38ba8'),
                               xref=f'x{col if col > 1 else ""} domain', yref=f'y{col if col > 1 else ""} domain',
                               x=0.5, y=0.5)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(title_text='sagittal', row=1, col=1)
    fig.update_yaxes(title_text='coronal', row=2, col=1)
    fig.update_annotations(font_size=12)
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color='#cdd6f4'), margin=dict(l=30, r=5, t=60, b=5),
                      uirevision=f'{data.key}-{study}-{cut}')
    return fig


# ----------------------------------------------------------------------------------------------- 3D
def figure_3d(data, study, cut, opacity):
    vols = data.volumes(study, cut)
    n = len(COLUMNS)
    fig = make_subplots(rows=1, cols=n, specs=[[{'type': 'scene'}] * n], horizontal_spacing=0.005,
                        subplot_titles=[title(data, study, cut, c, vols) for c, _ in COLUMNS])
    shown = set()
    for col, (c, _) in enumerate(COLUMNS, 1):
        for lab, (v, f) in sorted(data.meshes(study, cut, c).items()):
            fig.add_trace(go.Mesh3d(
                x=v[:, 1], y=v[:, 2], z=-v[:, 0], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                color=PALETTE[(lab - 1) % len(PALETTE)], opacity=opacity, name=str(lab), legendgroup=str(lab),
                showlegend=lab not in shown, hoverinfo='name', flatshading=False,
                lighting=dict(ambient=0.45, diffuse=0.85, specular=0.35, roughness=0.4, fresnel=0.25),
                lightposition=dict(x=100, y=200, z=300)), row=1, col=col)
            shown.add(lab)
    axis = dict(showgrid=False, zeroline=False, showticklabels=False, title='', backgroundcolor=BG, visible=False)
    scene = dict(bgcolor=BG, xaxis=axis, yaxis=axis, zaxis=axis, aspectmode='data',
                 camera=dict(eye=dict(x=0.2, y=-2.0, z=0.3), up=dict(x=0, y=0, z=1)))
    fig.update_layout(**{f'scene{i if i > 1 else ""}': scene for i in range(1, n + 1)})
    fig.update_annotations(font_size=12)
    fig.update_layout(paper_bgcolor=BG, font=dict(color='#cdd6f4'), margin=dict(l=0, r=0, t=60, b=0),
                      legend=dict(title='vertebra<br>from top', bgcolor='#1e1e2e', bordercolor='#313244',
                                  borderwidth=1, font=dict(size=12)),
                      uirevision=f'{data.key}-{study}-{cut}')
    return fig


# ----------------------------------------------------------------------------------------------- app
PANEL = dict(width='290px', minWidth='290px', background='#1e1e2e', padding='20px', display='flex',
             flexDirection='column', gap='10px', overflowY='auto')
LBL = dict(color='#cdd6f4', fontSize='13px', fontFamily='monospace')
HEAD = dict(color='#89b4fa', fontSize='11px', fontWeight='bold', letterSpacing='1px', textTransform='uppercase',
            margin='0')
NAV_BTN = dict(background='#313244', color='#cdd6f4', border='none', borderRadius='6px', padding='6px 10px',
               cursor='pointer', fontSize='14px')
RADIO = dict(inputStyle=dict(marginRight='6px', accentColor='#89b4fa'),
             labelStyle=dict(**LBL, display='flex', alignItems='center', marginBottom='5px'))
ZS_FILTERS = [('all', 'all scans'), ('any', 'zero-shot fails: a vertebra with Dice < 0.9'),
              ('numbering', 'zero-shot numbering wrong (top wrong / shifted)'),
              ('shape', 'zero-shot mask fails (matched Dice < 0.9)'), ('ok', 'zero-shot does not fail')]
SORTS = [('eval', 'evaluation order'), ('binary', 'binary ordered Dice, worst first'),
         ('gap', 'binary − zero-shot, binary worst first'), ('gain', 'binary − zero-shot, binary best first'),
         ('zero_shot', 'zero-shot ordered Dice, worst first')]


def hd(txt):
    return html.P(txt, style=HEAD)


def hr():
    return html.Hr(style=dict(borderColor='#313244', margin='2px 0'))


def zs_failed(data, key, zsfail):
    f = data.zs_fail.get(key)
    if zsfail == 'all' or f is None:
        return zsfail == 'all'
    if zsfail == 'ok':
        return not f['any']
    return f[zsfail]


def zs_options(data, which):
    keep = [(s, c) for s, c in data.scans if which == 'all' or (which == 'full') == (c == 0)]
    n = {k: sum(zs_failed(data, x, k) for x in keep) for k, _ in ZS_FILTERS}
    return [{'label': f'{t} ({n[k]})', 'value': k} for k, t in ZS_FILTERS]


def scan_options(data, which, sort, zsfail='all'):
    keep = [(s, c) for s, c in data.scans if (which == 'all' or (which == 'full') == (c == 0))
            and zs_failed(data, (s, c), zsfail)]
    nan_last = lambda x: math.inf if np.isnan(x) else x                    # noqa: E731
    if sort != 'eval':
        key = {'binary': lambda k: nan_last(data.dice[k][0]),
               'zero_shot': lambda k: nan_last(data.dice[k][1]),
               'gap': lambda k: nan_last(data.dice[k][0] - data.dice[k][1]),
               'gain': lambda k: nan_last(data.dice[k][1] - data.dice[k][0])}[sort]
        keep = sorted(keep, key=key)
    opts = []
    for i, (s, c) in enumerate(keep, 1):
        b, z = data.dice.get((s, c), (np.nan, np.nan))
        mark = '' if data.key != 'verse' or data.saved(s, c) else ' *'
        opts.append({'label': f'[{i}/{len(keep)}] {scan_label(s, c)} · bin {b:.2f} zs {z:.2f}{mark}',
                     'value': f'{s}|{c}'})
    return opts


def parse(value):
    s, c = value.rsplit('|', 1)
    return s, int(c)


def create_app(sets):
    first = sets['rsna']
    app = dash.Dash(__name__, title='Experiment 1 · binary')
    legend = [html.Div(style=dict(display='flex', alignItems='center', gap='8px', marginBottom='4px'), children=[
        html.Div(style=dict(width='13px', height='13px', borderRadius='3px', background=PALETTE[k], flexShrink='0')),
        html.Span(f'vertebra {k + 1} from the top', style=LBL)]) for k in range(len(PALETTE))]
    opts = scan_options(first, 'all', 'eval')

    def counts(d):
        n_full = sum(c == 0 for _, c in d.scans)
        studies = len({s for s, _ in d.scans})
        return f'{studies} studies · {n_full} full + {len(d.scans) - n_full} cut scans'

    app.layout = html.Div(style=dict(display='flex', height='100vh', background=BG, fontFamily='sans-serif'), children=[
        html.Div(style=PANEL, children=[
            html.H1('Binary model viewer', style=dict(color='#cba6f7', fontSize='16px', fontWeight='bold',
                                                       margin='0 0 4px 0')),
            html.Div('columns: ' + ' | '.join(n for _, n in COLUMNS), style={**LBL, 'color': '#6c7086'}),
            hr(),
            hd('VALIDATION SET'),
            dcc.RadioItems(id='dataset', value='rsna', **RADIO, options=[
                {'label': f'  {SETS[k]} ({counts(d)})', 'value': k} for k, d in sets.items()]),
            hd('SCANS'),
            dcc.RadioItems(id='which', value='all', **RADIO, options=[
                {'label': '  all', 'value': 'all'}, {'label': '  full scans', 'value': 'full'},
                {'label': '  cut scans', 'value': 'cut'}]),
            hd('ZERO-SHOT FAILURE'),
            dcc.Dropdown(id='zsfail', value='all', clearable=False, style=dict(fontSize='12px'),
                         options=zs_options(first, 'all')),
            hd('SORT'),
            dcc.Dropdown(id='sort', value='eval', clearable=False, style=dict(fontSize='12px'),
                         options=[{'label': t, 'value': k} for k, t in SORTS]),
            html.Div(style=dict(display='flex', gap='6px', alignItems='center'), children=[
                html.Button('<', id='prev', n_clicks=0, style=NAV_BTN),
                dcc.Dropdown(id='scan', options=opts, value=opts[0]['value'] if opts else None, clearable=False,
                             optionHeight=40, style=dict(flex=1, fontSize='12px')),
                html.Button('>', id='next', n_clicks=0, style=NAV_BTN)]),
            html.Div('VerSe: * = not predicted yet (predicted when shown, needs the GPU)',
                     style={**LBL, 'color': '#6c7086', 'fontSize': '11px'}),
            html.Div(id='scan-info', style=dict(**LBL, lineHeight='1.6')),
            hr(),
            hd('VIEW'),
            dcc.RadioItems(id='mode', value='2d', **RADIO, options=[{'label': '  2D slices', 'value': '2d'},
                                                                   {'label': '  3D surfaces', 'value': '3d'}]),
            html.Div(id='slice-panel', children=[
                hd('SAGITTAL SLICE (left-right)'),
                dcc.Slider(id='sag', min=0, max=1, step=1, value=0, updatemode='drag', marks=None,
                           tooltip={'placement': 'bottom'}),
                hd('CORONAL SLICE (front-back)'),
                dcc.Slider(id='cor', min=0, max=1, step=1, value=0, updatemode='drag', marks=None,
                           tooltip={'placement': 'bottom'}),
                dcc.Checklist(id='show-ct', value=['ct'], options=[{'label': '  CT underneath', 'value': 'ct'}],
                              **RADIO)]),
            hd('MASK OPACITY'),
            dcc.Slider(id='opacity', min=0.1, max=1.0, step=0.05, value=0.6, updatemode='mouseup',
                       marks={0.1: '10%', 0.5: '50%', 1.0: '100%'}),
            hr(),
            hd('LEGEND'),
            html.Div(legend),
            dcc.Loading(type='circle', color='#89b4fa', children=html.Div(id='loading-target')),
        ]),
        html.Div(style=dict(flex=1, display='flex', flexDirection='column'), children=[
            dcc.Loading(type='default', color='#89b4fa', parent_style=dict(flex=1, height='100%'), children=[
                dcc.Graph(id='viewer', style=dict(height='100vh'), config=dict(scrollZoom=True))])]),
    ])

    @app.callback(Output('scan', 'options'), Output('scan', 'value'),
                  Input('dataset', 'value'), Input('which', 'value'), Input('sort', 'value'), Input('zsfail', 'value'),
                  Input('prev', 'n_clicks'), Input('next', 'n_clicks'), State('scan', 'value'))
    def choose(dataset, which, sort, zsfail, _p, _n, current):
        options = scan_options(sets[dataset], which, sort, zsfail)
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

    @app.callback(Output('zsfail', 'options'), Input('dataset', 'value'), Input('which', 'value'))
    def zs_counts(dataset, which):
        return zs_options(sets[dataset], which)

    @app.callback(Output('slice-panel', 'style'), Input('mode', 'value'))
    def panels(mode):
        return dict(display='block' if mode == '2d' else 'none')

    @app.callback(Output('sag', 'max'), Output('sag', 'value'), Output('cor', 'max'), Output('cor', 'value'),
                  Output('scan-info', 'children'), Input('scan', 'value'), State('dataset', 'value'))
    def on_scan(value, dataset):
        if not value:
            return 1, 0, 1, 0, ''
        data = sets[dataset]
        study, cut = parse(value)
        shape = data.ct(study).shape
        cor, sag = data.centre(study, cut)
        first = data.first_slice(study, cut)
        info = [html.Div(f'{SETS[dataset]} · {study}'),
                html.Div('full scan' if cut == 0 else f'cut {cut}: the scan ends halfway between vertebra {cut} and '
                         f'{cut + 1}; {first} of {shape[0]} slices removed (dimmed, red line)')]
        err = data.errors.get((study, cut))
        if err:
            info.append(html.Div(err, style=dict(color='#f38ba8')))
        return shape[2] - 1, sag, shape[1] - 1, cor, info

    @app.callback(Output('viewer', 'figure'), Output('loading-target', 'children'),
                  Input('scan', 'value'), Input('mode', 'value'), Input('sag', 'value'), Input('cor', 'value'),
                  Input('opacity', 'value'), Input('show-ct', 'value'), State('dataset', 'value'))
    def draw(value, mode, sag, cor, opacity, show_ct, dataset):
        if not value:
            return go.Figure(), ''
        data = sets[dataset]
        study, cut = parse(value)
        if (study, cut) not in set(data.scans):        # dataset switched, scan list not updated yet
            return dash.no_update, ''
        if mode == '3d':
            return figure_3d(data, study, cut, opacity), ''
        return figure_2d(data, study, cut, cor, sag, opacity, bool(show_ct)), ''

    return app


def precompute(verse, which):
    todo = [(s, c) for s, c in verse.scans if (which == 'all' or c == 0) and not verse.saved(s, c)]
    todo.sort(key=lambda k: ev.need_gb(k[0], VerseSet.cache))               # small scans first
    print(f'VerSe: {len(todo)} scan versions to predict -> {VerseSet.out_dir}', flush=True)
    t0 = time.time()
    for i, (s, c) in enumerate(todo, 1):
        err = verse.ensure(s, c)
        print(f'  [{i}/{len(todo)}] {s} cut {c}' + (f': {err}' if err else ''), flush=True)
    print(f'done in {(time.time() - t0) / 60:.0f} min', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=PORT)
    p.add_argument('--no-gpu', action='store_true', help='never predict: VerSe versions not saved yet stay empty')
    p.add_argument('--precompute', choices=['full', 'all'],
                   help='predict the VerSe full scans (full) or all versions (all) not saved yet, then exit')
    args = p.parse_args()
    for path in (os.path.join(RUN_DIR, 'eval', 'per_study.csv'), VERSE_CSV, VerseSet.cache, VerseSet.binary_cache,
                 RSNA_CACHE, RSNA_BINARY_CACHE):
        if not os.path.exists(path):
            p.error(f'not found: {path} (run training.py -s and evaluation.py -s first)')
    predictor = Predictor(enabled=not args.no_gpu)
    sets = {'rsna': RsnaSet(), 'verse': VerseSet(predictor)}
    if args.precompute:
        if not predictor.enabled:
            p.error('--precompute needs the GPU')
        precompute(sets['verse'], args.precompute)
        return
    for k, d in sets.items():
        n_saved = sum(d.saved(s, c) for s, c in d.scans) if k == 'verse' else None
        print(f'{SETS[k]}: {len(d.scans)} scan versions' +
              (f', {n_saved} predicted (the rest on demand{"" if predictor.enabled else ": disabled"})'
               if n_saved is not None else ''), flush=True)
    print(f'Ready -> http://127.0.0.1:{args.port}', flush=True)
    create_app(sets).run(debug=False, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
