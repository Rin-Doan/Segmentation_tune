"""Viewer for the zero-shot TotalSegmentator predictions on VerSe (evaluation.py): ground truth | zero-shot | errors.

  uv run python vis.py                 # -> http://127.0.0.1:9095
  uv run python vis.py --port 9097

Reads the prepared VerSe scans (Data/Verse: images_nii, segmentations_nii), the predictions of evaluation.py
(Data/segmentation/validation/zero_shot/predictions) and, when present, its scores (results/per_scan.csv,
results/per_vertebra.csv). Every scan with a saved prediction is listed; "reload" picks up scans finished since the
viewer started (evaluation.py may still be running).

Colours: one colour per anatomical level, the same in the ground truth and the prediction column, with neighbouring
levels always different, so a vertebra named one level off shows as a colour change; level names are written next to
each vertebra. Error column: green = right level, orange = bone given another level, red = bone missed, blue = vertebra
predicted where the ground truth has none (often an edge vertebra VerSe did not annotate).
  2D: sagittal (top row) and coronal (bottom row) slices over the CT; clicking a row of the vertebra table moves both
      slices through that vertebra.
  3D: one surface per vertebra, ground truth and prediction side by side; clicking a level in the legend hides it.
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
from dash import Input, Output, State, dash_table, dcc, html
from PIL import Image
from plotly.subplots import make_subplots
from scipy import ndimage
from skimage import measure

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = '/home/rindoan/Documents/PhD/Data'
VERSE = os.path.join(DATA, 'Verse')
PRED = os.path.join(DATA, 'segmentation/validation/zero_shot/predictions')
RESULTS = os.path.join(HERE, 'results')
PORT = 9095
SPACING = 0.7                       # mm; axis 0 superior -> inferior, 1 anterior -> posterior, 2 right -> left
CT_WINDOW = (-200.0, 1000.0)
BG = '#181825'

NAMES = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
         **{i: f'L{i - 19}' for i in range(20, 25)}, 25: 'L6', 26: 'S1', 27: 'sacrum', 28: 'T13'}
ORDER = list(range(1, 20)) + [28] + list(range(20, 28))          # labels top -> bottom
PALETTE = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c',
           '#fabebe', '#008080', '#e6beff', '#9a6324']
LABEL_RGB = np.zeros((256, 3), np.float32)
LABEL_HEX = {}
for _rank, _lab in enumerate(ORDER):
    LABEL_HEX[_lab] = PALETTE[_rank % len(PALETTE)]
    LABEL_RGB[_lab] = [int(LABEL_HEX[_lab][i:i + 2], 16) for i in (1, 3, 5)]
ERR_RGB = np.array([[0, 0, 0], [80, 200, 120], [250, 150, 40], [235, 60, 60], [80, 140, 255]], np.float32)
ERR_NAMES = ['', 'right level', 'other level', 'missed', 'extra (no GT)']


# ----------------------------------------------------------------------------------------------- data
class Store:
    """Scan list + scores (reloadable) and the volumes of the shown scan (one at a time)."""

    def __init__(self):
        self.reload()
        self._lock = threading.Lock()
        self._key, self._vol, self._mesh = None, {}, {}

    def reload(self):
        log = pd.read_csv(os.path.join(VERSE, 'prepare_log.csv'), dtype=str).set_index('scan')
        have = sorted(f[:-len('.nii.gz')] for f in os.listdir(PRED) if f.endswith('.nii.gz')
                      and not f.endswith('.tmp.nii.gz')) if os.path.isdir(PRED) else []
        sp, vp = os.path.join(RESULTS, 'per_scan.csv'), os.path.join(RESULTS, 'per_vertebra.csv')
        self.scores = (pd.read_csv(sp, dtype={'scan': str}).drop_duplicates('scan', keep='last').set_index('scan')
                       if os.path.exists(sp) else pd.DataFrame())
        self.verts = pd.read_csv(vp, dtype={'scan': str}) if os.path.exists(vp) else pd.DataFrame()
        self.scans = [s for s in have if s in log.index]
        self.release = log['release'].to_dict()

    def score(self, scan, col, default=np.nan):
        if scan in self.scores.index and col in self.scores.columns:
            return self.scores.at[scan, col]
        return default

    def volumes(self, scan):
        """Volumes of `scan`; loaded into a new dict and swapped in whole, under a lock (Dash runs callbacks in
        threads), so a failed load or a parallel callback never sees a half-filled cache."""
        with self._lock:
            if self._key != scan:
                vol = {}
                ct = nib.load(os.path.join(VERSE, 'images_nii', scan + '.nii.gz'))
                vol['ct'] = np.asarray(ct.dataobj, dtype=np.float32).astype(np.int16)
                for k, folder in (('gt', os.path.join(VERSE, 'segmentations_nii')), ('pred', PRED)):
                    v = np.asarray(nib.load(os.path.join(folder, scan + '.nii.gz')).dataobj)
                    vol[k] = (np.rint(v) if v.dtype.kind == 'f' else v).astype(np.uint8)
                for k in ('gt', 'pred'):
                    vol[k + '_c'] = centroids(vol[k])
                self._key, self._vol, self._mesh = scan, vol, {}
            return self._vol

    def meshes(self, scan, which):
        vol = self.volumes(scan)
        with self._lock:
            if self._key == scan and which in self._mesh:
                return self._mesh[which]
        lab_vol = vol[which]
        step = 2 if lab_vol.size < 4e8 else 3
        out = {}
        for lab, box in enumerate(ndimage.find_objects(lab_vol), 1):
            if box is None:
                continue
            sub = np.pad(lab_vol[box] == lab, 1).astype(np.uint8)
            if sub.sum() < 200:
                continue
            v, f, _, _ = measure.marching_cubes(sub, 0.5, step_size=step)
            out[lab] = ((v + np.array([s.start - 1 for s in box])) * SPACING, f)
        with self._lock:
            if self._key == scan:
                self._mesh[which] = out
        return out


def centroids(vol):
    """{label: (axis 0, 1, 2) voxel centroid} of every label with >= 500 voxels."""
    out = {}
    for lab, box in enumerate(ndimage.find_objects(vol), 1):
        if box is None:
            continue
        m = vol[box] == lab
        if m.sum() < 500:
            continue
        out[lab] = np.array(ndimage.center_of_mass(m)) + [s.start for s in box]
    return out


def fmt(x, nd=3):
    return '-' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{nd}f}'


# ----------------------------------------------------------------------------------------------- 2D
def ct_rgb(ct2d, show_ct):
    if show_ct:
        lo, hi = CT_WINDOW
        g = np.clip((ct2d.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255
        return np.repeat(g[..., None], 3, 2)
    rgb = np.empty(ct2d.shape + (3,), np.float32)
    rgb[:] = [int(BG[i:i + 2], 16) for i in (1, 3, 5)]
    return rgb


def overlay(rgb, colours, mask, a):
    out = rgb.copy()
    out[mask] = out[mask] * (1 - a) + colours[mask] * a
    return out.astype(np.uint8)


def error_map(gt, pr):
    e = np.zeros(gt.shape, np.uint8)
    e[(gt > 0) & (pr == gt)] = 1
    e[(gt > 0) & (pr > 0) & (pr != gt)] = 2
    e[(gt > 0) & (pr == 0)] = 3
    e[(gt == 0) & (pr > 0)] = 4
    return e


def png_uri(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def figure_2d(store, scan, cor, sag, opacity, show_ct):
    v = store.volumes(scan)
    ct, gt, pr = v['ct'], v['gt'], v['pred']
    cor = int(np.clip(cor or 0, 0, ct.shape[1] - 1))
    sag = int(np.clip(sag or 0, 0, ct.shape[2] - 1))
    titles = ['<b>ground truth</b>',
              f'<b>zero-shot TotalSegmentator</b><br>Dice {fmt(store.score(scan, "dice"))} · matched '
              f'{fmt(store.score(scan, "dice_matched"))} · id {fmt(store.score(scan, "id_rate"), 2)}',
              '<b>errors</b><br><span style="color:#50c878">right</span> · <span style="color:#fa9628">other '
              'level</span> · <span style="color:#eb3c3c">missed</span> · <span style="color:#508cff">extra</span>']
    fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.01, vertical_spacing=0.03, subplot_titles=titles + [''] * 3)
    views = [(lambda a: a[:, :, sag], 1, 'sagittal'), (lambda a: a[:, cor, :], 2, 'coronal')]
    for take, row, _ in views:
        base = ct_rgb(take(ct), show_ct)
        g2, p2 = take(gt), take(pr)
        imgs = [overlay(base, LABEL_RGB[g2], g2 > 0, opacity), overlay(base, LABEL_RGB[p2], p2 > 0, opacity)]
        e2 = error_map(g2, p2)
        imgs.append(overlay(base, ERR_RGB[e2], e2 > 0, max(opacity, 0.7)))
        for col, img in enumerate(imgs, 1):
            fig.add_trace(go.Image(source=png_uri(img), hoverinfo='skip'), row=row, col=col)
        # level names next to each vertebra (centroid row, a little to the right of it)
        for col, key in ((1, 'gt_c'), (2, 'pred_c')):
            for lab, c in v[key].items():
                x = c[1] if row == 1 else c[2]
                width = ct.shape[1] if row == 1 else ct.shape[2]
                fig.add_annotation(x=min(x + 40, width - 5), y=c[0], text=NAMES.get(lab, str(lab)), showarrow=False,
                                   font=dict(size=10, color=LABEL_HEX.get(lab, '#ffffff')),
                                   bgcolor='rgba(24,24,37,0.6)', row=row, col=col)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(title_text='sagittal', row=1, col=1)
    fig.update_yaxes(title_text='coronal', row=2, col=1)
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color='#cdd6f4'), margin=dict(l=30, r=5, t=60, b=5),
                      uirevision=scan)
    return fig


# ----------------------------------------------------------------------------------------------- 3D
def figure_3d(store, scan, opacity):
    fig = make_subplots(rows=1, cols=2, specs=[[{'type': 'scene'}] * 2], horizontal_spacing=0.005,
                        subplot_titles=['<b>ground truth</b>', '<b>zero-shot TotalSegmentator</b>'])
    shown = set()
    for col, which in ((1, 'gt'), (2, 'pred')):
        for lab, (v, f) in sorted(store.meshes(scan, which).items(), key=lambda t: ORDER.index(t[0])
                                  if t[0] in ORDER else 99):
            name = NAMES.get(lab, str(lab))
            fig.add_trace(go.Mesh3d(x=v[:, 1], y=v[:, 2], z=-v[:, 0], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                    color=LABEL_HEX.get(lab, '#ffffff'), opacity=opacity, name=name, legendgroup=name,
                                    showlegend=name not in shown, hoverinfo='name',
                                    lighting=dict(ambient=0.45, diffuse=0.85, specular=0.35, roughness=0.4),
                                    lightposition=dict(x=100, y=200, z=300)), row=1, col=col)
            shown.add(name)
    axis = dict(showgrid=False, zeroline=False, showticklabels=False, title='', visible=False)
    scene = dict(bgcolor=BG, xaxis=axis, yaxis=axis, zaxis=axis, aspectmode='data',
                 camera=dict(eye=dict(x=0.2, y=-2.0, z=0.3), up=dict(x=0, y=0, z=1)))
    fig.update_layout(scene=scene, scene2=scene, paper_bgcolor=BG, font=dict(color='#cdd6f4'),
                      margin=dict(l=0, r=0, t=50, b=0), uirevision=scan,
                      legend=dict(title='level', bgcolor='#1e1e2e', bordercolor='#313244', borderwidth=1))
    return fig


# ----------------------------------------------------------------------------------------------- app
PANEL = dict(width='290px', minWidth='290px', background='#1e1e2e', padding='18px', display='flex',
             flexDirection='column', gap='9px', overflowY='auto')
LBL = dict(color='#cdd6f4', fontSize='13px', fontFamily='monospace')
HEAD = dict(color='#89b4fa', fontSize='11px', fontWeight='bold', letterSpacing='1px', textTransform='uppercase',
            margin='0')
BTN = dict(background='#313244', color='#cdd6f4', border='none', borderRadius='6px', padding='6px 10px',
           cursor='pointer', fontSize='14px')
RADIO = dict(inputStyle=dict(marginRight='6px', accentColor='#89b4fa'),
             labelStyle=dict(**LBL, display='flex', alignItems='center', marginBottom='4px'))
SORTS = {'name': 'scan name', 'dice': 'worst level-aware Dice', 'id_rate': 'worst identification',
         'n_shifted': 'most named one level off', 'n_missed': 'most missed', 'n_extra': 'most extra levels'}
TABLE_COLS = [('level', 'level'), ('status', 'status'), ('majority_label', 'named'), ('dice', 'Dice'),
              ('dice_matched', 'matched'), ('identified', 'id'), ('loc_err_mm', 'loc mm'), ('assd_mm', 'ASSD'),
              ('hd95_mm', 'HD95')]


def hd(t):
    return html.P(t, style=HEAD)


def hr():
    return html.Hr(style=dict(borderColor='#313244', margin='2px 0'))


def scan_options(store, sort, fov, errors_only):
    scans = list(store.scans)
    if fov != 'all':
        scans = [s for s in scans if store.score(s, 'fov', '') == fov]
    if errors_only:
        scans = [s for s in scans if (store.score(s, 'n_shifted', 0) or 0) + (store.score(s, 'n_missed', 0) or 0) > 0]
    if sort != 'name':
        asc = sort in ('dice', 'id_rate')
        key = (lambda s: (np.nan_to_num(store.score(s, sort), nan=9.0), s)) if asc else \
            (lambda s: (-np.nan_to_num(store.score(s, sort), nan=-1.0), s))
        scans.sort(key=key)
    opts = []
    for i, s in enumerate(scans, 1):
        d = store.score(s, 'dice')
        extra = '' if isinstance(d, float) and np.isnan(d) else f' · Dice {d:.3f} · {store.score(s, "fov", "")}'
        opts.append({'label': f'[{i}/{len(scans)}] {s}{extra}', 'value': s})
    return opts


def create_app(store):
    app = dash.Dash(__name__, title='VerSe · zero-shot TotalSegmentator')
    fovs = ['all'] + (sorted(store.scores['fov'].dropna().unique()) if 'fov' in store.scores else [])
    err_legend = [html.Div(style=dict(display='flex', alignItems='center', gap='8px'), children=[
        html.Div(style=dict(width='13px', height='13px', borderRadius='3px',
                            background='rgb({},{},{})'.format(*ERR_RGB[k].astype(int)))),
        html.Span(ERR_NAMES[k], style=LBL)]) for k in range(1, 5)]
    app.layout = html.Div(style=dict(display='flex', height='100vh', background=BG, fontFamily='sans-serif'), children=[
        html.Div(style=PANEL, children=[
            html.H1('VerSe · zero-shot TotalSegmentator', style=dict(color='#cba6f7', fontSize='16px', margin='0')),
            html.Div('raw CT, 0.7 mm; columns: ground truth | prediction | errors',
                     style={**LBL, 'color': '#6c7086', 'fontSize': '12px'}),
            hr(), hd('SCANS'),
            dcc.Dropdown(id='sort', value='name', clearable=False, style=dict(fontSize='12px'),
                         options=[{'label': f'sort: {v}', 'value': k} for k, v in SORTS.items()]),
            dcc.Dropdown(id='fov', value='all', clearable=False, style=dict(fontSize='12px'),
                         options=[{'label': f'field of view: {f}', 'value': f} for f in fovs]),
            dcc.Checklist(id='errors-only', value=[], options=[{'label': '  only scans with naming errors / misses',
                                                                 'value': 'y'}], **RADIO),
            html.Div(style=dict(display='flex', gap='6px', alignItems='center'), children=[
                html.Button('<', id='prev', n_clicks=0, style=BTN),
                dcc.Dropdown(id='scan', clearable=False, style=dict(flex=1, fontSize='12px')),
                html.Button('>', id='next', n_clicks=0, style=BTN)]),
            html.Button('reload (new scans / scores)', id='reload', n_clicks=0, style={**BTN, 'fontSize': '12px'}),
            html.Div(id='scan-info', style={**LBL, 'lineHeight': '1.55', 'fontSize': '12px'}),
            hr(), hd('VIEW'),
            dcc.RadioItems(id='mode', value='2d', **RADIO, options=[{'label': '  2D slices', 'value': '2d'},
                                                                   {'label': '  3D surfaces', 'value': '3d'}]),
            html.Div(id='slice-panel', children=[
                hd('SAGITTAL SLICE (right-left)'),
                dcc.Slider(id='sag', min=0, max=1, step=1, value=0, updatemode='drag', marks=None,
                           tooltip={'placement': 'bottom'}),
                hd('CORONAL SLICE (front-back)'),
                dcc.Slider(id='cor', min=0, max=1, step=1, value=0, updatemode='drag', marks=None,
                           tooltip={'placement': 'bottom'}),
                dcc.Checklist(id='show-ct', value=['ct'], options=[{'label': '  CT underneath', 'value': 'ct'}],
                              **RADIO)]),
            hd('MASK OPACITY'),
            dcc.Slider(id='opacity', min=0.1, max=1.0, step=0.05, value=0.55, updatemode='mouseup',
                       marks={0.1: '10%', 0.5: '50%', 1.0: '100%'}),
            hr(), hd('ERROR COLOURS'), html.Div(err_legend),
            dcc.Loading(type='circle', color='#89b4fa', children=html.Div(id='loading-target')),
        ]),
        html.Div(style=dict(flex=1, display='flex', flexDirection='column', minWidth=0), children=[
            dcc.Graph(id='viewer', style=dict(flex=1, minHeight=0), config=dict(scrollZoom=True)),
            html.Div(style=dict(height='200px', overflowY='auto', padding='0 8px 8px 8px'), children=[
                dash_table.DataTable(
                    id='vtable', columns=[{'name': n, 'id': c} for c, n in TABLE_COLS], data=[],
                    style_table=dict(minWidth='100%'), page_action='none', sort_action='native',
                    style_header=dict(backgroundColor='#313244', color='#89b4fa', fontWeight='bold',
                                      fontSize='12px', border='1px solid #45475a'),
                    style_cell=dict(backgroundColor='#1e1e2e', color='#cdd6f4', fontFamily='monospace',
                                    fontSize='12px', border='1px solid #313244', padding='2px 6px'),
                    style_data_conditional=[
                        {'if': {'filter_query': '{status} != "correct"'}, 'color': '#f38ba8'},
                        {'if': {'filter_query': '{status} = "no_ts_label"'}, 'color': '#6c7086'},
                        {'if': {'state': 'active'}, 'backgroundColor': '#45475a', 'border': '1px solid #89b4fa'}])]),
        ]),
    ])

    @app.callback(Output('scan', 'options'), Output('scan', 'value'), Output('fov', 'options'),
                  Input('sort', 'value'), Input('fov', 'value'), Input('errors-only', 'value'),
                  Input('prev', 'n_clicks'), Input('next', 'n_clicks'), Input('reload', 'n_clicks'),
                  State('scan', 'value'))
    def choose(sort, fov, errors_only, _p, _n, _r, current):
        if dash.ctx.triggered_id == 'reload':
            store.reload()
        f_opts = [{'label': f'field of view: {f}', 'value': f}
                  for f in ['all'] + (sorted(store.scores['fov'].dropna().unique()) if 'fov' in store.scores else [])]
        opts = scan_options(store, sort, fov, bool(errors_only))
        values = [o['value'] for o in opts]
        if not values:
            return opts, None, f_opts
        if current not in values:
            return opts, values[0], f_opts
        i = values.index(current)
        if dash.ctx.triggered_id == 'prev':
            i = (i - 1) % len(values)
        elif dash.ctx.triggered_id == 'next':
            i = (i + 1) % len(values)
        return opts, values[i], f_opts

    @app.callback(Output('slice-panel', 'style'), Input('mode', 'value'))
    def panels(mode):
        return dict(display='block' if mode == '2d' else 'none')

    @app.callback(Output('sag', 'max'), Output('sag', 'value'), Output('cor', 'max'), Output('cor', 'value'),
                  Output('scan-info', 'children'), Output('vtable', 'data'),
                  Input('scan', 'value'), Input('vtable', 'active_cell'), State('vtable', 'data'))
    def on_scan(scan, cell, rows):
        if not scan:
            return 1, 0, 1, 0, '', []
        v = store.volumes(scan)
        shape = v['ct'].shape
        if dash.ctx.triggered_id == 'vtable' and cell and rows:
            lab = cell.get('row_id')
            c = v['gt_c'].get(lab)
            if c is not None:
                return (shape[2] - 1, int(round(c[2])), shape[1] - 1, int(round(c[1])), dash.no_update,
                        dash.no_update)
        cs = list(v['gt_c'].values()) or [np.array(shape) / 2]
        mid = np.median(np.array(cs), axis=0)
        info = [html.Div(f'{scan} ({store.release.get(scan, "?")})'),
                html.Div(f'{shape[0]} x {shape[1]} x {shape[2]} voxels ({shape[0] * SPACING:.0f} mm long)')]
        if scan in store.scores.index:
            r = store.scores.loc[scan]
            info += [html.Div(f'ground truth {r["fov"]}: {r["top"]} - {r["bottom"]} ({int(r["n_gt"])} vertebrae)'),
                     html.Div(f'Dice {fmt(r["dice"])} · matched {fmt(r["dice_matched"])} · fg {fmt(r["fg_dice"])}'),
                     html.Div(f'identified {fmt(r["id_rate"], 2)} · one level off {int(r["n_shifted"])} · '
                              f'missed {int(r["n_missed"])}'),
                     html.Div(f'extra levels: {r["extra"] if isinstance(r["extra"], str) and r["extra"] else "none"}')]
        else:
            info.append(html.Div('not scored yet (reload later)', style=dict(color='#f9e2af')))
        data = []
        if len(store.verts):
            sub = store.verts[store.verts.scan == scan]
            for r in sub.itertuples():
                row = {'id': int(r.label)}
                for c, _ in TABLE_COLS:
                    val = getattr(r, c)
                    if isinstance(val, float):
                        val = '' if np.isnan(val) else (int(val) if c == 'identified' else round(val, 3))
                    row[c] = val
                data.append(row)
        return shape[2] - 1, int(round(mid[2])), shape[1] - 1, int(round(mid[1])), info, data

    @app.callback(Output('viewer', 'figure'), Output('loading-target', 'children'),
                  Input('scan', 'value'), Input('mode', 'value'), Input('sag', 'value'), Input('cor', 'value'),
                  Input('opacity', 'value'), Input('show-ct', 'value'))
    def draw(scan, mode, sag, cor, opacity, show_ct):
        if not scan:
            return go.Figure(layout=dict(paper_bgcolor=BG, plot_bgcolor=BG)), ''
        if mode == '3d':
            return figure_3d(store, scan, opacity), ''
        return figure_2d(store, scan, cor, sag, opacity, bool(show_ct)), ''

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=PORT)
    a = p.parse_args()
    store = Store()
    print(f'{len(store.scans)} scans with a prediction in {PRED}; {len(store.scores)} scored', flush=True)
    print(f'Ready -> http://127.0.0.1:{a.port}', flush=True)
    create_app(store).run(debug=False, host='127.0.0.1', port=a.port)


if __name__ == '__main__':
    main()
