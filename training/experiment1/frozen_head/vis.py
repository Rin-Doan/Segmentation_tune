"""Viewer for the experiment1 evaluation: the predictions of every val scan version (18 full scans + 126 cut scans) side
by side, one column per output (frozen_head.py's run: zero_shot | chain | sequential).

  uv run python vis.py                       # run 'frozen_head' (frozen_head.py) -> http://127.0.0.1:9091
  uv run python vis.py --run sequential      # another run folder of Data/segmentation/experiment1 (combine.py,
                                             # finetune.py, nnunet.py: columns = their outputs)

Reads <run>/eval/per_study.csv (scans, outputs, scores), <run>/eval/<output>/<study>.nii.gz (full scans),
<run>/eval/<output>/cut<j>/<study>.nii.gz (cut j) and <run>/eval/cuts.csv (first slice still in each cut scan), and the
CT of agg_data. Labels are class-agnostic (1 = top vertebra of the scan), and the same number has the same colour in
every column, so a numbering shift shows as a colour shift.
  2D: sagittal (top row) and coronal (bottom row) slice of every output, over the CT; in a cut scan the part above the
      cut (not in the scan) is dimmed and the cut is a red line.
  3D: one surface per vertebra; clicking a number in the legend hides / shows it in all columns.
"""
import argparse
import base64
import io
import os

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

DATA = '/home/rindoan/Documents/PhD/Data'
OUT = os.path.join(DATA, 'segmentation/experiment1')
AGG = os.path.join(DATA, 'segmentation/agg_data')
RUN = 'frozen_head'                 # frozen_head.py's default --run-name
PORT = 9091
SPACING = 0.7                       # mm, prepared volumes (axis 0 superior -> inferior, 1 anterior -> posterior,
                                    # 2 right -> left)
CT_WINDOW = (-200.0, 1000.0)        # HU shown black .. white
DIM_ABOVE_CUT = 0.3                 # CT brightness above the cut (outside the cut scan)
MESH_CACHE = 30                     # (scan, output) surfaces kept in memory

# vertebra k from the top -> colour (k = 1 first); distinct neighbours so a shift by one is visible
PALETTE = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c',
           '#fabebe', '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000', '#aaffc3']
PALETTE_RGB = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in PALETTE], dtype=np.float32)
BG = '#181825'
CUT_RGB = (255, 60, 60)


# ----------------------------------------------------------------------------------------------- data
def find_volume(folder, study):
    for ext in ('.nii', '.nii.gz'):
        p = os.path.join(folder, study + ext)
        if os.path.exists(p):
            return p
    return None


class RunData:
    """Scans, outputs, scores and cut positions of one run; volumes of the shown scan (one scan / one CT at a time)."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.eval_dir = os.path.join(run_dir, 'eval')
        df = pd.read_csv(os.path.join(self.eval_dir, 'per_study.csv'), dtype={'study_id': str})
        self.outputs = list(dict.fromkeys(df['output']))
        self.scans = list(dict.fromkeys(zip(df['study_id'], df['cut'].astype(int))))   # evaluation order
        self.scores = df.set_index(['study_id', 'cut', 'output'])
        self.first = {}
        cuts = os.path.join(self.eval_dir, 'cuts.csv')
        if os.path.exists(cuts):
            for r in pd.read_csv(cuts, dtype={'study_id': str}).itertuples():
                self.first[(r.study_id, int(r.cut))] = int(r.first_slice)
        self._ct, self._pred, self._mesh = {}, {}, {}

    def pred_path(self, output, study, cut):
        folder = os.path.join(self.eval_dir, output) if cut == 0 else os.path.join(self.eval_dir, output, f'cut{cut}')
        return os.path.join(folder, study + '.nii.gz')

    def ct(self, study):
        if study not in self._ct:
            self._ct.clear()
            img = nib.load(find_volume(os.path.join(AGG, 'images_nii'), study))
            self._ct[study] = np.asanyarray(img.dataobj).astype(np.float32)
        return self._ct[study]

    def preds(self, study, cut):
        """{output: label volume (uint8) or None when the file is missing}."""
        key = (study, cut)
        if key not in self._pred:
            self._pred.clear()
            vols = {}
            for o in self.outputs:
                p = self.pred_path(o, study, cut)
                vols[o] = np.asanyarray(nib.load(p).dataobj).astype(np.uint8) if os.path.exists(p) else None
            self._pred[key] = vols
        return self._pred[key]

    def meshes(self, study, cut, output):
        """{label: (vertices in mm (axis 0, 1, 2), faces)} of one output of one scan."""
        key = (study, cut, output)
        if key not in self._mesh:
            if len(self._mesh) >= MESH_CACHE:
                self._mesh.pop(next(iter(self._mesh)))
            vol = self.preds(study, cut)[output]
            out = {}
            if vol is not None:
                for lab, box in enumerate(ndimage.find_objects(vol), 1):
                    if box is None:
                        continue
                    sub = np.pad(vol[box] == lab, 1).astype(np.uint8)
                    if sub.sum() < 50:
                        continue
                    v, f, _, _ = measure.marching_cubes(sub, 0.5, step_size=2)
                    v = (v + np.array([s.start - 1 for s in box])) * SPACING
                    out[lab] = (v, f)
            self._mesh[key] = out
        return self._mesh[key]

    def centre(self, study, cut):
        """(coronal index on axis 1, sagittal index on axis 2) through the spine of the first output."""
        vol = next((v for v in self.preds(study, cut).values() if v is not None and v.any()), None)
        shape = self.ct(study).shape
        if vol is None:
            return shape[1] // 2, shape[2] // 2
        c = ndimage.center_of_mass(vol[::2, ::2, ::2] > 0)
        return int(round(c[1] * 2)), int(round(c[2] * 2))


def scan_label(study, cut):
    if cut == 0:
        return f'{study} · full scan'
    return f'{study} · cut {cut} (ends between vertebra {cut} and {cut + 1})'


def title(data, study, cut, output):
    try:
        r = data.scores.loc[(study, cut, output)]
    except KeyError:
        return f'<b>{output}</b>'
    top = '' if int(r['top_ok']) else ' · <span style="color:#f38ba8">top wrong</span>'
    return (f'<b>{output}</b><br>ordered {r["dice_ordered"]:.3f} · matched {r["dice_matched"]:.3f} · '
            f'{int(r["n_pred"])} / {int(r["n_gt"])} vertebrae{top}')


# ----------------------------------------------------------------------------------------------- 2D
def render(ct2d, lab2d, first_row, opacity, show_ct):
    """CT slice (rows = axis 0, superior at the top) + labels -> RGB uint8."""
    if show_ct:
        lo, hi = CT_WINDOW
        g = np.clip((ct2d - lo) / (hi - lo), 0, 1) * 255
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
    preds = data.preds(study, cut)
    first = data.first.get((study, cut), 0)
    cor_idx = int(np.clip(cor_idx or 0, 0, ct.shape[1] - 1))
    sag_idx = int(np.clip(sag_idx or 0, 0, ct.shape[2] - 1))
    n = len(data.outputs)
    fig = make_subplots(rows=2, cols=n, horizontal_spacing=0.01, vertical_spacing=0.03,
                        subplot_titles=[title(data, study, cut, o) for o in data.outputs] + [''] * n)
    for col, o in enumerate(data.outputs, 1):
        vol = preds[o]
        for row, (c2d, l2d) in enumerate([(ct[:, :, sag_idx], None if vol is None else vol[:, :, sag_idx]),
                                          (ct[:, cor_idx, :], None if vol is None else vol[:, cor_idx, :])], 1):
            if l2d is None:
                l2d = np.zeros(c2d.shape, np.uint8)
            fig.add_trace(go.Image(source=png_uri(render(c2d, l2d, first, opacity, show_ct)), hoverinfo='skip'),
                          row=row, col=col)
        if vol is None:
            fig.add_annotation(text='prediction file missing', showarrow=False, font=dict(color='#f38ba8'),
                               xref=f'x{col if col > 1 else ""} domain', yref=f'y{col if col > 1 else ""} domain',
                               x=0.5, y=0.5)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(title_text='sagittal', row=1, col=1)
    fig.update_yaxes(title_text='coronal', row=2, col=1)
    fig.update_annotations(font_size=12)
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color='#cdd6f4'), margin=dict(l=30, r=5, t=60, b=5),
                      uirevision=f'{study}-{cut}')
    return fig


# ----------------------------------------------------------------------------------------------- 3D
def figure_3d(data, study, cut, opacity):
    n = len(data.outputs)
    fig = make_subplots(rows=1, cols=n, specs=[[{'type': 'scene'}] * n], horizontal_spacing=0.005,
                        subplot_titles=[title(data, study, cut, o) for o in data.outputs])
    shown = set()
    for col, o in enumerate(data.outputs, 1):
        for lab, (v, f) in sorted(data.meshes(study, cut, o).items()):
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
                      uirevision=f'{study}-{cut}')
    return fig


# ----------------------------------------------------------------------------------------------- app
PANEL = dict(width='270px', minWidth='270px', background='#1e1e2e', padding='20px', display='flex',
             flexDirection='column', gap='10px', overflowY='auto')
LBL = dict(color='#cdd6f4', fontSize='13px', fontFamily='monospace')
HEAD = dict(color='#89b4fa', fontSize='11px', fontWeight='bold', letterSpacing='1px', textTransform='uppercase',
            margin='0')
NAV_BTN = dict(background='#313244', color='#cdd6f4', border='none', borderRadius='6px', padding='6px 10px',
               cursor='pointer', fontSize='14px')
RADIO = dict(inputStyle=dict(marginRight='6px', accentColor='#89b4fa'),
             labelStyle=dict(**LBL, display='flex', alignItems='center', marginBottom='5px'))


def hd(txt):
    return html.P(txt, style=HEAD)


def hr():
    return html.Hr(style=dict(borderColor='#313244', margin='2px 0'))


def scan_options(data, which):
    keep = [(s, c) for s, c in data.scans if which == 'all' or (which == 'full') == (c == 0)]
    return [{'label': f'[{i}/{len(keep)}] {scan_label(s, c)}', 'value': f'{s}|{c}'} for i, (s, c) in enumerate(keep, 1)]


def parse(value):
    s, c = value.split('|')
    return s, int(c)


def create_app(data, run_name):
    opts = scan_options(data, 'all')
    n_full = sum(c == 0 for _, c in data.scans)
    app = dash.Dash(__name__, title=f'Experiment 1 · {run_name}')
    legend = [html.Div(style=dict(display='flex', alignItems='center', gap='8px', marginBottom='4px'), children=[
        html.Div(style=dict(width='13px', height='13px', borderRadius='3px', background=PALETTE[k], flexShrink='0')),
        html.Span(f'vertebra {k + 1} from the top', style=LBL)]) for k in range(12)]
    app.layout = html.Div(style=dict(display='flex', height='100vh', background=BG, fontFamily='sans-serif'), children=[
        html.Div(style=PANEL, children=[
            html.H1('Experiment 1 viewer', style=dict(color='#cba6f7', fontSize='16px', fontWeight='bold',
                                                       margin='0 0 4px 0')),
            html.Div(f'run: {run_name} · columns: {" | ".join(data.outputs)}', style={**LBL, 'color': '#6c7086'}),
            hr(),
            hd('SCANS'),
            dcc.RadioItems(id='which', value='all', **RADIO, options=[
                {'label': f'  all ({len(data.scans)})', 'value': 'all'},
                {'label': f'  full scans ({n_full})', 'value': 'full'},
                {'label': f'  cut scans ({len(data.scans) - n_full})', 'value': 'cut'}]),
            html.Div(style=dict(display='flex', gap='6px', alignItems='center'), children=[
                html.Button('<', id='prev', n_clicks=0, style=NAV_BTN),
                dcc.Dropdown(id='scan', options=opts, value=opts[0]['value'] if opts else None, clearable=False,
                             style=dict(flex=1, fontSize='12px')),
                html.Button('>', id='next', n_clicks=0, style=NAV_BTN)]),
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
            dcc.Graph(id='viewer', style=dict(flex=1, height='100%'), config=dict(scrollZoom=True))]),
    ])

    @app.callback(Output('scan', 'options'), Output('scan', 'value'),
                  Input('which', 'value'), Input('prev', 'n_clicks'), Input('next', 'n_clicks'),
                  State('scan', 'value'))
    def choose(which, _p, _n, current):
        options = scan_options(data, which)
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
                  Output('scan-info', 'children'), Input('scan', 'value'))
    def on_scan(value):
        if not value:
            return 1, 0, 1, 0, ''
        study, cut = parse(value)
        shape = data.ct(study).shape
        cor, sag = data.centre(study, cut)
        first = data.first.get((study, cut), 0)
        info = [html.Div(f'study {study}'),
                html.Div('full scan' if cut == 0 else f'cut {cut}: the scan ends halfway between vertebra {cut} and '
                         f'{cut + 1}; {first} of {shape[0]} slices removed (dimmed, red line)')]
        if cut and (study, cut) not in data.first:
            info.append(html.Div('no cuts.csv: cut position not shown', style=dict(color='#f38ba8')))
        return shape[2] - 1, sag, shape[1] - 1, cor, info

    @app.callback(Output('viewer', 'figure'), Output('loading-target', 'children'),
                  Input('scan', 'value'), Input('mode', 'value'), Input('sag', 'value'), Input('cor', 'value'),
                  Input('opacity', 'value'), Input('show-ct', 'value'))
    def draw(value, mode, sag, cor, opacity, show_ct):
        if not value:
            return go.Figure(), ''
        study, cut = parse(value)
        if mode == '3d':
            return figure_3d(data, study, cut, opacity), ''
        return figure_2d(data, study, cut, cor, sag, opacity, bool(show_ct)), ''

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', default=RUN, help=f'run folder in {OUT} (default {RUN})')
    p.add_argument('--port', type=int, default=PORT)
    args = p.parse_args()
    run_dir = os.path.join(OUT, args.run)
    if not os.path.exists(os.path.join(run_dir, 'eval', 'per_study.csv')):
        p.error(f'no evaluation in {run_dir} (eval/per_study.csv)')
    data = RunData(run_dir)
    missing = sum(not os.path.exists(data.pred_path(o, s, c)) for s, c in data.scans for o in data.outputs)
    print(f'{run_dir}: {len(data.scans)} scans x {len(data.outputs)} outputs ({", ".join(data.outputs)}), '
          f'{missing} prediction files missing', flush=True)
    print(f'Ready -> http://127.0.0.1:{args.port}', flush=True)
    create_app(data, args.run).run(debug=False, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
