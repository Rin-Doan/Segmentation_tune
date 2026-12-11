"""Step-by-step picture of the chain inference of experiment 1 (combine.py, run 'sequential') for one study.

For every scan version (cut 0 = the full scan; cut j = the scan ends halfway between vertebra j and j + 1, as in the
evaluation) it reruns combine.predict with a trace and writes to <out>/<study>/cut<j>/:
  0_start.png       step 0: TotalSegmentator labels, the start candidates (piece centroids) and the start C_1
  step_<k>.png      chain step k, sagittal (top) and coronal (bottom) slices through the query point:
                      1 window    the 128^3 input window at the query C_k (dashed: where it would be without the clamp
                                  at the volume border), the previous mask M_(k-1) given to the decoder, GT outlines
                      2 guides    cosine similarity of the frozen encoder features with the features at C_k (a guide of
                                  the decoder's last stage; colours stretched 2nd..98th percentile) + M_(k-1)
                      3 mask      P(vertebra k), M_k = P >= 0.5 and its centroid, the ground-truth vertebra it overlaps most
                      4 position  the position head's next-centroid heatmap (max over the slice axis), its soft-argmax
                                  C_(k+1)^pred, the ground-truth centroid of the next vertebra
                      5 provis.   second pass at C_(k+1)^pred (previous mask = M_k): provisional mask and its centroid,
                                  C_(k+1) = ALPHA * centroid(provisional) + (1 - ALPHA) * C_(k+1)^pred = next query
  overview.png      the whole scan: every window, the query points, mask centroids, predicted / final next points,
                    the chain's vertebrae; + the step table
  outputs.png       ground truth vs zero_shot / chain / sequential at 1.5 mm, ordered Dice per vertebra
  steps.csv         the numbers of every step (voxel coordinates z, y, x; errors in mm)
Coordinates: 1.5 mm voxels of the volume the chain sees, in TotalSegmentator orientation (axis 0 inferior -> superior;
scans with a side < 128 voxels are padded with air as in predict). The trace repeats combine.follow line by line; the
run checks its outputs against combine.predict and against the saved 0.7 mm evaluation predictions.

Run (GPU; one GPU job at a time on the Spark), from this folder:
  systemd-run --user --scope -p MemoryMax=64G -p MemorySwapMax=0 uv run debug_inference.py [--study ID] [--cuts 0 2]
"""
import argparse
import csv
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'training', 'experiment1', 'combine')))
import combine as C  # noqa: E402

STUDY = '1.2.826.0.1.3680043.15206'
MARGIN = 10                                   # voxels shown around a window
HU = (-150, 1300)                             # display window
COL = dict(roi='#ffd400', query='#ff2d2d', prev='#00e5ff', mask='#ff8c00', gt='#39d353', gt_other='#bbbbbb',
           pred='#ffd400', prov='#ff4dff', nextq='#00e5ff', mcen='#ffffff')
LAB = plt.get_cmap('tab20')


# ----------------------------------------------------------------------------------------------- traced inference
def window_pass(model, ctp, point, prev_full):
    """combine.vertebra_pass (same operations, same result) + what the decoder's last stage was given."""
    pshape = ctp.shape
    start = [min(max(int(round(float(point[d]))) - C.PATCH // 2, 0), pshape[d] - C.PATCH) for d in range(3)]
    sl = tuple(slice(s, s + C.PATCH) for s in start)
    off = torch.tensor(start, dtype=torch.float32, device=ctp.device)
    prev_w = prev_full[sl][None, None].float()
    with torch.autocast('cuda', dtype=C.amp()):
        skips = model.encode(ctp[sl][None, None])
        seg, pos = model.vertebra(skips, (point - off)[None], prev_w)
        g = C.guides((point - off)[None], prev_w, skips)[-1]            # finest stage: heatmap, previous mask, distance
        sim = C.query_similarity(skips[0], g[:, :1].to(skips[0].dtype))
    q = torch.sigmoid(seg.float())[0]
    nxt = C.soft_argmax(pos.float())[0] + off
    heat = torch.softmax(pos.float()[0].reshape(-1), 0).reshape(pos.shape[1:])
    marg = [heat.sum(dims) for dims in ((1, 2), (0, 2), (0, 1))]
    ar = torch.arange(C.PATCH, device=heat.device, dtype=torch.float32)
    var = sum(float((m * (ar - (m * ar).sum()) ** 2).sum()) for m in marg)
    unclamped = [int(round(float(point[d]))) - C.PATCH // 2 for d in range(3)]
    return dict(sl=sl, start=np.array(start), unclamped=np.array(unclamped), q=q, nxt=nxt,
                spread=math.sqrt(var) * C.TS_SPACING,
                pos=(heat / heat.max()).half().cpu().numpy(), sim=sim[0, 0].float().half().cpu().numpy(),
                qa=q.half().cpu().numpy())


def full_mask(m, sl, pshape):
    out = np.zeros(pshape, bool)
    out[sl] = m.cpu().numpy()
    return out


def follow_traced(model, ctp, start):
    """combine.follow with a record of every step."""
    pshape = ctp.shape
    dev = ctp.device
    owner = torch.full(pshape, -1, dtype=torch.int16, device=dev)
    best = torch.zeros(pshape, device=dev)
    prev = torch.zeros(pshape, dtype=torch.bool, device=dev)
    limit = torch.tensor(pshape, device=dev) - 1
    chain, steps = [], []
    c = torch.tensor(start, dtype=torch.float32, device=dev)
    for i in range(C.MAX_VERTEBRAE):
        a = window_pass(model, ctp, c, prev)
        sl, q, nxt = a['sl'], a['q'], a['nxt']
        m = q >= 0.5
        n = int(m.sum())
        dup = int((m & (owner[sl] >= 0)).sum())
        off = torch.tensor(a['start'], dtype=torch.float32, device=dev)
        rec = dict(i=i, query=c.cpu().numpy(), a=a, n=n, dup=dup, prev=prev.cpu().numpy(),
                   mask=full_mask(m, sl, pshape), nxt=nxt.cpu().numpy(), stop='', kept=False,
                   centroid=(torch.nonzero(m).float().mean(0) + off).cpu().numpy() if n else None)
        steps.append(rec)
        if n < C.MIN_VERT_VOX:
            rec['stop'] = f'mask {n} < {C.MIN_VERT_VOX} vox'
            break
        if dup > 0.5 * n:
            rec['stop'] = f'{dup} of {n} mask vox already segmented'
            break
        o, b = owner[sl], best[sl]
        claim = m & (q > b)
        o[claim] = i
        b[claim] = q[claim]
        chain.append({'sl': sl, 'centroid': torch.nonzero(m).float().mean(0) + off})
        rec['kept'] = True
        prev = torch.zeros_like(prev)
        prev[sl] = m
        if bool(((nxt < 0) | (nxt > limit)).any()):
            rec['stop'] = 'C_next^pred outside the scan'
            break
        b2 = window_pass(model, ctp, nxt, prev)
        m2 = (b2['q'] >= 0.5) & ~prev[b2['sl']]
        rec.update(prov=b2, prov_n=int(m2.sum()), prov_mask=full_mask(m2, b2['sl'], pshape))
        if int(m2.sum()) < C.MIN_VERT_VOX:
            rec['stop'] = f'provisional mask {int(m2.sum())} < {C.MIN_VERT_VOX} vox'
            break
        off2 = torch.tensor(b2['start'], dtype=torch.float32, device=dev)
        pc = torch.nonzero(m2).float().mean(0) + off2
        c = C.ALPHA * pc + (1 - C.ALPHA) * nxt
        rec.update(prov_centroid=pc.cpu().numpy(), next_query=c.cpu().numpy())
    return chain, owner, best, steps


@torch.no_grad()
def trace(model, ct):
    """combine.predict with a trace -> dict (padded volume, TotalSegmentator labels, start candidates, steps, outputs
    on the padded grid, padding)."""
    shape = ct.shape
    pad = [max(C.PATCH - s, 0) for s in shape]
    lo = [p // 2 for p in pad]
    ctp = F.pad(ct.float(), (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]), value=C.AIR)
    p_ts = C.ts_probs(model, ctp)
    starts = C.start_points(p_ts)
    chain, owner, best, steps, tried = [], None, None, [], 0
    for start in starts[:C.START_TRIES]:
        tried += 1
        chain, owner, best, steps = follow_traced(model, ctp, start)
        if chain:
            break
    outs = {'zero_shot': C.top_first(p_ts)}
    if chain:
        outs['chain'] = C.chain_instances(owner, best, len(chain))
        outs['sequential'] = C.sequential_instances(p_ts, owner, best, len(chain))
    else:
        outs['chain'] = torch.ones((1,) + tuple(ctp.shape), device=ctp.device)
        outs['sequential'] = outs['zero_shot']
    crop = (slice(None),) + tuple(slice(lo[d], lo[d] + shape[d]) for d in range(3))
    return dict(ct=ctp.cpu().numpy() * C.CT_STD + C.CT_MEAN, ts=p_ts.argmax(0).cpu().numpy().astype(np.uint8),
                starts=starts, tried=tried, steps=steps, n_chain=len(chain),
                owner=owner.cpu().numpy() if owner is not None else None,
                outs={k: v[crop] for k, v in outs.items()}, lo=lo, shape=tuple(shape))


# ----------------------------------------------------------------------------------------------- ground truth helpers
def gt_padded(st, top, lo, pshape):
    gt, optional = C.truth_15(st, top)
    out = np.zeros(pshape, np.uint8)
    out[tuple(slice(lo[d], lo[d] + gt.shape[d]) for d in range(3))] = gt
    return out, gt, optional


def centroids(lab):
    out = {}
    for k in range(1, int(lab.max()) + 1):
        idx = np.argwhere(lab == k)
        if len(idx):
            out[k] = idx.mean(0)
    return out


def best_match(mask, gt):
    """Ground-truth vertebra overlapping the mask most and its Dice."""
    if not mask.any():
        return 0, 0.0
    cnt = np.bincount(gt[mask].astype(np.int64), minlength=int(gt.max()) + 1)
    cnt[0] = 0
    k = int(cnt.argmax())
    if cnt[k] == 0:
        return 0, 0.0
    return k, 2 * cnt[k] / (mask.sum() + (gt == k).sum())


def composition(mask, gt, kg):
    """'g2 80%, g1 12%, bg 8%' (where the mask lies, largest first) and the fraction of GT vertebra kg it covers."""
    if not mask.any():
        return '', 0.0
    cnt = np.bincount(gt[mask].astype(np.int64), minlength=int(gt.max()) + 1)
    parts = [(c / mask.sum(), 'bg' if k == 0 else f'g{k}') for k, c in enumerate(cnt) if c]
    text = ', '.join(f'{n} {f:.0%}' for f, n in sorted(parts, reverse=True)[:3])
    return text, (cnt[kg] / max((gt == kg).sum(), 1)) if kg else 0.0


def mm(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) * C.TS_SPACING) if a is not None and b is not None else np.nan


# ----------------------------------------------------------------------------------------------- drawing helpers
def plane2d(vol, plane, idx):
    """Sagittal: (z, y) at x = idx; coronal: (z, x) at y = idx."""
    return vol[:, :, idx] if plane == 'sag' else vol[:, idx, :]


def win2d(w, start, plane, idx, pshape, mip=False):
    """A window array (128^3 at `start`) on the full plane (NaN outside the window). mip: max over the slice axis."""
    ax = 2 if plane == 'sag' else 1
    out = np.full((pshape[0], pshape[1] if plane == 'sag' else pshape[2]), np.nan, np.float32)
    local = idx - start[ax]
    if mip:
        img = w.max(ax).astype(np.float32)
    elif 0 <= local < C.PATCH:
        img = (w[:, :, local] if plane == 'sag' else w[:, local, :]).astype(np.float32)
    else:
        return out
    c = start[1] if plane == 'sag' else start[2]
    out[start[0]:start[0] + C.PATCH, c:c + C.PATCH] = img
    return out


def xy(p, plane):
    """Volume point (z, y, x) -> plot coordinates (horizontal, vertical)."""
    return (p[1], p[0]) if plane == 'sag' else (p[2], p[0])


def show_ct(ax, ct, plane, idx):
    ax.imshow(plane2d(ct, plane, idx), cmap='gray', vmin=HU[0], vmax=HU[1], origin='lower', interpolation='nearest')


def contour(ax, mask2d, color, lw=1.2, ls='-'):
    if mask2d.any() and not mask2d.all():
        ax.contour(mask2d.astype(np.float32), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def rect(ax, start, plane, color, ls='-', lw=1.5):
    h = start[1] if plane == 'sag' else start[2]
    ax.add_patch(Rectangle((h - 0.5, start[0] - 0.5), C.PATCH, C.PATCH, fill=False, ec=color, ls=ls, lw=lw))


def point(ax, p, plane, marker, color, size=110, label=None):
    if p is None:
        return
    h, v = xy(p, plane)
    ec = None if marker in ('x', '+') else 'black'
    ax.scatter([h], [v], marker=marker, s=size, c=color, edgecolors=ec, linewidths=0.8, zorder=5)
    if label:
        ax.annotate(label, (h, v), xytext=(4, 4), textcoords='offset points', color=color, fontsize=7, zorder=6)


def frame(ax, start, plane, pshape, margin=MARGIN):
    """Zoom on a window (+ margin), orientation: superior up, anterior / patient right on the left."""
    h = start[1] if plane == 'sag' else start[2]
    nh = pshape[1] if plane == 'sag' else pshape[2]
    ax.set_xlim(min(h + C.PATCH + margin, nh) - 0.5, max(h - margin, 0) - 0.5)
    ax.set_ylim(max(start[0] - margin, 0) - 0.5, min(start[0] + C.PATCH + margin, pshape[0]) - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def scan_box(ax, lo, shape, plane):
    """Dashed grey: the real scan (the rest is air padding)."""
    h0, nh = (lo[1], shape[1]) if plane == 'sag' else (lo[2], shape[2])
    ax.add_patch(Rectangle((h0 - 0.5, lo[0] - 0.5), nh, shape[0], fill=False, ec='#888888', ls=':', lw=1))


def gt_outlines(ax, gt, plane, idx, cen, highlight=0, numbers=True):
    g2 = plane2d(gt, plane, idx)
    for k in np.unique(g2):
        if k:
            contour(ax, g2 == k, COL['gt'] if k == highlight else COL['gt_other'], lw=1.2 if k == highlight else 0.5)
    if numbers:
        for k, c in cen.items():
            h, v = xy(c, plane)
            ax.text(h, v, f'g{k}', color=COL['gt'] if k == highlight else '#dddddd', fontsize=7, ha='center',
                    va='center', zorder=4)


def label_overlay(ax, lab2d, alpha=0.45):
    rgba = np.zeros(lab2d.shape + (4,))
    for k in np.unique(lab2d):
        if k:
            rgba[lab2d == k] = (*LAB((k - 1) % 20)[:3], alpha)
    ax.imshow(rgba, origin='lower', interpolation='nearest')


def tag(ax, plane):
    a, b = ('A', 'P') if plane == 'sag' else ('R', 'L')
    ax.text(0.01, 0.01, a, transform=ax.transAxes, color='w', fontsize=8, va='bottom', ha='left')
    ax.text(0.99, 0.01, b, transform=ax.transAxes, color='w', fontsize=8, va='bottom', ha='right')


# ----------------------------------------------------------------------------------------------- figures
def fig_start(tr, gt, cen, path, title):
    pshape = tr['ct'].shape
    st0 = tr['starts']
    spine = np.argwhere(gt > 0) if gt.any() else np.argwhere(tr['ts'] > 0)
    xs, ys = int(np.median(spine[:, 2])), int(np.median(spine[:, 1]))
    fig, axes = plt.subplots(1, 4, figsize=(15, 6.5))
    for col, (plane, idx, what) in enumerate([('sag', xs, 'ts'), ('cor', ys, 'ts'), ('sag', xs, 'gt'), ('cor', ys, 'gt')]):
        ax = axes[col]
        show_ct(ax, tr['ct'], plane, idx)
        label_overlay(ax, plane2d(tr['ts'] if what == 'ts' else gt, plane, idx))
        for n, s in enumerate(st0):
            point(ax, s, plane, 'o', '#ffffff', 25, label=str(n + 1) if what == 'ts' else None)
        if st0:
            point(ax, st0[tr['tried'] - 1], plane, 'X', COL['query'], 160, label='C_1')
        if what == 'gt':
            for k, c in cen.items():
                h, v = xy(c, plane)
                ax.text(h, v, f'g{k}', color='w', fontsize=7, ha='center', va='center')
        scan_box(ax, tr['lo'], tr['shape'], plane)
        ax.set_xlim((pshape[1] if plane == 'sag' else pshape[2]) - 0.5, -0.5)
        ax.set_ylim(-0.5, pshape[0] - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        tag(ax, plane)
        ax.set_title(f'{"TotalSegmentator (27 classes)" if what == "ts" else "ground truth (1 = top)"}\n'
                     f'{"sagittal x" if plane == "sag" else "coronal y"} = {idx}', fontsize=9)
    fig.suptitle(f'{title}\nstep 0: TotalSegmentator pieces -> start candidates (white, most superior first); '
                 f'the chain starts at C_1 = centroid of candidate {tr["tried"]}', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fmt(v):
    return '(' + ', '.join(f'{int(round(float(x)))}' for x in v) + ')'


def zoom(ax, plane, pshape, masks=(), points=(), margin=12, min_size=56):
    """Zoom on the 3-D bounding box of masks and points (+ margin, at least min_size voxels), same orientation as
    frame."""
    hd = 1 if plane == 'sag' else 2
    lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    for m in masks:
        if m is not None and m.any():
            idx = np.argwhere(m)
            lo = np.minimum(lo, [idx[:, 0].min(), idx[:, hd].min()])
            hi = np.maximum(hi, [idx[:, 0].max(), idx[:, hd].max()])
    for p in points:
        if p is not None:
            lo = np.minimum(lo, [p[0], p[hd]])
            hi = np.maximum(hi, [p[0], p[hd]])
    lim = [pshape[0], pshape[hd]]
    out = []
    for d in range(2):
        a, b = lo[d] - margin, hi[d] + margin
        if b - a < min_size:
            c = (a + b) / 2
            a, b = c - min_size / 2, c + min_size / 2
        out.append((max(a, 0) - 0.5, min(b, lim[d] - 1) + 0.5))
    ax.set_ylim(*out[0])
    ax.set_xlim(out[1][1], out[1][0])
    ax.set_xticks([])
    ax.set_yticks([])


def fig_step(tr, rec, gt, cen, path, title):
    pshape = tr['ct'].shape
    k = rec['i'] + 1
    a = rec['a']
    kg, dice = best_match(rec['mask'], gt)
    gnext = cen.get(kg + 1) if kg else None
    gmask = (gt == kg) if kg else None
    has_prov = 'prov' in rec
    offset = a['unclamped'] - a['start']
    fig, axes = plt.subplots(2, 5, figsize=(21, 10.5), layout='constrained')
    for r, plane in enumerate(['sag', 'cor']):
        idx = int(round(rec['query'][2 if plane == 'sag' else 1]))
        where = f'{"sagittal x" if plane == "sag" else "coronal y"} = {idx}'
        near = dict(masks=(rec['mask'], gmask, rec['prev'] if k > 1 else None), points=(rec['query'], rec['nxt'], gnext))
        # 1 ROI + query + previous mask
        ax = axes[r, 0]
        show_ct(ax, tr['ct'], plane, idx)
        gt_outlines(ax, gt, plane, idx, cen, highlight=kg)
        contour(ax, plane2d(rec['prev'], plane, idx), COL['prev'], lw=1.5)
        scan_box(ax, tr['lo'], tr['shape'], plane)
        rect(ax, a['start'], plane, COL['roi'], lw=2)
        if offset.any():
            rect(ax, a['unclamped'], plane, COL['roi'], ls='--', lw=1)
        point(ax, rec['query'], plane, 'X', COL['query'])
        frame(ax, a['start'], plane, pshape, margin=MARGIN + int(np.abs(offset).max()))
        ax.set_title(f'1 input window 128³ from {fmt(a["start"])}\n'
                     + (f'query is {fmt(offset)} vox from its centre (clamped)' if offset.any()
                        else f'centred on the query C_{k}') + f'\n{where}', fontsize=8.5)
        # 2 guides: cosine similarity + previous mask
        ax = axes[r, 1]
        show_ct(ax, tr['ct'], plane, idx)
        lo_hi = np.percentile(a['sim'].astype(np.float32), [2, 98])
        ax.imshow(win2d(a['sim'], a['start'], plane, idx, pshape), cmap='viridis', vmin=lo_hi[0], vmax=lo_hi[1],
                  alpha=0.85, origin='lower', interpolation='nearest')
        contour(ax, plane2d(rec['prev'], plane, idx), COL['prev'], lw=1.5)
        point(ax, rec['query'], plane, 'X', COL['query'])
        zoom(ax, plane, pshape, **near)
        ax.set_title(f'2 guides: cosine similarity of encoder features to C_{k}\n({lo_hi[0]:.2f} dark .. '
                     f'{lo_hi[1]:.2f} yellow) + previous mask M_{k - 1}' + ('' if k > 1 else ' (none)'), fontsize=8.5)
        # 3 mask
        ax = axes[r, 2]
        show_ct(ax, tr['ct'], plane, idx)
        q2 = win2d(a['qa'], a['start'], plane, idx, pshape)
        ax.imshow(np.ma.masked_where(~(q2 > 0.05), q2), cmap='inferno', vmin=0, vmax=1, alpha=0.5, origin='lower',
                  interpolation='nearest')
        if kg:
            contour(ax, plane2d(gmask, plane, idx), COL['gt'], lw=1.5)
        contour(ax, plane2d(rec['mask'], plane, idx), COL['mask'], lw=1.5)
        point(ax, rec['centroid'], plane, 'o', COL['mcen'], 70)
        point(ax, rec['query'], plane, 'X', COL['query'], 70)
        zoom(ax, plane, pshape, **near)
        comp, cover = composition(rec['mask'], gt, kg)
        ax.set_title(f'3 P(vertebra {k}) (inferno); M_{k} = P >= 0.5: {rec["n"]} vox'
                     + (f', {rec["dup"]} already segmented' if rec['dup'] else '') + f'\nM_{k} lies on {comp}\n'
                     + (f'best GT g{kg}: Dice {dice:.3f}, covers {cover:.0%} of it' if kg else 'no ground-truth overlap'),
                     fontsize=8.5)
        # 4 position head
        ax = axes[r, 3]
        show_ct(ax, tr['ct'], plane, idx)
        hp = win2d(a['pos'], a['start'], plane, idx, pshape, mip=True)
        ax.imshow(np.ma.masked_where(~(hp > 0.02), hp), cmap='hot', vmin=0, vmax=1, alpha=0.7, origin='lower',
                  interpolation='nearest')
        contour(ax, plane2d(rec['mask'], plane, idx), COL['mask'], lw=1)
        point(ax, gnext, plane, 'P', COL['gt'], 130)
        point(ax, rec['nxt'], plane, 'X', COL['pred'], 110)
        zoom(ax, plane, pshape, **near)
        err = mm(rec['nxt'], gnext)
        ax.set_title(f'4 position head: next-centroid heatmap (max over {"x" if plane == "sag" else "y"})\n'
                     f'spread {a["spread"]:.0f} mm; soft-argmax C_{k + 1}^pred'
                     + (f', {err:.1f} mm from GT g{kg + 1}' if not np.isnan(err) else ' (no GT vertebra below)'),
                     fontsize=8.5)
        # 5 provisional pass
        ax = axes[r, 4]
        if has_prov:
            b = rec['prov']
            idx2 = int(round(rec['nxt'][2 if plane == 'sag' else 1]))
            show_ct(ax, tr['ct'], plane, idx2)
            gt_outlines(ax, gt, plane, idx2, {}, highlight=kg + 1, numbers=False)
            contour(ax, plane2d(rec['mask'], plane, idx2), COL['mask'], lw=1)
            contour(ax, plane2d(rec['prov_mask'], plane, idx2), COL['prov'], lw=1.5)
            rect(ax, b['start'], plane, COL['roi'])
            point(ax, gnext, plane, 'P', COL['gt'], 130)
            point(ax, rec['nxt'], plane, 'X', COL['pred'], 90)
            point(ax, rec.get('prov_centroid'), plane, 'o', COL['prov'], 70)
            point(ax, rec.get('next_query'), plane, '*', COL['nextq'], 240)
            zoom(ax, plane, pshape, masks=(rec['prov_mask'],),
                 points=(rec['nxt'], rec.get('next_query'), gnext))
            err2 = mm(rec.get('next_query'), gnext)
            ax.set_title(f'5 provisional pass at C_{k + 1}^pred ({"sagittal x" if plane == "sag" else "coronal y"} = '
                         f'{idx2}): {rec["prov_n"]} vox\n'
                         + (f'next query C_{k + 1} = ½ its centroid + ½ C_{k + 1}^pred'
                            + (f', {err2:.1f} mm from GT' if not np.isnan(err2) else '')
                            if 'next_query' in rec else 'no next query'), fontsize=8.5)
        else:
            ax.set_facecolor('#222222')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, 'no provisional pass:\n' + rec['stop'], color='w', ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
        for ax in axes[r]:
            tag(ax, plane)
    handles = [Line2D([], [], color=COL['roi'], lw=2, label='input window (128³)'),
               Line2D([], [], color=COL['roi'], lw=1, ls='--', label='window without clamp'),
               Line2D([], [], color='#888888', lw=1, ls=':', label='scan border (outside = air padding)'),
               Line2D([], [], color=COL['prev'], lw=1.5, label=f'M_{k - 1} (previous mask, input)'),
               Line2D([], [], color=COL['mask'], lw=1.5, label=f'M_{k} (this step)'),
               Line2D([], [], color=COL['gt'], lw=1.5, label='GT vertebra (matched / next)'),
               Line2D([], [], color=COL['gt_other'], lw=0.6, label='other GT vertebrae'),
               Line2D([], [], color=COL['prov'], lw=1.5, label='provisional mask'),
               Line2D([], [], marker='X', color=COL['query'], mec='k', ls='', ms=9, label=f'query C_{k}'),
               Line2D([], [], marker='o', color=COL['mcen'], mec='k', ls='', ms=8, label=f'centroid of M_{k}'),
               Line2D([], [], marker='X', color=COL['pred'], mec='k', ls='', ms=9, label=f'C_{k + 1}^pred'),
               Line2D([], [], marker='o', color=COL['prov'], mec='k', ls='', ms=8, label='provisional centroid'),
               Line2D([], [], marker='*', color=COL['nextq'], mec='k', ls='', ms=13, label=f'C_{k + 1} = next query'),
               Line2D([], [], marker='P', color=COL['gt'], mec='k', ls='', ms=9, label='GT centroid, next vertebra')]
    fig.legend(handles=handles, loc='outside lower center', ncol=7, fontsize=8.5, frameon=False)
    if rec['stop']:
        head = f'chain step {k}: STOP, {rec["stop"]}' + ('' if rec['kept'] else f' (vertebra {k} not kept)')
    else:
        head = f'chain step {k}'
    fig.suptitle(f'{title}\n{head}', fontsize=11, color='#c00000' if rec['stop'] else 'black')
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_overview(tr, gt, cen, rows, path, title):
    pshape = tr['ct'].shape
    spine = np.argwhere(gt > 0) if gt.any() else np.argwhere(tr['ts'] > 0)
    xs, ys = int(np.median(spine[:, 2])), int(np.median(spine[:, 1]))
    fig = plt.figure(figsize=(19, 9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.5])
    owner = tr['owner'] if tr['owner'] is not None else np.full(pshape, -1)
    steps = tr['steps']
    for c, (plane, idx) in enumerate([('sag', xs), ('cor', ys)]):
        ax = fig.add_subplot(gs[c])
        show_ct(ax, tr['ct'], plane, idx)
        label_overlay(ax, (plane2d(owner, plane, idx) + 1).astype(np.int32), alpha=0.4)
        gt_outlines(ax, gt, plane, idx, cen, numbers=False)
        scan_box(ax, tr['lo'], tr['shape'], plane)
        for kk, cc in cen.items():
            point(ax, cc, plane, 'P', COL['gt'], 50)
        qs = [xy(s['query'], plane) for s in steps]
        ax.plot([q[0] for q in qs], [q[1] for q in qs], color=COL['query'], lw=1, zorder=4)
        for s in steps:
            k = s['i'] + 1
            col = LAB((k - 1) % 20)
            rect(ax, s['a']['start'], plane, col, lw=1)
            point(ax, s['query'], plane, 'X', COL['query'] if s['kept'] else '#888888', 60, label=str(k))
            point(ax, s['centroid'], plane, 'o', COL['mcen'], 25)
            if s['kept']:
                point(ax, s['nxt'], plane, 'x', COL['pred'], 35)
        ax.set_xlim((pshape[1] if plane == 'sag' else pshape[2]) - 0.5, -0.5)
        ax.set_ylim(-0.5, pshape[0] - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        tag(ax, plane)
        ax.set_title(f'{"sagittal x" if plane == "sag" else "coronal y"} = {idx}', fontsize=9)
    ax = fig.add_subplot(gs[2])
    ax.axis('off')
    head = ['k', 'query z,y,x', 'offset', 'M_k vox', 'GT', 'Dice', 'pred err', 'spread', 'C_k+1 err', 'prov vox',
            'stop']
    body = [[str(r['step']) + ('' if r['kept'] else ' (x)'), f'{r["query_z"]:.0f},{r["query_y"]:.0f},{r["query_x"]:.0f}',
             f'{r["offset_z"]},{r["offset_y"]},{r["offset_x"]}', str(r['mask_vox']), f'g{r["gt_vertebra"]}',
             f'{r["dice_gt"]:.3f}', f'{r["pred_next_err_mm"]:.1f}', f'{r["pred_spread_mm"]:.0f}',
             f'{r["next_query_err_mm"]:.1f}', '' if np.isnan(r['prov_vox']) else str(r['prov_vox']), r['stop']]
            for r in rows]
    t = ax.table(cellText=body, colLabels=head, loc='upper center', cellLoc='center',
                 colWidths=[0.05, 0.11, 0.09, 0.07, 0.05, 0.06, 0.07, 0.06, 0.08, 0.07, 0.29])
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.35)
    ax.set_title('per step: offset = query - window centre (voxels, non-zero = window clamped at the volume border);\n'
                 'pred err / C_k+1 err = mm from the GT centroid of the vertebra below the matched one; spread = sd of\n'
                 'the position heatmap (mm); (x) = step not kept', fontsize=9)
    fig.suptitle(f'{title}\nchain vertebrae (colour = step), input windows (one colour per step), queries C_k (red X, '
                 f'numbered; grey = not kept), centroids of M_k (white), C_(k+1)^pred (yellow x), GT centroids (green +)',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_outputs(tr, gt_c, path, title, scores):
    """gt_c / outputs: unpadded 1.5 mm grid."""
    ct = tr['ct'][tuple(slice(tr['lo'][d], tr['lo'][d] + tr['shape'][d]) for d in range(3))]
    labs = {'ground truth': gt_c, **{k: v.argmax(0).cpu().numpy() for k, v in tr['outs'].items()}}
    spine = np.argwhere(gt_c > 0)
    xs, ys = int(np.median(spine[:, 2])), int(np.median(spine[:, 1]))
    fig, axes = plt.subplots(2, 4, figsize=(17, 11))
    for c, (name, lab) in enumerate(labs.items()):
        for r, (plane, idx) in enumerate([('sag', xs), ('cor', ys)]):
            ax = axes[r, c]
            show_ct(ax, ct, plane, idx)
            l2 = plane2d(lab, plane, idx)
            label_overlay(ax, l2, alpha=0.5)
            for k in np.unique(l2):
                if k:
                    zz, hh = np.argwhere(l2 == k).mean(0)
                    ax.text(hh, zz, str(k), color='w', fontsize=8, ha='center', va='center')
            ax.set_xlim((ct.shape[1] if plane == 'sag' else ct.shape[2]) - 0.5, -0.5)
            ax.set_ylim(-0.5, ct.shape[0] - 0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            tag(ax, plane)
            if r == 0:
                s = scores.get(name)
                sub = '' if s is None else (f'\nordered Dice {s["dice_ordered"]:.3f}, shifted {s["n_shifted"]}\n'
                                            + ' '.join(f'{s[f"dice_{i}"]:.2f}' for i in range(1, C.N_POSITIONS + 1)
                                                       if not np.isnan(s[f'dice_{i}'])))
                ax.set_title(name + sub, fontsize=9)
    fig.suptitle(f'{title}\noutputs at 1.5 mm (same colour = same number from the top); Dice per vertebra 1, 2, ... '
                 f'vs ground truth at 1.5 mm', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def step_rows(tr, gt, cen):
    rows = []
    for s in tr['steps']:
        a = s['a']
        kg, dice = best_match(s['mask'], gt)
        gnext = cen.get(kg + 1) if kg else None
        f = lambda p, d: round(float(p[d]), 1) if p is not None else np.nan  # noqa: E731
        sh = a['unclamped'] - a['start']
        comp, cover = composition(s['mask'], gt, kg)
        rows.append({'step': s['i'] + 1,
                     'query_z': f(s['query'], 0), 'query_y': f(s['query'], 1), 'query_x': f(s['query'], 2),
                     'win_z': a['start'][0], 'win_y': a['start'][1], 'win_x': a['start'][2],
                     'offset_z': int(sh[0]), 'offset_y': int(sh[1]), 'offset_x': int(sh[2]),
                     'mask_vox': s['n'], 'already_owned_vox': s['dup'],
                     'mask_cz': f(s['centroid'], 0), 'mask_cy': f(s['centroid'], 1), 'mask_cx': f(s['centroid'], 2),
                     'gt_vertebra': kg, 'dice_gt': round(float(dice), 4), 'gt_covered': round(float(cover), 3),
                     'mask_on': comp,
                     'query_err_mm': round(mm(s['query'], cen.get(kg)), 1) if kg else np.nan,
                     'pred_next_z': f(s['nxt'], 0), 'pred_next_y': f(s['nxt'], 1), 'pred_next_x': f(s['nxt'], 2),
                     'gt_next_z': f(gnext, 0), 'gt_next_y': f(gnext, 1), 'gt_next_x': f(gnext, 2),
                     'pred_next_err_mm': round(mm(s['nxt'], gnext), 1), 'pred_spread_mm': round(a['spread'], 1),
                     'prov_vox': s.get('prov_n', np.nan),
                     'prov_cz': f(s.get('prov_centroid'), 0), 'prov_cy': f(s.get('prov_centroid'), 1),
                     'prov_cx': f(s.get('prov_centroid'), 2),
                     'next_query_err_mm': round(mm(s.get('next_query'), gnext), 1),
                     'kept': int(s['kept']), 'stop': s['stop']})
    return rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--study', default=STUDY)
    p.add_argument('--cuts', type=int, nargs='*', default=None, help='scan versions (0 = full scan); default all')
    p.add_argument('--run', default=os.path.join(C.SPARK_OUT, 'sequential'), help='run folder (checkpoint_final.pth)')
    p.add_argument('--out', default=HERE)
    return p.parse_args()


def main():
    args = parse_args()
    dev = torch.device('cuda')
    model = C.SeqNet(C.SPARK_TS).to(dev)
    model.load_trainable(torch.load(os.path.join(args.run, 'checkpoint_final.pth'), map_location=dev,
                                    weights_only=False)['model'])
    model.eval()
    st = C.Study(args.study, os.path.join(C.SPARK_OUT, 'cache_1.5mm'), dev)
    levels = np.rint(np.asanyarray(nib.load(C.find_volume(os.path.join(C.SPARK_AGG, 'segmentations_nii'),
                                                            args.study)).dataobj)).astype(np.uint8)
    names = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7'] + [f'T{i}' for i in range(1, 13)] + [f'L{i}' for i in range(1, 7)]
    for j, top in C.scan_versions(st):
        if args.cuts is not None and j not in args.cuts:
            continue
        ct = st.ct if top is None else st.ct[:top + 1]
        tr = trace(model, ct)
        gt, gt_c, optional = gt_padded(st, top, tr['lo'], tr['ct'].shape)
        cen = centroids(gt)
        kept, _ = C.kept_vertebrae(st, top)
        lv = [names[st.levels[i - 1] - 1] for i in kept]
        title = (f'{args.study}  {"full scan" if j == 0 else f"cut {j}"}  ({tuple(ct.shape)} at 1.5 mm, padded to '
                 f'{tr["ct"].shape}); GT g1..g{len(kept)} = {lv[0]}..{lv[-1]}'
                 + ('  (top = sliver, optional)' if optional else '') + f'; chain {tr["n_chain"]} vertebrae')
        out = os.path.join(args.out, args.study, f'cut{j}')
        os.makedirs(out, exist_ok=True)
        for f in os.listdir(out):
            if f.startswith('step_') and f.endswith('.png'):
                os.remove(os.path.join(out, f))

        # checks: the trace = combine.predict; the 0.7 mm result = the saved evaluation prediction
        ref, info = C.predict(model, ct)
        same = {k: float((ref[k].argmax(0) == tr['outs'][k].argmax(0)).float().mean()) for k in C.OUTPUTS}
        first = 0 if top is None else C.native_first_kept(top, st.ct.shape[0], st.native_shape[0])
        saved = {}
        for k in C.OUTPUTS:
            p = C.prediction_path(os.path.join(args.run, 'eval'), k, args.study, j)
            if os.path.exists(p):
                pred = C.to_native(tr['outs'][k], st.native_shape, st.ct.shape[0])
                pred[:first] = 0
                saved[k] = float((pred == np.asanyarray(nib.load(p).dataobj)).mean())
        scores = {k: C.score(v.argmax(0).to(torch.uint8).cpu().numpy(), gt_c, optional) for k, v in tr['outs'].items()}

        rows = step_rows(tr, gt, cen)
        with open(os.path.join(out, 'steps.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        fig_start(tr, gt, cen, os.path.join(out, '0_start.png'), title)
        for s in tr['steps']:
            fig_step(tr, s, gt, cen, os.path.join(out, f'step_{s["i"] + 1:02d}.png'), title)
        fig_overview(tr, gt, cen, rows, os.path.join(out, 'overview.png'), title)
        fig_outputs(tr, gt_c, os.path.join(out, 'outputs.png'), title, scores)

        print(f'\n=== cut {j}: {title}')
        print(f'    trace vs combine.predict (voxels equal, 1.5 mm): '
              + ', '.join(f'{k} {v:.5f}' for k, v in same.items()) + f'; chain {info["chain"]} vs {tr["n_chain"]}')
        print('    trace vs saved evaluation (voxels equal, 0.7 mm): '
              + (', '.join(f'{k} {v:.5f}' for k, v in saved.items()) or 'no saved prediction'))
        print('    ordered Dice (1.5 mm): ' + ', '.join(f'{k} {v["dice_ordered"]:.3f}' for k, v in scores.items()))
        for r in rows:
            print(f'    step {r["step"]:2d}{" " if r["kept"] else "x"} query ({r["query_z"]:.0f},{r["query_y"]:.0f},'
                  f'{r["query_x"]:.0f})  offset ({r["offset_z"]},{r["offset_y"]},{r["offset_x"]})  M {r["mask_vox"]:5d} '
                  f'vox -> g{r["gt_vertebra"]} Dice {r["dice_gt"]:.3f}  pred-next err {r["pred_next_err_mm"]:5.1f} mm '
                  f'(spread {r["pred_spread_mm"]:4.0f})  next-query err {r["next_query_err_mm"]:5.1f} mm  {r["stop"]}')
        print(f'    -> {out}', flush=True)


if __name__ == '__main__':
    main()
