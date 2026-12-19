"""Back-view figure of a scan: CT bone MIP over the spine's A-P range, ground-truth vertebrae outlined + named,
TotalSegmentator ribs coloured (blue left, orange right) with their TS numbers at the medial end.
  uv run python evaluation/rib_check/rib_figure.py <dataset> <scan> <first level> <last level> [...]
  -> evaluation/rib_check/figures/<scan>.png (e.g. verse sub-verse067 T9 L2)"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import nibabel as nib             # noqa: E402
import numpy as np                # noqa: E402
from scipy import ndimage         # noqa: E402

DATA = '/home/rindoan/Documents/PhD/Data/segmentation/experiment3'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
NAME = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
        **{i: f'L{i - 19}' for i in range(20, 26)}, 28: 'T13', 26: 'S1'}


def figure(dataset, scan, zrange=None):
    d = np.load(f'{DATA}/level/cache_1.5mm/gt/{dataset}__{scan}.npz')
    meta = json.loads(str(d['meta']))
    lo, hi = d['lo'], d['hi']
    ct = d['ct'].astype(np.float32)
    inst = d['inst']
    labels = d['labels']
    ribs = np.asarray(nib.load(f'{DATA}/landmarks/{dataset}/ribs/{scan}.nii.gz').dataobj).astype(np.uint8)
    ribs = ribs[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    ribs = np.where(ribs <= 24, ribs, 0)
    # A-P slab: the vertebrae's A-P extent
    ap = np.nonzero((inst > 0).any((0, 2)))[0]
    a0, a1 = max(ap[0] - 5, 0), min(ap[-1] + 5, inst.shape[1])
    z0, z1 = (0, inst.shape[0]) if zrange is None else zrange
    sl = (slice(z0, z1), slice(a0, a1), slice(None))
    mip = np.clip((ct[sl].max(1) + 200) / 1400, 0, 1)
    v = inst[sl]
    r = ribs[sl]
    # projections: the front-most (smallest A-P index) labelled voxel per pixel for vertebrae; any rib voxel
    vproj = np.zeros(mip.shape, np.int32)
    has = (v > 0).any(1)
    first = np.argmax(v > 0, axis=1)
    vproj[has] = np.take_along_axis(v, first[:, None, :], 1)[:, 0, :][has]
    rproj = np.zeros(mip.shape, np.int32)
    rhas = (r > 0).any(1)
    rfirst = np.argmax(r > 0, axis=1)
    rproj[rhas] = np.take_along_axis(r, rfirst[:, None, :], 1)[:, 0, :][rhas]
    rgb = np.stack([mip] * 3, -1)
    left = (rproj >= 1) & (rproj <= 12)
    right = rproj >= 13
    rgb[left] = 0.45 * rgb[left] + 0.55 * np.array([0.15, 0.45, 1.0])
    rgb[right] = 0.45 * rgb[right] + 0.55 * np.array([1.0, 0.55, 0.1])
    # vertebra outlines
    edge = np.zeros(mip.shape, bool)
    for k in np.unique(vproj[vproj > 0]):
        m = vproj == k
        edge |= m & ~ndimage.binary_erosion(m)
    rgb[edge] = [0.1, 1.0, 0.3]
    sp = meta['spacing']
    h, w = mip.shape
    fig, ax = plt.subplots(figsize=(w * sp[2] / 25.4 / 1.4, h * sp[0] / 25.4 / 1.4), dpi=110)
    ax.imshow(rgb, aspect=sp[0] / sp[2], interpolation='nearest')
    for k in np.unique(vproj[vproj > 0]):
        lab = int(labels[k - 1])
        zz, xx = np.nonzero(vproj == k)
        name = NAME.get(lab, '?') if lab else '(none)'
        ax.text(xx.mean(), zz.mean(), name, color='lime', fontsize=11, ha='center', va='center', weight='bold',
                bbox=dict(facecolor='black', alpha=0.5, pad=1, lw=0))
    # rib numbers at the medial end (pixel nearest the spine axis) of each rib label piece
    cx = np.nonzero(has.any(0))[0].mean()
    for lab in np.unique(rproj[rproj > 0]):
        cc, n = ndimage.label(rproj == lab)
        for c in range(1, n + 1):
            zz, xx = np.nonzero(cc == c)
            if len(zz) < 8:
                continue
            i = np.argmin(np.abs(xx - cx))
            txt = f'{lab}L' if lab <= 12 else f'{lab - 12}R'
            ax.text(xx[i], zz[i], txt, color='white', fontsize=9, ha='center', va='center',
                    bbox=dict(facecolor='blue' if lab <= 12 else 'darkorange', alpha=0.7, pad=0.5, lw=0))
    ax.set_title(f'{scan}: coronal projection over the spine (patient right on the image left); green = ground-truth '
                 f'vertebrae, blue / orange = TotalSegmentator left / right ribs with its rib number', fontsize=9)
    ax.text(2, 4, 'R', color='w', fontsize=10, va='top')
    ax.text(w - 3, 4, 'L', color='w', fontsize=10, va='top', ha='right')
    ax.axis('off')
    os.makedirs(OUT, exist_ok=True)
    p = f'{OUT}/{scan}.png'
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return p


def zrange_of(dataset, scan, first, last):
    d = np.load(f'{DATA}/level/cache_1.5mm/gt/{dataset}__{scan}.npz')
    inv = {v: k for k, v in NAME.items()}
    order = list(range(1, 20)) + [28] + list(range(20, 27))
    lo_i, hi_i = order.index(inv[first]), order.index(inv[last])
    want = set(order[lo_i:hi_i + 1])
    ks = [k for k, lab in enumerate(d['labels']) if int(lab) in want and d['keep'][k]]
    return max(int(min(d['zlo'][ks])) - 8, 0), int(max(d['zhi'][ks])) + 9


if __name__ == '__main__':
    # args: dataset scan first_level last_level ...
    a = sys.argv[1:]
    for ds, sc, first, last in zip(a[::4], a[1::4], a[2::4], a[3::4]):
        print(figure(ds, sc, zrange_of(ds, sc, first, last)))
