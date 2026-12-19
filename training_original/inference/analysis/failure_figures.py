"""Pictures of the vertebrae stage 1 does not get clean (2026-12-19; saved stage 1 masks, no GPU).

One PNG per failing kept vertebra (stage1 per_vertebra.csv, clean false): rows = mid-sagittal slice through its body,
parasagittal slice through its articular pillar (the sagittal slice with most of its arch on the fuller side),
coronal slice through the pillars; columns = CT | ground-truth parts | predicted parts (stage 1's components) |
difference (grey agree, red predicted bone off the ground-truth bone, cyan ground-truth bone missed, yellow other
part label) | stage 1 vertebrae | ground-truth vertebrae. A stage 1 vertebra matched (Hungarian, Dice) to a
ground-truth vertebra has that vertebra's colour; unmatched pieces are white / magenta / black. The masked TS
vertebrae (C1, C2, sacrum) are stage 1 vertebrae like the others.

  cd training_original/inference/analysis && uv run python failure_figures.py [--test-set rsna] [--scan S] [--limit N]
Outputs: results/failures/figures/<test set>/<scan>__<level>.png
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stage1 as S  # noqa: E402

fc_tr, comp_tr, comp_te = S.fc_tr, S.comp_tr, S.comp_te
PATHS = comp_tr.PATHS['spark']
RES = os.path.join(HERE, 'results', 'failures')
PART_RGB = np.array([[0, 0, 0], [79, 142, 247], [245, 167, 66], [85, 209, 122]], float) / 255
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128],
                    [170, 110, 40], [128, 0, 0], [170, 255, 195], [128, 128, 0], [255, 215, 180]], float) / 255
EXTRA = np.array([[1, 1, 1], [1, 0, 1], [0.15, 0.15, 0.15], [1, 1, 0.5]], float)


def load(path, dtype=np.uint8):
    return np.asarray(nib.load(path).dataobj).astype(dtype)


def inst_colours(inst, gtl):
    """{pred id: rgb}: Hungarian on Dice against the ground-truth levels (all voxels)."""
    m = (inst > 0) | (gtl > 0)
    g = gtl[m].astype(np.int64)
    p = inst[m].astype(np.int64)
    levels = np.unique(g[g > 0])
    pids = np.unique(p[p > 0])
    out = {}
    if not len(levels) or not len(pids):
        return out
    npid = int(p.max()) + 1
    conf = np.bincount(g * npid + p, minlength=(int(g.max()) + 1) * npid).reshape(-1, npid)
    sg, sp = conf[levels].sum(1), conf[:, pids].sum(0)
    dice = 2 * conf[np.ix_(levels, pids)] / (sg[:, None] + sp[None, :])
    r, c = linear_sum_assignment(-dice)
    for a, b in zip(r, c):
        if dice[a, b] > 0.1:
            out[int(pids[b])] = PALETTE[int(levels[a]) % len(PALETTE)]
    k = 0
    for q in pids:
        if int(q) not in out:
            out[int(q)] = EXTRA[k % len(EXTRA)]
            k += 1
    return out


def rgb_labels(lab, colours):
    img = np.zeros(lab.shape + (3,))
    for v, c in colours.items():
        img[lab == v] = c
    return img


def ct_rgb(ct):
    x = np.clip((ct + 300) / 1800, 0, 1)
    return np.repeat(x[..., None], 3, -1)


def overlay(ct, rgb, mask, alpha=0.75):
    base = ct_rgb(ct)
    base[mask] = (1 - alpha) * base[mask] + alpha * rgb[mask]
    return base


def diff_rgb(P, G):
    img = np.zeros(P.shape + (3,))
    gk = np.isin(G, fc_tr.COMP_PARTS)
    pb = P > 0
    img[pb & (G > 0)] = (0.55, 0.55, 0.55)
    img[pb & gk & (P != G)] = (1, 0.85, 0)
    img[pb & (G == 0)] = (1, 0.15, 0.15)
    img[gk & ~pb] = (0, 0.9, 1)
    return img


def figure(test_set, scan, level_rows, out_dir):
    dataset = S.DATASET[test_set]
    src = os.path.join(S.OUT['spark'], test_set)
    P = load(os.path.join(src, 'components', scan + '.nii.gz'))
    inst = load(os.path.join(src, 'instances', scan + '.nii.gz'))
    _, G = comp_tr.load_comp(dataset, scan, PATHS)
    gtl = comp_te.load_gt(dataset, scan, PATHS, G.shape)
    ct = np.asarray(nib.load(comp_tr.find_volume(PATHS[dataset]['image'], scan)).dataobj, dtype=np.float32)
    sl = comp_te.bbox_slices(P > 0, G > 0)
    sl = tuple(slice(max(0, s.start - 20), s.stop + 20) for s in sl)
    P, inst, G, gtl, ct = P[sl], inst[sl], G[sl], gtl[sl], ct[sl]
    pc = inst_colours(inst, gtl)
    levels = np.unique(gtl[gtl > 0])
    gc = {int(l): PALETTE[int(l) % len(PALETTE)] for l in levels}
    name_to_level = {fc_tr.level_name(int(l), dataset): int(l) for l in levels}
    for row in level_rows:
        level = name_to_level.get(row['name'])
        if level is None:
            continue
        v = gtl == level
        body = v & (G == 1)
        zz, yy, xx = np.nonzero(body if body.sum() > 50 else v)
        z0, y0, x0 = int(np.median(zz)), int(np.median(yy)), int(np.median(xx))
        vz = np.nonzero(v.any((1, 2)))[0]
        h = vz[-1] - vz[0] + 1
        za, zb = max(0, vz[0] - h), min(v.shape[0], vz[-1] + h + 1)
        arch = v & (G == 2)
        if arch.sum() > 50:
            az, ay, ax = np.nonzero(arch)
            left = ax > x0
            side = left if left.sum() >= (~left).sum() else ~left
            cnt = np.bincount(ax[side], minlength=v.shape[2])
            x1 = int(cnt.argmax())
            y1 = int(np.median(ay[side & (ax == x1)]))
        else:
            x1, y1 = x0, y0
        bone = (G > 0) | (P > 0)
        ys = np.nonzero(bone[za:zb].any((0, 2)))[0]
        xs = np.nonzero(bone[za:zb].any((0, 1)))[0]
        ya, yb = max(0, ys[0] - 5), ys[-1] + 6
        xa, xb = max(0, xs[0] - 5), xs[-1] + 6
        views = [('mid-sagittal', (slice(za, zb), slice(ya, yb), x0)),
                 ('pillar sagittal', (slice(za, zb), slice(ya, yb), x1)),
                 ('coronal (pillars)', (slice(za, zb), y1, slice(xa, xb)))]
        cols = ['CT', 'GT parts', 'predicted parts', 'difference', 'stage 1 vertebrae', 'GT vertebrae']
        fig, axes = plt.subplots(3, 6, figsize=(19, 3 * 3.6 * max(0.8, min(1.6, (zb - za) / 140))))
        for r, (vname, ix) in enumerate(views):
            c, p, g, i, t = ct[ix], P[ix], G[ix], inst[ix], gtl[ix]
            gk = np.where(np.isin(g, fc_tr.COMP_PARTS), g, 0)
            imgs = [ct_rgb(c),
                    overlay(c, PART_RGB[gk], gk > 0) if True else None,
                    overlay(c, PART_RGB[np.clip(p, 0, 3)], p > 0),
                    overlay(c, diff_rgb(p, g), (p > 0) | (gk > 0), 0.9),
                    overlay(c, rgb_labels(i, pc), i > 0),
                    overlay(c, rgb_labels(t, gc), t > 0)]
            g255 = g == comp_tr.IGNORE
            imgs[1][g255] = 0.6 * imgs[1][g255] + 0.4 * np.array([0.5, 0.5, 0.55])
            for k, im in enumerate(imgs):
                ax = axes[r, k]
                ax.imshow(im, interpolation='nearest', aspect='equal')
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(cols[k], fontsize=10)
                if k == 0:
                    ax.set_ylabel(vname, fontsize=9)
            for lv in np.unique(t[t > 0]):           # level names on the GT column
                zz2, yy2 = np.nonzero(t == lv)
                if len(zz2) > 30:
                    axes[r, 5].text(np.median(yy2), np.median(zz2), fc_tr.level_name(int(lv), dataset), fontsize=7,
                                    color='white' if lv != level else 'yellow', ha='center', va='center',
                                    fontweight='bold' if lv == level else 'normal')
        extra = ''
        if 'gt' in row:
            extra = (f" | ablation: shift {row['shift']}, GT parts {row['gt']}, no extra bone {row['no_fp']}, "
                     f"missed bone filled {row['plus_missed']}, GT labels {row['gt_labels']}, GT bone {row['gt_bone']}")
        fig.suptitle(f"{test_set} {scan}  {row['name']}: {row['type']} (main share {float(row['cover_main']):.2f})"
                     f"{extra}", fontsize=10)
        fig.tight_layout()
        path = os.path.join(out_dir, f"{scan}__{row['name']}.png")
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print(path, flush=True)


def vtype(r):
    sp, me = r['split'] in ('True', '1'), r['merged'] in ('True', '1')
    return 'split+merged' if sp and me else 'split' if sp else 'merged' if me else 'low share'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-set', choices=('verse_test', 'rsna', 'both'), default='both')
    ap.add_argument('--scan', default=None)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    for test_set in (('verse_test', 'rsna') if args.test_set == 'both' else (args.test_set,)):
        abl = {}
        ap_path = os.path.join(RES, f'{test_set}_vertebrae.csv')
        if os.path.exists(ap_path):
            with open(ap_path) as f:
                abl = {(r['scan'], r['name']): r for r in csv.DictReader(f)}
        with open(os.path.join(S.EVAL_DIR, test_set, 'per_vertebra.csv')) as f:
            rows = [r for r in csv.DictReader(f) if r['kept'] in ('True', '1') and r['clean'] not in ('True', '1')]
        by_scan = defaultdict(list)
        for r in rows:
            r['type'] = vtype(r)
            r.update({k: v for k, v in abl.get((r['scan'], r['name']), {}).items() if k not in r})
            by_scan[r['scan']].append(r)
        scans = [args.scan] if args.scan else sorted(by_scan)
        if args.limit:
            scans = scans[:args.limit]
        out_dir = os.path.join(RES, 'figures', test_set)
        os.makedirs(out_dir, exist_ok=True)
        for scan in scans:
            if scan in by_scan:
                figure(test_set, scan, by_scan[scan], out_dir)


if __name__ == '__main__':
    main()
