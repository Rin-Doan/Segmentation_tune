"""Sagittal + axial slices through selected GT vertebrae: CT with zero-shot / sequential errors.
green = correct (pred k on GT k), red = missed bone of GT k, blue = extra (pred k on GT background),
yellow = confusion with another vertebra (pred k on GT other / GT k given to other pred)."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine')
import combine as C  # noqa: E402

RUN = '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential'
CACHE = os.path.join(C.SPARK_OUT, 'cache_1.5mm')
OUT = sys.argv[1]
CASES = [c.split(':') for c in sys.argv[2:]]          # study_suffix:k


def overlay(ct2, g2, p2, k):
    rgb = np.repeat(((np.clip(ct2, -200, 1300) + 200) / 1500)[..., None], 3, 2) * 0.85
    gk, pk = g2 == k, p2 == k
    col = {'tp': (0.1, 0.85, 0.2), 'fn': (1, 0.1, 0.1), 'fp': (0.2, 0.5, 1), 'nb': (1, 0.9, 0)}
    masks = {'tp': gk & pk, 'fn': gk & ~pk & (p2 == 0), 'fp': pk & ~gk & (g2 == 0),
             'nb': (pk & ~gk & (g2 > 0)) | (gk & ~pk & (p2 > 0))}
    for n, m in masks.items():
        rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(col[n])
    return rgb


def main():
    _, val = C.read_split()
    full = {s.split('.')[-1]: s for s in val}
    n = len(CASES)
    fig, ax = plt.subplots(n, 5, figsize=(17, 3.6 * n))
    ax = np.atleast_2d(ax)
    for r, (suf, k) in enumerate(CASES):
        sid, k = full[suf], int(k)
        st = C.Study(sid, CACHE, 'cpu')
        levels = np.rint(np.asanyarray(nib.load(C.find_volume(os.path.join(C.SPARK_AGG, 'segmentations_nii'), sid)).dataobj)).astype(np.uint8)
        gt, _ = C.native_truth(st, levels, None)
        ct = np.asanyarray(nib.load(C.find_volume(os.path.join(C.SPARK_AGG, 'images_nii'), sid)).dataobj)
        pz = np.asanyarray(nib.load(C.prediction_path(os.path.join(RUN, 'eval'), 'zero_shot', sid, 0)).dataobj)
        ps = np.asanyarray(nib.load(C.prediction_path(os.path.join(RUN, 'eval'), 'sequential', sid, 0)).dataobj)
        idx = np.argwhere(gt == k)
        c = np.round(idx.mean(0)).astype(int)
        lo, hi = idx.min(0), idx.max(0)
        m = 25
        z0, z1 = max(lo[0] - m, 0), min(hi[0] + m, gt.shape[0])
        y0, y1 = max(lo[1] - m, 0), min(hi[1] + m, gt.shape[1])
        x0, x1 = max(lo[2] - m, 0), min(hi[2] + m, gt.shape[2])
        # sagittal at mid-line (axis 2 = centroid), and parasagittal through a lateral mass (left 30 %)
        xl = int(np.percentile(idx[:, 2], 22))
        sag = lambda v, x: v[z0:z1, y0:y1, x]                                     # noqa: E731
        ax_ = lambda v: v[c[0], y0:y1, x0:x1]                                     # noqa: E731
        d = lambda p: 2 * ((gt == k) & (p == k)).sum() / ((gt == k).sum() + (p == k).sum())  # noqa: E731
        vr = lambda p: (p == k).sum() / (gt == k).sum()                           # noqa: E731
        lvl = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2', 'T3', 'T4'][st.levels[C.kept_vertebrae(st, None)[0][k - 1] - 1] - 1]
        panels = [(sag(ct, c[2]), sag(gt, c[2]), sag(pz, c[2]), 'zero-shot, mid-sagittal'),
                  (sag(ct, c[2]), sag(gt, c[2]), sag(ps, c[2]), 'sequential, mid-sagittal'),
                  (sag(ct, xl), sag(gt, xl), sag(ps, xl), 'sequential, lateral sagittal'),
                  (ax_(ct), ax_(gt), ax_(pz), 'zero-shot, axial'),
                  (ax_(ct), ax_(gt), ax_(ps), 'sequential, axial')]
        for j, (c2, g2, p2, t) in enumerate(panels):
            a = ax[r, j]
            a.imshow(overlay(c2, g2, p2, k), aspect='equal', interpolation='nearest')
            a.set_xticks([]), a.set_yticks([])
            a.set_title(t, fontsize=9)
        ax[r, 0].set_ylabel(f'{suf} {lvl} (k={k})\nDice zs {d(pz):.3f} seq {d(ps):.3f}\nvol zs {vr(pz):.2f} seq {vr(ps):.2f}',
                            fontsize=9)
    fig.suptitle('green = correct, red = bone missed (predicted background), blue = extra, yellow = other vertebra',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT, dpi=90)


if __name__ == '__main__':
    main()
