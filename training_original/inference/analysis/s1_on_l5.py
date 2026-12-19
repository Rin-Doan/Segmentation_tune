"""TS 'S1' on a ground-truth vertebra (VerSe): sagittal figures + the gap between TS's S1 and sacrum labels.
Arrays are in layout (I, P, L): axis 0 runs superior -> inferior, axis 1 anterior -> posterior, axis 2 right -> left.
  uv run python -I s1_on_l5.py figures   # the 8 scans where TS S1 lies on GT L5 (+ L6 / true-S1 references)
  uv run python -I s1_on_l5.py gap       # min distance S1 <-> sacrum of every scan -> results/s1_sacrum_gap.csv
"""
import csv, os, sys
from concurrent.futures import ProcessPoolExecutor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

D = '/home/rindoan/Documents/PhD/Data'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
SPLIT = os.path.join(HERE, '..', '..', 'experiment2', 'split.csv')
CT = D + '/Verse/images_nii/{}.nii.gz'
GT = D + '/Verse/segmentations_nii/{}.nii.gz'
TS = D + '/segmentation/validation/zero_shot/predictions/{}.nii.gz'
L5_SCANS = ['sub-verse070', 'sub-verse417_split-verse278', 'sub-verse564_dir-iso', 'sub-verse615', 'sub-verse635',
            'sub-verse040', 'sub-verse066', 'sub-verse582_dir-iso']
REFS = ['sub-verse506_dir-iso', 'sub-verse138']     # TS S1 on GT L6 (val) ; TS S1 = true S1 (no GT vertebra)
NAMES = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
         **{i: f'L{i - 19}' for i in range(20, 25)}, 25: 'L6', 26: 'S1', 27: 'sacrum', 28: 'T13'}


def ld(p):
    a = np.asarray(nib.load(p).dataobj)
    return (np.rint(a) if a.dtype.kind == 'f' else a).astype(np.int16)


def colours():
    c = np.zeros((256, 3))
    pal = plt.get_cmap('tab20')
    for l in range(1, 29):
        c[l] = pal(l % 20)[:3]
    c[26] = (1.0, 0.1, 0.1)      # S1 red
    c[27] = (0.1, 0.35, 1.0)     # sacrum blue
    return c


def overlay(ct, lab, pal, alpha=0.55):
    g = np.clip((ct + 200) / 1400, 0, 1)
    rgb = np.repeat(g[..., None], 3, -1)
    m = lab > 0
    rgb[m] = (1 - alpha) * rgb[m] + alpha * pal[lab[m].astype(int)]
    return rgb


def label_names(ax, lab, x0, rows, pal):
    for l in np.unique(lab[rows[0]:rows[1]]):
        if l == 0:
            continue
        r, cc = np.nonzero(lab[rows[0]:rows[1]] == l)
        ax.text(cc.min() - 4, r.mean() + 0, NAMES.get(int(l), str(l)), color='k', fontsize=8, ha='right', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc=pal[int(l)], ec='none', alpha=0.9))


def figure(scans, out_png, title):
    pal = colours()
    fig, axes = plt.subplots(len(scans), 3, figsize=(10.5, 4.1 * len(scans)), squeeze=False)
    for i, s in enumerate(scans):
        ct, gt, ts = ld(CT.format(s)).astype(np.float32), ld(GT.format(s)), ld(TS.format(s))
        low = np.isin(ts, (26, 27))
        x = int(np.round(np.nonzero(low)[2].mean())) if low.any() else ct.shape[2] // 2
        # the sagittal slice with most sacrum+S1 voxels near the mean left-right position
        best = max(range(max(0, x - 15), min(ct.shape[2], x + 16)), key=lambda k: int(low[:, :, k].sum()))
        zl = np.nonzero(low.any((1, 2)))[0]
        zg = np.nonzero(((gt >= 22) & (gt <= 25)).any((1, 2)))[0]
        top = max(0, int(min(zl.min(), zg.min() if len(zg) else zl.min())) - 70)
        bot = min(ct.shape[0], int(zl.max()) + 25)
        ys = np.nonzero((gt > 0).any((0, 2)) | low.any((0, 2)))[0]
        y0, y1 = max(0, ys.min() - 20), min(ct.shape[1], ys.max() + 20)
        # tighter anterior-posterior crop around the lumbar column and sacrum
        sub = (slice(top, bot), slice(y0, y1))
        c = ct[:, :, best][sub]
        for j, (lab, ttl) in enumerate([(None, 'CT'), (gt, 'VerSe ground truth'), (ts, 'TotalSegmentator zero-shot')]):
            ax = axes[i, j]
            if lab is None:
                ax.imshow(np.clip((c + 200) / 1400, 0, 1), cmap='gray', aspect='equal')
            else:
                l2 = lab[:, :, best][sub]
                ax.imshow(overlay(c, l2, pal), aspect='equal')
                label_names(ax, l2, 0, (0, l2.shape[0]), pal)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'{s}   {ttl}' if j == 0 else ttl, fontsize=9)
            if j == 0:
                ax.set_ylabel('superior', fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def gap_one(s):
    ts = ld(TS.format(s))
    s1, sac = ts == 26, ts == 27
    if not s1.any() or not sac.any():
        return dict(scan=s, s1_ml=0, gap_mm=np.nan, s1_on_gt=np.nan, s1_overlap_z_mm=np.nan)
    gt = ld(GT.format(s))
    zs = nib.load(TS.format(s)).header.get_zooms()[:3]
    nz = np.nonzero(s1 | sac)
    box = tuple(slice(max(0, a.min() - 8), a.max() + 9) for a in nz)
    a, b = s1[box], sac[box]
    dist = ndimage.distance_transform_edt(~a, sampling=zs)
    gap = float(dist[b].min())
    z1 = np.nonzero(s1.any((1, 2)))[0]; z2 = np.nonzero(sac.any((1, 2)))[0]
    overlap = (min(z1.max(), z2.max()) - max(z1.min(), z2.min())) * zs[0]     # >0: their z-ranges overlap
    on = float((gt[s1] > 0).mean())
    top = int(np.bincount(gt[s1], minlength=30)[1:].argmax() + 1) if on > 0 else 0
    return dict(scan=s, s1_ml=float(s1.sum() * np.prod(zs) / 1000), gap_mm=gap, s1_on_gt=on, s1_gt_level=NAMES.get(top, '') if on > 0.05 else '',
                s1_overlap_z_mm=float(overlap))


def main():
    mode = sys.argv[1]
    os.makedirs(os.path.join(OUT, 's1_on_l5'), exist_ok=True)
    if mode == 'figures':
        for s in L5_SCANS + REFS:
            figure([s], os.path.join(OUT, 's1_on_l5', s + '.png'), s)
        figure(L5_SCANS[:4], os.path.join(OUT, 's1_on_l5', 'sheet_1.png'), 'TS S1 on ground-truth L5 (red = TS S1, blue = TS sacrum)')
        figure(L5_SCANS[4:], os.path.join(OUT, 's1_on_l5', 'sheet_2.png'), 'TS S1 on ground-truth L5 (red = TS S1, blue = TS sacrum)')
        figure(REFS, os.path.join(OUT, 's1_on_l5', 'sheet_refs.png'), 'References: TS S1 on GT L6 (top), TS S1 = true S1 (bottom)')
    else:
        sp = {r['scan']: r['split'] for r in csv.DictReader(open(SPLIT))}
        with ProcessPoolExecutor(4) as ex:
            rows = list(ex.map(gap_one, sorted(sp)))
        for r in rows:
            r['split'] = sp[r['scan']]
        with open(os.path.join(OUT, 's1_sacrum_gap.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['scan', 'split', 's1_ml', 'gap_mm', 's1_overlap_z_mm', 's1_on_gt', 's1_gt_level'])
            w.writeheader()
            w.writerows([{k: r.get(k, '') for k in w.fieldnames} for r in rows])
        print('done', len(rows))


if __name__ == '__main__':
    main()
