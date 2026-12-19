"""Sagittal slice + coronal rib MIP from the 1.5 mm level cache, tokens coloured by right / wrong.
Usage: render.py <set> <mode> <scan> [z0 z1]  (z range in mm from the cache top, optional)"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level')
import training as tr
DATA = '/home/rindoan/Documents/PhD/Data/segmentation/experiment3/level/cache_1.5mm'
EV = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best'
FIG = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/figures'
which, mode, scan = sys.argv[1:4]
dataset = 'rsna' if which == 'rsna' else 'verse'
d = np.load(f'{DATA}/{mode}/{dataset}__{scan}.npz')
ct = d['ct'].astype(np.float32); inst = d['inst']; ribs = d['ribs']
idx = np.nonzero(d['keep'])[0]
toks = {int(r['token']): r for r in csv.DictReader(open(f'{EV}/{which}/{mode}/per_token.csv')) if r['scan'] == scan}
cen = d['centre']
D, H, W = ct.shape
z0, z1 = (0, D) if len(sys.argv) < 6 else (int(float(sys.argv[4]) / 1.5), int(float(sys.argv[5]) / 1.5))
xs = np.median([cen[k][2] for k in idx]); ys = np.median([cen[k][1] for k in idx])
fig, ax = plt.subplots(1, 2, figsize=(13, 0.03 * (z1 - z0) * 1.5 + 2), gridspec_kw={'width_ratios': [H, W]})
# sagittal: slab MIP of 6 mm around the median L-R centre (bone window)
xs0, xs1 = int(xs) - 2, int(xs) + 3
sag = ct[z0:z1, :, xs0:xs1].max(2)
ax[0].imshow(np.clip(sag, -200, 1200), cmap='gray', aspect='equal')
lab_sag = inst[z0:z1, :, xs0:xs1].max(2)
# coronal: slab MIP over the vertebral bodies' A-P range +- 25 mm, ribs outlined
y0, y1 = max(0, int(ys) - 25), min(H, int(ys) + 20)
cor = ct[z0:z1, y0:y1, :].max(1)
ax[1].imshow(np.clip(cor, -200, 1200), cmap='gray', aspect='equal')
rib_cor = ribs[z0:z1, y0:y1, :].max(1)
ax[1].contour(rib_cor, levels=[0.5], colors='yellow', linewidths=0.8)
lab_cor = inst[z0:z1, y0:y1, :].max(1)
for k in idx:
    r = toks.get(int(k))
    if r is None:
        continue
    col = 'lime' if r['right'] == '1' else 'red' if r['right'] == '0' else 'deepskyblue'
    for a, lab in ((ax[0], lab_sag), (ax[1], lab_cor)):
        m = lab == k + 1
        if m.any():
            a.contour(m, levels=[0.5], colors=col, linewidths=1.0)
    z, y, x = cen[k]
    txt = f"{r['label'] or '-'}>{r['pred']}" if r['label'] and r['label'] != r['pred'] else (r['pred'] if not r['label'] else r['label'])
    if r['source'] == 'TotalSegmentator':
        txt += ' (TS)'
    ml = d['voxels07'][k] * 0.343 / 1000
    if ml < 3:
        txt += f' {ml:.1f}ml'
    ax[0].text(H - 2, z - z0, txt, color=col, fontsize=8, ha='right', va='center')
    ax[1].text(2, z - z0, txt, color=col, fontsize=8, ha='left', va='center')
ax[0].set_title(f'{scan} ({mode}) sagittal, labels GT>pred')
ax[1].set_title('coronal slab MIP, ribs yellow')
for a in ax:
    a.axis('off')
plt.tight_layout()
out = f'{FIG}/{which}_{mode}_{scan}.png'
plt.savefig(out, dpi=90)
print(out)
