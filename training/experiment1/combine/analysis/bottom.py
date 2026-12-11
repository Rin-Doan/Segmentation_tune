"""Missed bone vs distance to the scan's lower edge (0.7 mm, prepared layout: axis 0 runs superior -> inferior,
so the scan bottom is the last slice)."""
import os, sys
import nibabel as nib, numpy as np, pandas as pd
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine')
import combine as C
RUN = '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential'
CACHE = os.path.join(C.SPARK_OUT, 'cache_1.5mm')
rows = []
_, val = C.read_split()
bins = [0, 5, 10, 15, 20, 30, 50, 1000]   # mm from the scan bottom
for sid in val:
    st = C.Study(sid, CACHE, 'cpu')
    levels = np.rint(np.asanyarray(nib.load(C.find_volume(os.path.join(C.SPARK_AGG, 'segmentations_nii'), sid)).dataobj)).astype(np.uint8)
    gt, _ = C.native_truth(st, levels, None)
    D = gt.shape[0]
    zmm = (D - 1 - np.arange(D)) * C.SRC_SPACING          # distance of each slice to the bottom slice
    for o in ['zero_shot', 'chain', 'sequential']:
        p = np.asanyarray(nib.load(C.prediction_path(os.path.join(RUN, 'eval'), o, sid, 0)).dataobj)
        bone = gt > 0
        hit = bone & (p == gt)
        nb = bone.sum((1, 2)); nh = hit.sum((1, 2)); npred = (p > 0).sum((1, 2))
        for a, b in zip(bins[:-1], bins[1:]):
            s = (zmm >= a) & (zmm < b)
            rows.append({'study': sid, 'output': o, 'bin': f'{a}-{b}', 'gt': int(nb[s].sum()), 'hit': int(nh[s].sum()), 'pred': int(npred[s].sum())})
    # does the GT reach the bottom slice?
    rows.append({'study': sid, 'output': 'gt_info', 'bin': 'bottom_slice_bone', 'gt': int((gt[-1] > 0).sum()), 'hit': int(gt.max()), 'pred': D})
d = pd.DataFrame(rows)
info = d[d.output == 'gt_info']
print('studies whose GT bone touches the last slice:', (info['gt'] > 0).sum(), 'of', len(info))
d = d[d.output != 'gt_info']
g = d.groupby(['output', 'bin'], sort=False)[['gt', 'hit', 'pred']].sum()
g['recall'] = g['hit'] / g['gt']; g['vol_ratio'] = g['pred'] / g['gt']
print(g[['gt', 'recall', 'vol_ratio']].unstack(0).round(3).to_string())
