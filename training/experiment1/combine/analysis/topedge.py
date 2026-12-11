"""Cut scans: recall of GT bone vs distance below the cut (scan top) and above the scan bottom."""
import os, sys
import nibabel as nib, numpy as np, pandas as pd
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine')
import combine as C
RUN = '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential'
CACHE = os.path.join(C.SPARK_OUT, 'cache_1.5mm')
bins = [0, 5, 10, 15, 20, 30, 50, 1000]
rows = []
_, val = C.read_split()
for sid in val:
    st = C.Study(sid, CACHE, 'cpu')
    levels = np.rint(np.asanyarray(nib.load(C.find_volume(os.path.join(C.SPARK_AGG, 'segmentations_nii'), sid)).dataobj)).astype(np.uint8)
    D = st.native_shape[0]
    for j, top in C.scan_versions(st):
        if j == 0:
            continue
        first = C.native_first_kept(top, st.ct.shape[0], D)
        gt, _ = C.native_truth(st, levels, top)
        ztop = (np.arange(D) - first) * C.SRC_SPACING          # mm below the cut
        zbot = (D - 1 - np.arange(D)) * C.SRC_SPACING          # mm above the scan bottom
        for o in ['zero_shot', 'sequential']:
            p = np.asanyarray(nib.load(C.prediction_path(os.path.join(RUN, 'eval'), o, sid, j)).dataobj)
            bone = gt > 0
            # shape-only hit: predicted bone (any label) -- numbering is scored elsewhere
            hit = (bone & (p > 0)).sum((1, 2)); nb = bone.sum((1, 2))
            for edge, z in (('below_top_cut', ztop), ('above_bottom', zbot)):
                for a, b in zip(bins[:-1], bins[1:]):
                    s = (z >= a) & (z < b) & (np.arange(D) >= first)
                    rows.append({'edge': edge, 'output': o, 'bin': f'{a}-{b}', 'gt': int(nb[s].sum()), 'hit': int(hit[s].sum())})
d = pd.DataFrame(rows)
g = d.groupby(['edge', 'bin', 'output'], sort=False)[['gt', 'hit']].sum()
g['recall'] = g['hit'] / g['gt']
print(g['recall'].unstack(2).round(3).to_string())
