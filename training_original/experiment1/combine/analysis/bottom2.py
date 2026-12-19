import os, sys
import nibabel as nib, numpy as np, pandas as pd
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine')
import combine as C
RUN = '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential'
CACHE = os.path.join(C.SPARK_OUT, 'cache_1.5mm')
pc = pd.read_csv(os.path.join(RUN, 'eval/per_study.csv'))
rows = []
_, val = C.read_split()
for sid in val:
    st = C.Study(sid, CACHE, 'cpu')
    levels = np.rint(np.asanyarray(nib.load(C.find_volume(os.path.join(C.SPARK_AGG, 'segmentations_nii'), sid)).dataobj)).astype(np.uint8)
    D = st.native_shape[0]
    zbot = (D - 1 - np.arange(D)) * C.SRC_SPACING
    s = zbot < 10
    for j, top in C.scan_versions(st):
        gt, _ = C.native_truth(st, levels, top)
        bone = gt[s] > 0
        r = {'study': sid.split('.')[-1], 'cut': j, 'gt': int(bone.sum())}
        for o in ['zero_shot', 'chain', 'sequential']:
            p = np.asanyarray(nib.load(C.prediction_path(os.path.join(RUN, 'eval'), o, sid, j)).dataobj)[s]
            r[o] = float((bone & (p > 0)).sum() / max(bone.sum(), 1))
        r['chain_len'] = int(pc[(pc.study_id == sid) & (pc.cut == j) & (pc.output == 'chain')].chain.iloc[0])
        r['n_gt'] = int(pc[(pc.study_id == sid) & (pc.cut == j) & (pc.output == 'chain')].n_gt.iloc[0])
        rows.append(r)
d = pd.DataFrame(rows)
d = d[d['gt'] > 0]
pd.set_option('display.width', 200)
print(d.pivot(index='study', columns='cut', values='chain').round(2).to_string())
print('\nchain length - n_gt')
print(d.assign(x=d.chain_len - d.n_gt).pivot(index='study', columns='cut', values='x').to_string())
