"""Mean signed surface offset per output (full scans, slices >= 15 mm above the scan bottom):
(V_pred - V_gt) / A_gt, with A_gt ~ number of GT surface voxels x voxel face (0.7 mm)^2 (6-neighbour surface)."""
import os, sys
import nibabel as nib, numpy as np
from scipy import ndimage
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine')
import combine as C
RUN = '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential'
CACHE = os.path.join(C.SPARK_OUT, 'cache_1.5mm')
_, val = C.read_split()
acc = {o: [0, 0, 0, 0, 0] for o in ['zero_shot', 'chain', 'sequential']}
for sid in val:
    st = C.Study(sid, CACHE, 'cpu')
    levels = np.rint(np.asanyarray(nib.load(C.find_volume(os.path.join(C.SPARK_AGG, 'segmentations_nii'), sid)).dataobj)).astype(np.uint8)
    gt, _ = C.native_truth(st, levels, None)
    D = gt.shape[0]
    keep = np.zeros(gt.shape, bool); keep[:D - int(15 / 0.7)] = True
    bone = gt > 0
    faces = sum((np.diff(bone.astype(np.int8), axis=a) != 0).sum() for a in range(3))   # GT surface faces (whole scan)
    faces_keep = sum((np.diff((bone & keep).astype(np.int8), axis=a) != 0).sum() for a in range(3))
    for o in acc:
        p = np.asanyarray(nib.load(C.prediction_path(os.path.join(RUN, 'eval'), o, sid, 0)).dataobj)
        pb = (p > 0) & keep
        acc[o][0] += int(pb.sum()); acc[o][1] += int((bone & keep).sum()); acc[o][2] += int(faces_keep)
        acc[o][3] += int((pb & ~(bone & keep)).sum()); acc[o][4] += int(((bone & keep) & ~pb).sum())
for o, (vp, vg, f, fp, fn) in acc.items():
    off = (vp - vg) * 0.7 ** 3 / (f * 0.7 ** 2)
    print(f'{o:11s} vol ratio {vp / vg:.3f}  mean signed surface offset {off:+.3f} mm  '
          f'(extra {fp * 0.7 / f:.3f} mm, missing {fn * 0.7 / f:.3f} mm per unit surface)')
