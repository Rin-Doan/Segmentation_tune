"""Per-vertebra error decomposition of the experiment-1 'sequential' run (full val scans, 0.7 mm).
For each ground-truth vertebra k (class-agnostic, as in combine.evaluate) and prediction label k:
  FN voxels split into  bg_surf (predicted background, <= SURF mm deep in the bone), bg_deep (deeper),
                        nb (given to another predicted vertebra)
  FP voxels split into  bg_surf (GT background <= SURF mm from GT bone), bg_far (further),
                        nb (GT bone of another vertebra)
  nb errors also split by distance to the other GT vertebra (junction <= JUNC mm, else gross).
Output: rows per (study, output, vertebra) -> CSV."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine')
import combine as C  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine/analysis/err_rows.csv'
AGG = C.SPARK_AGG
CACHE = os.path.join(C.SPARK_OUT, 'cache_1.5mm')
SP = C.SRC_SPACING
SURF = 1.5
JUNC = 3.0
NAMES = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10',
         'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S']


def one(study):
    st = C.Study(study, CACHE, 'cpu')
    levels = np.rint(np.asanyarray(nib.load(C.find_volume(os.path.join(AGG, 'segmentations_nii'), study)).dataobj)).astype(np.uint8)
    gt, _ = C.native_truth(st, levels, None)
    kept, _ = C.kept_vertebrae(st, None)
    lvl = [st.levels[i - 1] for i in kept]
    bone = gt > 0
    depth = ndimage.distance_transform_edt(bone, sampling=SP)          # inside bone: distance to background
    out_d = ndimage.distance_transform_edt(~bone, sampling=SP)         # outside: distance to bone
    rows = []
    preds = {o: np.asanyarray(nib.load(C.prediction_path(os.path.join(RUN, 'eval'), o, study, 0)).dataobj) for o in C.OUTPUTS}
    for k in range(1, int(gt.max()) + 1):
        g = gt == k
        idx = np.nonzero(g)
        sl = tuple(slice(max(0, int(a.min()) - 20), int(a.max()) + 21) for a in idx)
        gk = g[sl]
        other = (gt[sl] > 0) & ~gk
        d_other = ndimage.distance_transform_edt(~other, sampling=SP) if other.any() else np.full(gk.shape, 99.0)
        dep, od = depth[sl], out_d[sl]
        for o, p in preds.items():
            pk = p[sl] == k
            # prediction k may extend outside the crop: count it
            p_out = int((p == k).sum() - pk.sum())
            tp = int((gk & pk).sum())
            fn = gk & ~pk
            fp = pk & ~gk
            pl = p[sl]
            fn_bg = fn & (pl == 0)
            fn_nb = fn & (pl > 0)
            fp_bg = fp & (gt[sl] == 0)
            fp_nb = fp & (gt[sl] > 0)
            rows.append(dict(
                study=study, output=o, k=k, level=NAMES[lvl[k - 1] - 1], gt_vox=int(gk.sum()), pred_vox=int(pk.sum()) + p_out,
                tp=tp,
                fn_bg_surf=int((fn_bg & (dep <= SURF)).sum()), fn_bg_deep=int((fn_bg & (dep > SURF)).sum()),
                fn_nb_junc=int((fn_nb & (d_other <= JUNC)).sum()), fn_nb_gross=int((fn_nb & (d_other > JUNC)).sum()),
                fp_bg_surf=int((fp_bg & (od <= SURF)).sum()), fp_bg_far=int((fp_bg & (od > SURF)).sum()) + p_out,
                fp_nb_junc=int((fp_nb & (d_other <= JUNC)).sum()), fp_nb_gross=int((fp_nb & (d_other > JUNC)).sum()),
            ))
    return rows


if __name__ == '__main__':
    import pandas as pd
    _, val = C.read_split()
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(one, val):
            rows += r
            print(r[0]['study'], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
