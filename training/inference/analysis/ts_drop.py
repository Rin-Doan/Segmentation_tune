"""Where do zero-shot TS's C1 / C2 / S1 / sacrum labels (VerSe numbers 1, 2, 26, 27) fall on the VerSe GT?"""
import csv, os, sys
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib, numpy as np
D = '/home/rindoan/Documents/PhD/Data'
SPLIT = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment2/split.csv'
DROP = np.array([1, 2, 26, 27])

def load(p):
    a = np.asarray(nib.load(p).dataobj)
    return (np.rint(a) if a.dtype.kind == 'f' else a).astype(np.uint8)

def one(scan):
    gt = load(f'{D}/Verse/segmentations_nii/{scan}.nii.gz')
    ts = load(f'{D}/segmentation/validation/zero_shot/predictions/{scan}.nii.gz')
    comp = load(f'{D}/VerSe_components/segmentations_nii/{scan}.nii.gz')
    assert gt.shape == ts.shape == comp.shape
    drop = np.isin(ts, DROP)
    n = np.bincount(gt.ravel(), minlength=256)
    nd = np.bincount(gt[drop], minlength=256)
    kept = np.bincount(gt[(comp >= 1) & (comp <= 3)], minlength=256)
    # which TS drop label dominates on each GT vertebra
    rows = []
    for lab in np.nonzero(n[1:])[0] + 1:
        sel = gt == lab
        tl = np.bincount(ts[sel], minlength=256)
        rows.append(dict(scan=scan, level=int(lab), voxels=int(n[lab]), kept=int(kept[lab] > 0.5 * n[lab]),
                         drop_share=nd[lab] / n[lab], ts_c1=tl[1] / n[lab], ts_c2=tl[2] / n[lab],
                         ts_s1=tl[26] / n[lab], ts_sac=tl[27] / n[lab],
                         ts_main=int(np.argmax(tl[1:]) + 1) if tl[1:].any() else 0))
    rows.append(dict(scan=scan, level=0, voxels=int(drop.sum()), kept=0, drop_share=nd[0] / max(int(drop.sum()), 1),
                     ts_c1=0, ts_c2=0, ts_s1=0, ts_sac=0, ts_main=0))   # level 0: TS drop voxels, share on GT bg
    return rows

if __name__ == '__main__':
    split = {r['scan']: r['split'] for r in csv.DictReader(open(SPLIT))}
    out = []
    with ProcessPoolExecutor(4) as ex:
        for rows in ex.map(one, sorted(split)):
            for r in rows:
                r['split'] = split[r['scan']]
            out += rows
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print('done', len(out))
