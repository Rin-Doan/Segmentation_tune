"""Post-processing test on the saved stage 1 instances: small predicted vertebrae that touch another one are merged
into it. No network is run.

Rule (one setting per row of the output): a predicted vertebra P smaller than the threshold that touches others
(26-neighbourhood) joins the one it shares the most boundary with (Q), smallest first, sizes updated after each merge.
  abs <x>   P < x ml
  rel <f>   P < f * size of Q
  +edge     P is never merged when it touches a face of the volume (a cut vertebra on the scan edge)
Scores as stage1.py: kept (count ok, all clean, matched Dice), count ok fair (without predicted vertebrae mostly on
ground-truth 255 bone), whole (count ok, detected, matched Dice).

  uv run analysis/postproc.py [--test-set verse_test|rsna] -> analysis/results/postproc_<set>.csv
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stage1 as S  # noqa: E402

fc_tr, fc_te, comp_tr, comp_te = S.fc_tr, S.fc_te, S.comp_tr, S.comp_te
PATHS = comp_tr.PATHS['spark']
PRED = '/home/rindoan/Documents/PhD/Data/segmentation/experiment2/inference/stage1'
RES = os.path.join(HERE, 'results')
ML = S.SRC_SPACING ** 3 / 1000
RULES = [('none', 0, False), ('abs', 2, False), ('abs', 3, False), ('abs', 5, False), ('rel', 0.1, False),
         ('rel', 0.2, False), ('rel', 0.3, False), ('rel', 0.2, True), ('abs', 3, True)]
FIELDS = ['scan', 'rule', 'n_merged', 'n_gt', 'n_pred', 'count_ok', 'count_ok_fair', 'all_clean', 'clean',
          'matched_dice', 'whole_n_gt', 'whole_n_pred', 'whole_count_ok', 'whole_detected', 'whole_dice',
          'whole_extra', 'whole_fp_ml', 'whole_missed_ml']


def rule_name(kind, value, edge):
    return 'none' if kind == 'none' else f'{kind} {value}' + (' +edge' if edge else '')


def merge_small(inst, kind, value, edge, full_shape, offset):
    """Merge small touching pieces (in place on a copy) -> (instances, number merged)."""
    if kind == 'none':
        return inst, 0
    inst = inst.astype(np.int32, copy=True)
    s26 = np.ones((3, 3, 3), bool)
    n = int(inst.max())
    size = np.bincount(inst.ravel(), minlength=n + 1).astype(np.int64)
    boxes = ndimage.find_objects(inst)
    cap = (value * 1000 / S.SRC_SPACING ** 3) if kind == 'abs' else None
    merged = 0
    for p in sorted(range(1, n + 1), key=lambda i: size[i]):
        if size[p] == 0 or boxes[p - 1] is None:
            continue
        b = boxes[p - 1]
        if edge and any(x.start + o == 0 or x.stop + o == f for x, o, f in zip(b, offset, full_shape)):
            continue
        b = tuple(slice(max(0, x.start - 1), x.stop + 1) for x in b)
        m = inst[b] == p
        ring = ndimage.binary_dilation(m, s26) & ~m
        nb = inst[b][ring]
        nb = nb[(nb > 0) & (nb != p)]
        if len(nb) == 0:
            continue
        q = int(np.bincount(nb).argmax())
        limit = cap if cap is not None else value * size[q]
        if size[p] >= limit:
            continue
        inst[b][m] = q
        size[q] += size[p]
        size[p] = 0
        bq = boxes[q - 1]
        boxes[q - 1] = tuple(slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(bq, boxes[p - 1]))
        merged += 1
    ids = np.unique(inst[inst > 0])                     # renumber top first by centroid, as colour_instances
    lut = np.zeros(n + 1, np.int64)
    zc = ndimage.mean(np.broadcast_to(np.arange(inst.shape[0])[:, None, None], inst.shape), inst, ids)
    lut[ids[np.argsort(zc)]] = np.arange(1, len(ids) + 1)
    return lut[inst].astype(np.int32), merged


def one(job):
    test_set, scan = job
    dataset = S.DATASET[test_set]
    inst = np.asarray(nib.load(os.path.join(PRED, test_set, 'instances', scan + '.nii.gz')).dataobj).astype(np.int32)
    _, gc = comp_tr.load_comp(dataset, scan, PATHS)
    g = comp_te.load_gt(dataset, scan, PATHS, gc.shape)
    full = gc.shape
    sl = comp_te.bbox_slices(gc > 0, g > 0, inst > 0)
    offset = [x.start for x in sl]
    inst, gc, g = inst[sl], gc[sl], g[sl]
    min_vox = fc_tr.min_vox(S.SRC_SPACING)
    gid, _ = fc_te.kept_ground_truth(gc, g, dataset)
    kept = (gid > 0) & (gid != fc_tr.IGNORE)
    ign = gc == comp_tr.IGNORE
    rows = []
    for kind, value, edge in RULES:
        p, merged = merge_small(inst, kind, value, edge, full, offset)
        s, _ = fc_tr.score_instances(p, gid, min_vox)
        npid = int(p.max()) + 1
        on_kept = np.bincount(p[kept], minlength=npid)
        total = np.bincount(p.ravel(), minlength=npid)
        on_ign = np.bincount(p[ign], minlength=npid)
        fair = sum(1 for i in range(1, npid) if on_kept[i] >= min_vox and on_ign[i] <= 0.5 * total[i])
        w, _ = S.whole_scores(p, g, gc, min_vox)
        rows.append(dict(scan=scan, rule=rule_name(kind, value, edge), n_merged=merged, n_gt=s['n_gt'],
                         n_pred=s['n_pred'], count_ok=s['count_ok'], count_ok_fair=fair == s['n_gt'],
                         all_clean=s['all_clean'], clean=s['clean'], matched_dice=s['matched_dice'], **w))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-set', choices=('verse_test', 'rsna'), default='verse_test')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    folder = os.path.join(PRED, args.test_set, 'instances')
    scans = sorted(f[:-7] for f in os.listdir(folder) if f.endswith('.nii.gz') and '.tmp' not in f)
    out = os.path.join(RES, f'postproc_{args.test_set}.csv')
    if os.path.exists(out):
        os.remove(out)
    with ProcessPoolExecutor(args.workers) as ex:
        for k, r in enumerate(ex.map(one, [(args.test_set, s) for s in scans])):
            fc_te.append(out, FIELDS, r)
            print(f'[{k + 1}/{len(scans)}] {r[0]["scan"]}: ' +
                  ', '.join(f'{x["rule"]} {x["n_pred"] - x["n_gt"]:+d}' for x in r), flush=True)


if __name__ == '__main__':
    main()
