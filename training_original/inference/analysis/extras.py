"""Why does stage 1 fail the vertebra count where 4-colour on ground-truth components does not?

For every VerSe test scan: the saved stage 1 instances against the ground truth. Every predicted vertebra that the
kept scoring counts (>= MIN_INST_ML on kept ground-truth part voxels) but that is not Hungarian-matched to a kept
ground-truth vertebra is an "extra". Each extra is described by where its voxels lie:
  kept        kept part voxels of a ground-truth vertebra (the one it takes most from is named)
  ign_level   ground-truth component 255 with a level (C1, C2, a cut vertebra on the scan edge, a geometry failure)
  ign_free    ground-truth component 255 without a level (sacrum / S1, bone the ground truth left out)
  background  no bone in the ground truth (false-positive bone of the components model)
home = the largest of these. Same scoring as stage1.py / four_colour test.py (score_instances).

  uv run analysis/extras.py           # -> analysis/results/extras.csv, extras_scans.csv
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stage1 as S  # noqa: E402

fc_tr, fc_te, comp_tr, comp_te = S.fc_tr, S.fc_te, S.comp_tr, S.comp_te
PATHS = comp_tr.PATHS['spark']
PRED = '/home/rindoan/Documents/PhD/Data/segmentation/experiment2/inference/stage1/verse_test'
RES = os.path.join(HERE, 'results')
ML = S.SRC_SPACING ** 3 / 1000
EXTRA_FIELDS = ['scan', 'fov', 'pred_id', 'home', 'home_level', 'at_edge', 'total_ml', 'kept_ml', 'kept_from',
                'kept_from_share', 'ign_level_ml', 'ign_free_ml', 'background_ml', 'position']
SCAN_FIELDS = ['scan', 'fov', 'n_gt', 'n_pred', 'n_extra', 'n_missing', 'count_ok', 'all_clean']


def edge_levels(g):
    """Levels touching a face of the volume (cut vertebrae)."""
    out = set()
    for ax in range(3):
        for idx in (0, -1):
            face = np.take(g, idx, axis=ax)
            out |= set(int(v) for v in np.unique(face[face > 0]))
    return out


def one(scan):
    fov = FOV.get(scan, '')
    inst = np.asarray(nib.load(os.path.join(PRED, 'instances', scan + '.nii.gz')).dataobj).astype(np.int32)
    _, gc = comp_tr.load_comp('verse', scan, PATHS)
    g = comp_te.load_gt('verse', scan, PATHS, gc.shape)
    edges = edge_levels(g)
    sl = comp_te.bbox_slices(gc > 0, g > 0, inst > 0)
    inst, gc, g = inst[sl], gc[sl], g[sl]
    min_vox = fc_tr.min_vox(S.SRC_SPACING)
    gid, slot = fc_te.kept_ground_truth(gc, g, 'verse')
    s, verts = fc_tr.score_instances(inst, gid, min_vox)
    by_slot = {v: k for k, v in slot.items()}
    kept = (gid > 0) & (gid != fc_tr.IGNORE)
    npid = int(inst.max()) + 1
    on_kept = np.bincount(inst[kept], minlength=npid)
    counted = [i for i in range(1, npid) if on_kept[i] >= min_vox]
    gids = np.unique(gid[kept])
    conf = np.bincount(gid[kept].astype(np.int64) * npid + inst[kept], minlength=(int(gids.max()) + 1) * npid
                       ).reshape(-1, npid)[gids]
    size_g = conf.sum(1)
    dice = 2 * conf[:, counted] / (size_g[:, None] + on_kept[counted][None, :])
    r, c = linear_sum_assignment(-dice)
    matched = {counted[j] for i, j in zip(r, c) if dice[i, j] > 0}
    extras = [p for p in counted if p not in matched]
    ign = gc == comp_tr.IGNORE
    rows = []
    z_kept = np.nonzero(kept.any((1, 2)))[0]
    for p in extras:
        m = inst == p
        kv = gid[m & kept]
        lv = g[m & ign & (g > 0)]
        parts = dict(kept=kv.size, ign_level=lv.size, ign_free=int((m & ign & (g == 0)).sum()),
                     background=int((m & (gc == 0) & (g == 0)).sum()))
        home = max(parts, key=parts.get)
        kept_from, share = '', 0.0
        if kv.size:
            k = np.bincount(kv).argmax()
            kept_from = fc_tr.level_name(by_slot[k - 1], 'verse')
            share = float((kv == k).sum() / size_g[list(gids).index(k)])
        home_level, at_edge = '', ''
        if home == 'ign_level':
            lvl = int(np.bincount(lv).argmax())
            home_level, at_edge = fc_tr.level_name(lvl, 'verse'), lvl in edges
        zc = np.nonzero(m.any((1, 2)))[0].mean()
        pos = 'above' if zc < z_kept[0] else 'below' if zc > z_kept[-1] else 'inside'
        rows.append(dict(scan=scan, fov=fov, pred_id=p, home=home, home_level=home_level, at_edge=at_edge,
                         total_ml=m.sum() * ML, kept_ml=parts['kept'] * ML, kept_from=kept_from,
                         kept_from_share=share, ign_level_ml=parts['ign_level'] * ML, ign_free_ml=parts['ign_free'] * ML,
                         background_ml=parts['background'] * ML, position=pos))
    srow = dict(scan=scan, fov=fov, n_gt=s['n_gt'], n_pred=s['n_pred'], n_extra=len(extras),
                n_missing=s['n_gt'] - len(matched), count_ok=s['count_ok'], all_clean=s['all_clean'])
    return srow, rows


def init():
    global FOV
    FOV = comp_te.fov_of_scans()


FOV = comp_te.fov_of_scans()

if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    with open(fc_te.SPLIT_CSV) as f:
        scans = sorted(r['scan'] for r in csv.DictReader(f) if r['split'] == 'test')
    srows, erows = [], []
    with ProcessPoolExecutor(4, initializer=init) as ex:
        for k, (s, e) in enumerate(ex.map(one, scans)):
            srows.append(s)
            erows += e
            print(f'[{k + 1}/{len(scans)}] {s["scan"]}: n_gt {s["n_gt"]} n_pred {s["n_pred"]} extras '
                  f'{[(r["home"], r["home_level"], round(r["kept_ml"], 1)) for r in e]}', flush=True)
    for name, fields, rows in (('extras.csv', EXTRA_FIELDS, erows), ('extras_scans.csv', SCAN_FIELDS, srows)):
        with open(os.path.join(RES, name), 'w', newline='') as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)
