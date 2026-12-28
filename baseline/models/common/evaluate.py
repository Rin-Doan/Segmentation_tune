"""Scores of a level map (uint8 VerSe numbers on the 0.7 mm grid of the prepared scan; 0 = no vertebra) against the
ground truth: the same rules as training_original, so the baselines and the pipeline (its stage-2 level maps) are
scored by one piece of code (evaluation/evaluate.py).

Levels (training_original/experiment3/level/test.py, its TotalSegmentator rule, which reads a label map): per
ground-truth vertebra, the predicted label on most of its voxels if that label covers >= MIN_SHARE of it, else
'missed' (wrong). Right = the same VerSe number (L6 = 25, T13 = 28). A scan is right when all its vertebrae are.
off_by = signed distance in levels along C1 .. C7, T1 .. T12, T13, L1 .. L6, S1.
Whole vertebrae (training_original/inference/stage1.py whole_scores): every ground-truth vertebra against the
predicted vertebrae (each label = one vertebra), Hungarian matching on Dice, label-blind; detected = matched Dice >=
DETECT_DICE; predicted vertebrae >= MIN_VOX voxels with at most half of them on unannotated bone (ground-truth
component 255 without a level: the sacrum, a vertebra the ground truth left out) count; the others are free.
VerSe challenge metrics (Sekuboyina et al., Med. Image Anal. 2021): Dice and Hausdorff distance of each ground-truth
vertebra with the predicted mask of the same label (a missing label: Dice 0, no Hausdorff distance), identification
(the centroid of the predicted mask of the same label is within 20 mm of the ground-truth centroid and is the
closest predicted centroid to it) and the localisation distance of the identified label's centroid.

RSNA2022: the most caudal ground-truth vertebra of each study is left out of every score. Those studies are
cervical CT, and that last vertebra is usually cut by the field of view. Its voxels are treated as ignore bone, so
a prediction there is neither required nor counted as an extra vertebra.
"""
import csv
import json
import os
import time
from collections import Counter, defaultdict

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from . import config as C

MIN_SHARE = 0.5
DETECT_DICE = 0.5
MIN_VOX = int(round(0.5 * 1000 / C.SRC_SPACING ** 3))     # 0.5 ml, as four_colour/training.py min_vox
IGNORE = 255
ID_MM = 20.0
ORDER = [1, 2, 3, 4, 5, 6, 7] + list(range(8, 20)) + [28] + list(range(20, 26)) + [26]
ANATOMY_ORDER = ('normal', 'L6', 'T13', '11T', 'L6+11T')
RESULTS_DIR = os.path.join(C.MODELS_DIR, 'evaluation', 'results')  # Spark / code-tree default


def results_root(paths=None):
    """Score files: cluster writes under <out>/evaluation/results on /vast; Spark keeps the code tree."""
    if paths and paths.get('eval'):
        return os.path.join(paths['eval'], 'results')
    return RESULTS_DIR


def name(v):
    return C.VERSE_NAME.get(int(v), str(int(v))) if v else 'missed'


def level_offset(p, g):
    if not p or p not in ORDER or g not in ORDER:
        return ''
    return ORDER.index(p) - ORDER.index(g)


def bbox_slices(*masks, margin=0, shape=None):
    lo, hi = None, None
    for m in masks:
        idx = [np.nonzero(m.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
        if any(len(i) == 0 for i in idx):
            continue
        l, h = np.array([i[0] for i in idx]), np.array([i[-1] + 1 for i in idx])
        lo, hi = (l, h) if lo is None else (np.minimum(lo, l), np.maximum(hi, h))
    if lo is None:
        return None
    shape = shape or masks[0].shape
    return tuple(slice(max(0, int(a) - margin), min(int(n), int(b) + margin)) for a, b, n in zip(lo, hi, shape))


def whole_scores(pred, gt, gcomp):
    """training_original/inference/stage1.py whole_scores (pred = any instance map; here the level map)."""
    vox_ml = C.SRC_SPACING ** 3 / 1000
    free = (gcomp == IGNORE) & (gt == 0) if gcomp is not None else np.zeros(gt.shape, bool)
    total = np.bincount(pred.ravel(), minlength=int(pred.max()) + 1)
    on_free = np.bincount(pred[free], minlength=len(total))
    p = np.where(free, 0, pred)
    m = (gt > 0) | (p > 0)
    g = gt[m].astype(np.int64)
    p = p[m].astype(np.int64)
    levels = np.unique(g[g > 0])
    pids = np.unique(p[p > 0])
    if len(levels) == 0:
        return dict(whole_n_gt=0), {}
    npp = int(p.max()) + 1 if len(p) else 1
    conf = np.bincount(g * npp + p, minlength=(int(g.max()) + 1) * npp).reshape(-1, npp)
    size_g = conf[levels].sum(1)
    best = np.zeros(len(levels))
    extra, fp = 0, 0.0
    if len(pids):
        size_p = conf[:, pids].sum(0)
        dice = 2 * conf[np.ix_(levels, pids)] / (size_g[:, None] + size_p[None, :])
        r, c = linear_sum_assignment(-dice)
        best[r] = dice[r, c]
        matched = {int(j) for i, j in zip(r, c) if dice[i, j] >= DETECT_DICE}
        own = (total[pids] >= MIN_VOX) & (on_free[pids] <= 0.5 * total[pids])
        extra = int(sum(own[j] and j not in matched for j in range(len(pids))))
        n_pred = int(own.sum())
        fp = float(conf[0, pids].sum() * vox_ml)
    else:
        n_pred = 0
    verts = {int(l): dict(whole_dice=float(best[i]), detected=bool(best[i] >= DETECT_DICE))
             for i, l in enumerate(levels)}
    return dict(whole_n_gt=len(levels), whole_n_pred=n_pred, whole_count_ok=int(n_pred == len(levels)),
                whole_dice=float(best.mean()), whole_detected=float(np.mean(best >= DETECT_DICE)),
                whole_extra=extra, whole_fp_ml=fp, whole_missed_ml=float(conf[levels, 0].sum() * vox_ml)), verts


def hausdorff(a, b):
    """Symmetric Hausdorff distance (mm) of two non-empty boolean masks (surface voxels)."""
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~sa, sampling=C.SRC_SPACING)
    db = ndimage.distance_transform_edt(~sb, sampling=C.SRC_SPACING)
    return float(max(da[sb].max(), db[sa].max()))


def union_slices(a, b, shape, margin=2):
    return tuple(slice(max(0, min(x.start, y.start) - margin), min(n, max(x.stop, y.stop) + margin))
                 for x, y, n in zip(a, b, shape))


def last_gt_level(gt):
    """Most caudal ground-truth vertebra, by the VerSe order C1 .. T12, T13, L1 .. L6."""
    levels = [int(v) for v in np.unique(gt) if v]
    ranked = [v for v in levels if v in ORDER]
    return max(ranked, key=ORDER.index) if ranked else None


def drop_last_vertebra(gt, gcomp):
    """Leave out the most caudal ground-truth vertebra. -> (gt, gcomp, dropped level or None).
    The dropped voxels become ignore bone (component 255), so a prediction on them is not an extra vertebra."""
    last = last_gt_level(gt)
    if last is None:
        return gt, gcomp, None
    dropped = gt == last
    gt = np.array(gt, copy=True)
    gt[dropped] = 0
    gcomp = np.zeros(gt.shape, np.uint8) if gcomp is None else np.array(gcomp, copy=True)
    gcomp[dropped] = IGNORE
    return gt, gcomp, last


def score_scan(pred, gt, gcomp, info):
    """-> (per-vertebra rows, scan row). info: scan, anatomy, fov, release."""
    sl = bbox_slices(gt > 0, pred > 0, margin=2)
    if sl is None:
        return [], None
    pred, gt = pred[sl], gt[sl]
    gcomp = gcomp[sl] if gcomp is not None else None
    levels = [int(v) for v in np.unique(gt) if v]
    pred_labels = [int(v) for v in np.unique(pred) if v]
    w, wverts = whole_scores(pred, gt, gcomp)
    spacing = np.array([C.SRC_SPACING] * 3)
    gobj = ndimage.find_objects(gt.astype(np.int32))
    pobj = ndimage.find_objects(pred.astype(np.int32))
    npred = np.bincount(pred.ravel(), minlength=256)
    g_cent = dict(zip(levels, np.array(ndimage.center_of_mass(gt > 0, gt, levels)).reshape(-1, 3) * spacing))
    p_cent = dict(zip(pred_labels, np.array(ndimage.center_of_mass(pred > 0, pred, pred_labels)).reshape(-1, 3)
                      * spacing)) if pred_labels else {}
    dropped = info.pop('dropped_number', None)
    id_cent = {k: v for k, v in p_cent.items() if k != dropped} if dropped else p_cent
    vrows = []
    for g in levels:
        gs = gobj[g - 1]
        gm = gt[gs] == g
        cnt = int(gm.sum())
        inside = pred[gs][gm]
        tl = np.bincount(inside, minlength=256)
        tl[0] = 0
        main = int(tl.argmax())
        share = tl[main] / cnt
        p = main if share >= MIN_SHARE else 0
        dice = 2 * int((inside == g).sum()) / (cnt + int(npred[g]))
        hd = np.nan
        if npred[g]:
            u = union_slices(gs, pobj[g - 1], gt.shape)
            hd = hausdorff(pred[u] == g, gt[u] == g)
        dist, identified = np.nan, 0
        if g in p_cent:
            dist = float(np.linalg.norm(p_cent[g] - g_cent[g]))
            closest = min(id_cent, key=lambda l: np.linalg.norm(id_cent[l] - g_cent[g])) if id_cent else None
            identified = int(dist < ID_MM and closest == g)
        vrows.append(dict(**info, level=name(g), number=g, region=C.region(g), voxels=cnt, pred=name(p),
                          right=int(p == g), off_by=level_offset(p, g), share=round(float(share), 3),
                          dice=round(dice, 4), hd_mm=round(hd, 2), whole_dice=round(wverts[g]['whole_dice'], 4),
                          detected=int(wverts[g]['detected']), centroid_mm=round(dist, 2), identified=identified))
    n = len(vrows)
    srow = dict(**info, n_gt=n, right=sum(r['right'] for r in vrows), all_right=int(all(r['right'] for r in vrows)),
                missed=sum(r['pred'] == 'missed' for r in vrows),
                dice=round(float(np.mean([r['dice'] for r in vrows])), 4),
                identified=sum(r['identified'] for r in vrows),
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in w.items()},
                gt=' '.join(r['level'] for r in vrows), pred=' '.join(r['pred'] for r in vrows),
                labels=' '.join(name(l) for l in sorted(pred_labels, key=lambda l: ORDER.index(l) if l in ORDER else 99)))
    if info.get('dropped'):
        srow['dropped'] = info['dropped']
    return vrows, srow


def scan_info(dataset, scan, gt_levels, split_rows):
    if dataset == 'verse':
        r = split_rows[scan]
        return dict(scan=scan, anatomy=r['anatomy'], fov=r['fov'],
                    release=r.get('exp2_test_reason') or r.get('release', ''))
    top = max(gt_levels) if gt_levels else 0
    return dict(scan=scan, anatomy='normal', fov='C' if top <= 7 else 'C+T', release='RSNA2022')


# ----------------------------------------------------------------------------------------------- one set
def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def pct(a, b):
    return f'{a}/{b} ({100 * a / b:.1f} %)' if b else '-'


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def mean(rows, key, digits=3):
    v = np.array([fnum(r[key]) for r in rows], np.float64)
    v = v[~np.isnan(v)]
    return f'{v.mean():.{digits}f}' if len(v) else '-'


def headline(vrows, srows):
    """The comparison numbers of one method on one set (rows as read from the CSV files: strings)."""
    n, ns = len(vrows), len(srows)
    i = lambda r, k: int(float(r[k])) if r.get(k, '') != '' else 0
    tr = [r for r in srows if r['anatomy'] not in ('normal', '')]
    return {
        'vertebrae right': pct(sum(i(r, 'right') for r in vrows), n),
        'scans all right': pct(sum(i(r, 'all_right') for r in srows), ns),
        'transitional scans right': pct(sum(i(r, 'all_right') for r in tr), len(tr)),
        'vertebrae missed': pct(sum(r['pred'] == 'missed' for r in vrows), n),
        'Dice (same label)': mean(vrows, 'dice'),
        'Hausdorff (mm)': mean(vrows, 'hd_mm', 1),
        'id rate': pct(sum(i(r, 'identified') for r in vrows), n),
        'whole Dice': mean(vrows, 'whole_dice'),
        'detected': pct(sum(i(r, 'detected') for r in vrows), n),
        'count ok': pct(sum(i(r, 'whole_count_ok') for r in srows), ns),
        'extra / scan': mean(srows, 'whole_extra', 2),
    }


def summary_md(title, test_set, vrows, srows, info):
    L = [f'# {title}: {test_set}', '',
         f'{len(srows)} scans, {len(vrows)} ground-truth vertebrae. {info}', '',
         f'Right = the predicted label on >= {MIN_SHARE:.0%} of the ground-truth vertebra is its level (else missed); '
         f'whole = label-blind Hungarian matching (detected: Dice >= {DETECT_DICE}); Dice / Hausdorff / id rate = '
         f'VerSe challenge metrics (common/evaluate.py).'
         + (' RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.'
            if test_set == 'rsna' else ''),
         '', '| | |', '|---|---|']
    L += [f'| {k} | {v} |' for k, v in headline(vrows, srows).items()]
    for key, title_ in (('anatomy', 'anatomy'), ('fov', 'field of view'), ('release', 'release'),
                        ('region', 'region')):
        groups = defaultdict(list)
        for r in vrows:
            groups[r[key]].append(r)
        if len(groups) < 2:
            continue
        sgroups = defaultdict(list)
        if key != 'region':
            for r in srows:
                sgroups[r[key]].append(r)
        order = sorted(groups, key=lambda g: (ANATOMY_ORDER.index(g) if g in ANATOMY_ORDER else 99, g))
        L += ['', f'## By {title_}', '', '| | vertebrae | right | Dice |' + (' scans | scans right |' if sgroups else ''),
              '|---|---|---|---|' + ('---|---|' if sgroups else '')]
        for g in order:
            v = groups[g]
            line = (f'| {g or "-"} | {len(v)} | {pct(sum(int(float(r["right"])) for r in v), len(v))} | '
                    f'{mean(v, "dice")} |')
            if sgroups:
                s = sgroups[g]
                line += f' {len(s)} | {pct(sum(int(float(r["all_right"])) for r in s), len(s))} |'
            L.append(line)
    wrong = Counter((r['level'], r['pred']) for r in vrows if not int(float(r['right'])))
    if wrong:
        L += ['', '## Most frequent level errors (true -> predicted)', '']
        L += [f'- {a} -> {b}: {c}' for (a, b), c in wrong.most_common(15)]
    return '\n'.join(L) + '\n'


def result_dir(name, checkpoint, test_set, paths=None):
    return os.path.join(results_root(paths), name, checkpoint, test_set)


def evaluate_set(paths, name, title, checkpoint, test_set, dataset, scans, pred_dir, limit=False):
    """Score every scan of a set that has a level map in pred_dir -> per_vertebra.csv, per_scan.csv, summary.md in
    evaluation/results/<name>/<checkpoint>/<test_set>/ (scans without a level map are listed, not scored)."""
    split_rows = C.read_split()
    vrows, srows, missing = [], [], []
    t0 = time.time()
    for scan in scans:
        pp = C.find_volume(pred_dir, scan)
        if pp is None:
            missing.append(scan)
            continue
        gt = C.load_gt(dataset, scan, paths)
        pred = np.asarray(nib.load(pp).dataobj).astype(np.uint8)
        if pred.shape != gt.shape:
            raise ValueError(f'{scan}: level map {pred.shape} vs ground truth {gt.shape}')
        gcomp = C.load_comp(dataset, scan, paths)
        info = scan_info(dataset, scan, [int(v) for v in np.unique(gt) if v], split_rows)
        if dataset == 'rsna':
            gt, gcomp, dropped = drop_last_vertebra(gt, gcomp)
            if dropped is not None:
                info['dropped'] = C.VERSE_NAME.get(int(dropped), str(int(dropped)))
                info['dropped_number'] = dropped
        v, s = score_scan(pred, gt, gcomp, info)
        vrows += v
        if s is not None:
            srows.append(s)
    out = result_dir(name, checkpoint, test_set, paths)
    if limit:
        out += '_limit'
    write_csv(os.path.join(out, 'per_vertebra.csv'), vrows)
    write_csv(os.path.join(out, 'per_scan.csv'), srows)
    note = f'Level maps: {pred_dir}.' + (f' {len(missing)} scans without a level map (not scored): '
                                         f'{" ".join(missing[:10])}{" ..." if len(missing) > 10 else ""}.'
                                         if missing else '')
    with open(os.path.join(out, 'summary.md'), 'w') as f:
        f.write(summary_md(title, test_set, read_csv(os.path.join(out, 'per_vertebra.csv')) if vrows else [],
                           read_csv(os.path.join(out, 'per_scan.csv')) if srows else [], note))
    with open(os.path.join(out, 'run.json'), 'w') as f:
        json.dump(dict(name=name, title=title, checkpoint=checkpoint, test_set=test_set, pred_dir=pred_dir,
                       scored=len(srows), missing=missing, time=time.strftime('%Y-%m-%d %H:%M:%S'),
                       drop_last_vertebra=dataset == 'rsna'), f, indent=2)
    print(f'{title} on {test_set}: {len(srows)} scans scored in {time.time() - t0:.0f} s -> {out}/summary.md',
          flush=True)
    return out
