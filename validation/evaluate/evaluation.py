"""Zero-shot TotalSegmentator on every prepared VerSe scan: predict, save, score.

Model: TotalSegmentator's vertebrae model (part 2 = Dataset292, v2.0.0 weights), as released, no RSNA data.

Input: the RAW prepared CT of ../prepare/prepare.py (0.7 mm, HU clipped to [-200, 1800], whole scan). No ground-truth
bone mask is applied, unlike /home/rindoan/validation/code/predict.py (which masked the CT with the GT vertebrae).
The clip changes nothing for TotalSegmentator: its CT normalisation clips at [-96, 1514] HU.

Orientation: the prepared arrays are (superior -> inferior, anterior -> posterior, right -> left) but their NIfTI affine
is the identity. TotalSegmentator reorients to RAS from the affine, so the true affine
[[0, 0, -s], [0, -s, 0], [-s, 0, 0]] is used for the network (identity affine: zero-shot Dice 0.02 instead of 0.95).

Inference: nnU-Net's own preprocessing (resampling to 1.5 mm, order 3; CT normalisation of the plans), sliding window
(step 0.5, Gaussian, no mirroring: the checkpoint was trained without), logits resampled to the 0.7 mm grid
(trilinear) and argmax, one channel at a time (running argmax), as nnU-Net's export does without holding all
27 channels at 0.7 mm. Labels are saved in VerSe numbers: 1-7 C1-C7, 8-19 T1-T12, 20-24 L1-L5, and TotalSegmentator's
S1 -> 26 and sacrum -> 27 (VerSe's L6 = 25 and T13 = 28 do not exist in TotalSegmentator).

Metrics (every ground-truth vertebra, 0.7 mm grid):
  dice          level-aware Dice: prediction label L vs ground-truth label L
  dice_matched  Dice with the prediction label given to it by a one-to-one best match (Hungarian on Dice): shape
                only, naming ignored
  recall_bone   share of its voxels labelled as any vertebra
  status        correct (most of it is labelled with its own level) | shift_up_1 / shift_down_1 (named one level
                above / below, e.g. C7 called C6 / T1) | shift_2plus | missed (< 50 % labelled as any vertebra) |
                no_ts_label (L6, T13: TotalSegmentator has no such class; excluded from the level-aware summary)
  identified    VerSe identification: the centroid of prediction label L is within ID_MM (20 mm) of the GT centroid
                of L, and L is the GT vertebra closest to it; loc_err_mm = that distance
  assd_mm, hd95_mm  surface distances of prediction label L vs GT label L (NaN when L is not predicted or lies far
                away, see MAX_SURFACE_CROP)
Per scan: fg_dice (any vertebra vs any vertebra), means of the above, n_extra = prediction labels >= MIN_PRED_MM3 that
are not in the ground truth (often vertebrae at the scan edge that VerSe did not annotate), field of view (regions in
the ground truth) and its top / bottom vertebra.

Outputs
  <out>/predictions/<scan>.nii.gz            uint8 labels (VerSe numbers), same grid and affine as the prepared GT
  results/per_scan.csv, results/per_vertebra.csv, results/failures.csv, results/summary.md (next to this file)
Resumable: a scan already in per_scan.csv is skipped; a saved prediction without metrics is only scored.

    uv run evaluation.py -s                  # Spark paths (SPARK_* below)
    uv run evaluation.py -c                  # cluster paths (CLUSTER_* below); no flag = same as -c
    uv run evaluation.py -s --limit 3        # first 3 scans (test)
    uv run evaluation.py -s --scans sub-gl003_dir-ax,sub-verse004
    uv run evaluation.py -s --metrics-only   # rescore every saved prediction (new csv), no inference
    uv run evaluation.py -s --summary-only   # rewrite summary.md from the csv files
On the Spark use ./run_evaluation.sh (tmux 'run', 64 GB memory cap); on the cluster sbatch evaluation.sh.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import nibabel as nib
import numpy as np
import pandas as pd
import psutil
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(HERE, 'results')

TS_MODEL = ('Dataset292_TotalSegmentator_part2_vertebrae_1532subj/'
            'nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres')
CHECKPOINT = 'checkpoint_final.pth'

SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
SPARK_VERSE = os.path.join(SPARK_DATA, 'Verse')
SPARK_TS = os.path.join(SPARK_DATA, 'totalsegmentator_weights', TS_MODEL)
SPARK_OUT = os.path.join(SPARK_DATA, 'segmentation/validation/zero_shot')

CLUSTER_DATA = '/vast/s222440401'
CLUSTER_VERSE = os.path.join(CLUSTER_DATA, 'Verse_validation')
CLUSTER_TS = os.path.join(CLUSTER_DATA, 'totalsegmentator_weights', TS_MODEL)
CLUSTER_OUT = os.path.join(CLUSTER_DATA, 'segmentation/validation/zero_shot')

SPACING = 0.7                 # mm, prepared grid (isotropic)
VOX_MM3 = SPACING ** 3
MIN_PRED_MM3 = 1000.0         # a prediction label smaller than this counts as absent (identification, n_extra)
ID_MM = 20.0                  # VerSe identification radius
MAX_SURFACE_CROP = 40e6       # voxels; larger crops (prediction label far from the GT vertebra) -> no surface metric
MIN_FREE_GB = 24.0            # free RAM needed before the next inference (GB10: GPU memory = system RAM)
BIG_SCAN = 0.6e9              # voxels; before inferring a scan this big, wait for pending scoring jobs
METRIC_WORKERS = 2
N_LAB = 32                    # label range used for the confusion matrix (VerSe numbers < 29)

# TotalSegmentator part 2: 26 = C1 ... 20 = C7, 19 = T1 ... 8 = T12, 7 = L1 ... 3 = L5, 2 = S1, 1 = sacrum
TS_TO_VERSE = np.zeros(27, dtype=np.uint8)
TS_TO_VERSE[26:19:-1] = np.arange(1, 8)
TS_TO_VERSE[19:7:-1] = np.arange(8, 20)
TS_TO_VERSE[7:2:-1] = np.arange(20, 25)
TS_TO_VERSE[2] = 26
TS_TO_VERSE[1] = 27

NAMES = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
         **{i: f'L{i - 19}' for i in range(20, 25)}, 25: 'L6', 26: 'S1', 27: 'sacrum', 28: 'T13'}
NO_TS_LABEL = (25, 28)        # L6, T13


def position(label):
    """Rank along the spine (C1 = 1 ... T12 = 19, T13 = 19.5, L1 = 20 ... L6 = 25, S1 = 26, sacrum = 27)."""
    return 19.5 if label == 28 else float(label)


def region(label):
    if 1 <= label <= 7:
        return 'C'
    if 8 <= label <= 19 or label == 28:
        return 'T'
    if 20 <= label <= 25:
        return 'L'
    return 'S'


def true_affine(s=SPACING):
    """Affine of the prepared arrays: axis 0 superior -> inferior, 1 anterior -> posterior, 2 right -> left."""
    return np.array([[0, 0, -s, 0], [0, -s, 0, 0], [-s, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


# ------------------------------------------------------------------------------------------------ inference
def predictor(model_dir, device):
    import torch  # noqa: F401
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,   # axes from checkpoint (none)
                        perform_everything_on_device=device.type == 'cuda', device=device,
                        verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(model_dir, use_folds=(0,), checkpoint_name=CHECKPOINT)
    assert list(p.plans_manager.transpose_forward) == [0, 1, 2]
    print(f'model {model_dir}/fold_0/{CHECKPOINT}: spacing {p.configuration_manager.spacing}, '
          f'mirroring {p.allowed_mirroring_axes}', flush=True)
    return p


def logits_to_labels(logits, shape, device):
    """argmax after trilinear resampling of the logits to `shape`, one channel at a time (as nnU-Net's export)."""
    import torch
    best = arg = None
    for c in range(logits.shape[0]):
        up = torch.nn.functional.interpolate(logits[c][None, None].to(device, torch.float32), size=tuple(shape),
                                             mode='trilinear', align_corners=False)[0, 0]
        if best is None:
            best, arg = up, torch.zeros(up.shape, dtype=torch.uint8, device=device)
        else:
            win = up > best                         # strict: ties keep the lower label, like argmax
            arg[win] = c
            best = torch.maximum(best, up)
        del up
    out = arg.cpu().numpy()
    del best, arg
    return out


def predict_scan(pred, ct, device):
    """Prepared CT (z, y, x) float32 -> uint8 labels in VerSe numbers on the same grid."""
    import torch
    from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
    aff = true_affine()
    ornt = io_orientation(aff)
    ras = nib.Nifti1Image(ct, aff).as_reoriented(ornt)                 # what NibabelIOWithReorient does
    data = np.asarray(ras.dataobj, dtype=np.float32).transpose(2, 1, 0)[None]
    spacing = np.sqrt((ras.affine[:3, :3] ** 2).sum(0))[::-1]
    with torch.inference_mode():
        pp = pred.configuration_manager.preprocessor_class(verbose=False)
        x, _, props = pp.run_case_npy(data, None, {'spacing': list(spacing)}, pred.plans_manager,
                                      pred.configuration_manager, pred.dataset_json)
        del data
        logits = pred.predict_logits_from_preprocessed_data(torch.from_numpy(x))
        del x
        shape = props['shape_after_cropping_and_before_resampling']
        try:
            lab = logits_to_labels(logits, shape, device)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            lab = logits_to_labels(logits, shape, torch.device('cpu'))
        del logits
    full = np.zeros(props['shape_before_cropping'], np.uint8)
    full[tuple(slice(a, b) for a, b in props['bbox_used_for_cropping'])] = lab
    del lab
    back_ornt = ornt_transform(axcodes2ornt('RAS'), ornt)              # what NibabelIOWithReorient.write_seg does
    back = nib.Nifti1Image(full.transpose(2, 1, 0), ras.affine).as_reoriented(back_ornt)
    assert np.allclose(back.affine, aff, atol=1e-3), back.affine
    out = TS_TO_VERSE[np.asarray(back.dataobj)]
    assert out.shape == ct.shape, (out.shape, ct.shape)
    return out


# ------------------------------------------------------------------------------------------------ metrics
def confusion(gt, pr):
    """(N_LAB, N_LAB) voxel counts, GT label x prediction label, in slabs (scans up to 1.4 G voxels)."""
    conf = np.zeros(N_LAB * N_LAB, np.int64)
    step = max(1, int(64e6 // (gt.shape[1] * gt.shape[2])))
    for z in range(0, gt.shape[0], step):
        g = gt[z:z + step].astype(np.int32).ravel()
        conf += np.bincount(g * N_LAB + pr[z:z + step].ravel(), minlength=N_LAB * N_LAB)
    return conf.reshape(N_LAB, N_LAB)


def centroids(vol, boxes, labels):
    """{label: centroid in mm (axis 0, 1, 2)} from the label's bounding box."""
    out = {}
    for lab in labels:
        box = boxes[lab - 1] if lab - 1 < len(boxes) else None
        if box is None:
            continue
        c = ndimage.center_of_mass(vol[box] == lab)
        out[lab] = (np.array(c) + [s.start for s in box]) * SPACING
    return out


def surface_distances(a, b):
    """(ASSD, HD95) in mm of two boolean crops; HD95 = max of the two directed 95th percentiles."""
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    if not sa.any() or not sb.any():
        return np.nan, np.nan
    d_ab = ndimage.distance_transform_edt(~sb, sampling=SPACING)[sa]
    d_ba = ndimage.distance_transform_edt(~sa, sampling=SPACING)[sb]
    assd = (d_ab.sum() + d_ba.sum()) / (len(d_ab) + len(d_ba))
    return float(assd), float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)))


def union_box(b1, b2, shape, margin=3):
    lo = [max(0, min(x.start, y.start) - margin) for x, y in zip(b1, b2)]
    hi = [min(n, max(x.stop, y.stop) + margin) for x, y, n in zip(b1, b2, shape)]
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def fov_class(regions):
    return '+'.join(r for r in 'CTL' if r in regions) or 'none'


def score_scan(job):
    """Metrics of one saved prediction -> (scan row, vertebra rows). Runs in a worker process."""
    scan, gt_path, pred_path, meta = job
    t0 = time.time()
    gt = np.asarray(nib.load(gt_path).dataobj)
    gt = np.rint(gt).astype(np.uint8) if gt.dtype.kind == 'f' else gt.astype(np.uint8)
    pr = np.asarray(nib.load(pred_path).dataobj).astype(np.uint8)
    assert gt.shape == pr.shape, (scan, gt.shape, pr.shape)
    conf = confusion(gt, pr)
    gt_vox, pr_vox = conf.sum(1), conf.sum(0)
    gt_labels = [l for l in range(1, N_LAB) if gt_vox[l] > 0]
    min_pred = MIN_PRED_MM3 / VOX_MM3
    pr_labels = [l for l in range(1, N_LAB) if pr_vox[l] >= min_pred]
    gt_boxes, pr_boxes = ndimage.find_objects(gt), ndimage.find_objects(pr)
    gt_c, pr_c = centroids(gt, gt_boxes, gt_labels), centroids(pr, pr_boxes, pr_labels)

    # one-to-one best match on Dice (shape only)
    matched = {}
    if gt_labels and pr_labels:
        dm = np.array([[2 * conf[g, p] / (gt_vox[g] + pr_vox[p]) for p in pr_labels] for g in gt_labels])
        rows, cols = linear_sum_assignment(-dm)
        matched = {gt_labels[r]: (pr_labels[c], dm[r, c]) for r, c in zip(rows, cols)}

    gt_pos = {g: position(g) for g in gt_labels}
    verts = []
    for g in gt_labels:
        row = dict(scan=scan, subject=meta['subject'], release=meta['release'], level=NAMES.get(g, str(g)),
                   label=g, region=region(g), voxels=int(gt_vox[g]))
        has_ts = g not in NO_TS_LABEL
        row['dice'] = 2 * conf[g, g] / (gt_vox[g] + pr_vox[g]) if has_ts else np.nan
        m = matched.get(g)
        row['dice_matched'] = m[1] if m else 0.0
        row['matched_label'] = NAMES.get(m[0], '') if m else ''
        bone = conf[g, 1:].sum()
        row['recall_bone'] = bone / gt_vox[g]
        maj = int(np.argmax(conf[g, 1:]) + 1)
        row['majority_label'] = NAMES.get(maj, str(maj)) if bone else ''
        row['majority_share'] = conf[g, maj] / gt_vox[g] if bone else 0.0
        if not has_ts:
            status = 'no_ts_label'
        elif row['recall_bone'] < 0.5:
            status = 'missed'
        elif maj == g:
            status = 'correct'
        else:
            d = position(maj) - position(g)
            status = 'shift_down_1' if d == 1 else 'shift_up_1' if d == -1 else 'shift_2plus'
        row['status'] = status
        # VerSe identification
        row['identified'], row['loc_err_mm'] = (0, np.nan) if has_ts else (np.nan, np.nan)
        if has_ts and g in pr_c and g in gt_c:
            dist = {h: float(np.linalg.norm(pr_c[g] - c)) for h, c in gt_c.items()}
            row['loc_err_mm'] = dist[g]
            row['identified'] = int(dist[g] <= ID_MM and min(dist, key=dist.get) == g)
        # surface distances of the level-aware masks
        row['assd_mm'] = row['hd95_mm'] = np.nan
        if has_ts and pr_vox[g] > 0 and g - 1 < len(pr_boxes) and pr_boxes[g - 1] is not None:
            box = union_box(gt_boxes[g - 1], pr_boxes[g - 1], gt.shape)
            if np.prod([s.stop - s.start for s in box]) <= MAX_SURFACE_CROP:
                row['assd_mm'], row['hd95_mm'] = surface_distances(gt[box] == g, pr[box] == g)
        if g in gt_c:
            row['gt_centroid_mm'] = ' '.join(f'{v:.1f}' for v in gt_c[g])
        verts.append(row)

    regions = {region(g) for g in gt_labels}
    order = sorted(gt_labels, key=position)
    fg_inter = conf[1:, 1:].sum()
    gt_fg, pr_fg = gt_vox[1:].sum(), pr_vox[1:].sum()
    extra = [p for p in pr_labels if p not in gt_labels]
    v = pd.DataFrame(verts)
    sup = v[v.status != 'no_ts_label'] if len(v) else v
    srow = dict(scan=scan, subject=meta['subject'], release=meta['release'], shape='x'.join(map(str, gt.shape)),
                fov=fov_class(regions), top=NAMES.get(order[0], '') if order else '',
                bottom=NAMES.get(order[-1], '') if order else '', n_gt=len(gt_labels), n_pred=len(pr_labels),
                n_extra=len(extra), extra=' '.join(NAMES.get(p, str(p)) for p in extra),
                fg_dice=2 * fg_inter / (gt_fg + pr_fg) if gt_fg + pr_fg else np.nan,
                dice=sup.dice.mean() if len(sup) else np.nan,
                dice_matched=v.dice_matched.mean() if len(v) else np.nan,
                id_rate=sup.identified.mean() if len(sup) else np.nan,
                n_correct=int((v.status == 'correct').sum()) if len(v) else 0,
                n_shifted=int(v.status.str.startswith('shift').sum()) if len(v) else 0,
                n_missed=int((v.status == 'missed').sum()) if len(v) else 0,
                n_no_ts_label=int((v.status == 'no_ts_label').sum()) if len(v) else 0,
                assd_mm=sup.assd_mm.median() if len(sup) else np.nan,
                hd95_mm=sup.hd95_mm.median() if len(sup) else np.nan,
                infer_s=meta.get('infer_s', np.nan), score_s=round(time.time() - t0, 1))
    return srow, verts


# ------------------------------------------------------------------------------------------------ bookkeeping
SCAN_COLS = ['scan', 'subject', 'release', 'shape', 'fov', 'top', 'bottom', 'n_gt', 'n_pred', 'n_extra', 'extra',
             'fg_dice', 'dice', 'dice_matched', 'id_rate', 'n_correct', 'n_shifted', 'n_missed', 'n_no_ts_label',
             'assd_mm', 'hd95_mm', 'infer_s', 'score_s']
VERT_COLS = ['scan', 'subject', 'release', 'level', 'label', 'region', 'voxels', 'dice', 'dice_matched',
             'matched_label', 'recall_bone', 'majority_label', 'majority_share', 'status', 'identified', 'loc_err_mm',
             'assd_mm', 'hd95_mm', 'gt_centroid_mm']


def append_csv(path, cols, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.5f}' if isinstance(v, (float, np.floating)) and not np.isnan(v) else
                            ('' if isinstance(v, (float, np.floating)) else v)) for k, v in r.items()})


def finished_scans(path):
    if not os.path.exists(path):
        return set()
    return set(pd.read_csv(path, usecols=['scan'])['scan'].astype(str))


def log_failure(scan, stage, err):
    append_csv(os.path.join(RESULT_DIR, 'failures.csv'), ['time', 'scan', 'stage', 'error'],
               [dict(time=time.strftime('%F %T'), scan=scan, stage=stage, error=f'{type(err).__name__}: {err}')])


def scan_list(root):
    log = pd.read_csv(os.path.join(root, 'prepare_log.csv'), dtype=str)
    log = log[log.status == 'success']
    out = []
    for r in log.itertuples():
        img = os.path.join(root, 'images_nii', r.scan + '.nii.gz')
        seg = os.path.join(root, 'segmentations_nii', r.scan + '.nii.gz')
        if os.path.exists(img) and os.path.exists(seg):
            shape = [int(x) for x in r.image_shape.split('x')]
            out.append(dict(scan=r.scan, subject=r.subject, release=r.release, img=img, seg=seg,
                            voxels=int(np.prod(shape))))
    return out


# ------------------------------------------------------------------------------------------------ summary
def boot_ci(df, col, n=2000, seed=0):
    """95 % bootstrap CI of the vertebra mean of `col`, resampling subjects."""
    d = df[['subject', col]].dropna()
    if d.empty:
        return np.nan, np.nan
    g = d.groupby('subject')[col].agg(['sum', 'count'])
    s, c = g['sum'].to_numpy(), g['count'].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def vert_table(v, by):
    sup = v[v.status != 'no_ts_label']
    g = sup.groupby(by, sort=False)
    t = pd.DataFrame({
        'vertebrae': g.size(),
        'dice': g.dice.mean(), 'dice_median': g.dice.median(), 'dice_matched': g.dice_matched.mean(),
        'id_rate': g.identified.mean(), 'assd_mm_median': g.assd_mm.median(), 'hd95_mm_median': g.hd95_mm.median(),
        'correct': g.status.apply(lambda s: (s == 'correct').mean()),
        'shift_up_1': g.status.apply(lambda s: (s == 'shift_up_1').mean()),
        'shift_down_1': g.status.apply(lambda s: (s == 'shift_down_1').mean()),
        'shift_2plus': g.status.apply(lambda s: (s == 'shift_2plus').mean()),
        'missed': g.status.apply(lambda s: (s == 'missed').mean())})
    return t


def md(df, floatfmt=3):
    return '```\n' + df.to_string(float_format=lambda x: f'{x:.{floatfmt}f}') + '\n```'


def write_summary(n_total):
    sp, vp = os.path.join(RESULT_DIR, 'per_scan.csv'), os.path.join(RESULT_DIR, 'per_vertebra.csv')
    if not os.path.exists(sp) or not os.path.exists(vp):
        return
    s = pd.read_csv(sp, dtype={'scan': str, 'subject': str})
    v = pd.read_csv(vp, dtype={'scan': str, 'subject': str})
    sup = v[v.status != 'no_ts_label']
    fp = os.path.join(RESULT_DIR, 'failures.csv')
    failed = sorted(set(pd.read_csv(fp).scan) - set(s.scan)) if os.path.exists(fp) else []
    lines = ['# Zero-shot TotalSegmentator on VerSe', '',
             f'{len(s)} of {n_total} prepared VerSe scans scored ({s.subject.nunique()} subjects), '
             f'{len(v)} ground-truth vertebrae ({(v.status == "no_ts_label").sum()} of them L6 / T13, which '
             f'TotalSegmentator cannot name: left out of the level-aware numbers). Scans that failed: {len(failed)}'
             + (f' ({", ".join(failed[:10])}{" ..." if len(failed) > 10 else ""})' if failed else '') + '.', '',
             'Input: raw prepared CT (0.7 mm, no ground-truth mask). Model: TotalSegmentator vertebrae (Dataset292), '
             'zero-shot. dice = level-aware; dice_matched = one-to-one best match (shape only); id_rate = VerSe '
             f'identification (centroid within {ID_MM:.0f} mm and closest); status = how most of the vertebra was '
             'named (shift_down_1 = called the level below, e.g. C7 -> T1).', '']
    lo, hi = boot_ci(sup, 'dice')
    ilo, ihi = boot_ci(sup, 'identified')
    lines += ['## All vertebrae', '',
              f'- level-aware Dice {sup.dice.mean():.3f} [95 % CI {lo:.3f}, {hi:.3f}] (median {sup.dice.median():.3f})',
              f'- shape-only (matched) Dice {v.dice_matched.mean():.3f}',
              f'- identification rate {sup.identified.mean():.3f} [95 % CI {ilo:.3f}, {ihi:.3f}]',
              f'- ASSD median {sup.assd_mm.median():.2f} mm, HD95 median {sup.hd95_mm.median():.2f} mm',
              f'- scan foreground Dice (any vertebra) {s.fg_dice.mean():.3f}; extra predicted levels per scan '
              f'{s.n_extra.mean():.2f}', '',
              'CIs: bootstrap over subjects (2000 resamples).', '',
              '## By region', '', md(vert_table(sup, 'region').reindex(['C', 'T', 'L']).dropna(how='all')), '']
    lv = vert_table(sup, 'level')
    lv = lv.reindex([NAMES[i] for i in range(1, 25) if NAMES[i] in lv.index])
    lines += ['## By level', '', md(lv), '']
    v2 = sup.merge(s[['scan', 'fov', 'top']], on='scan')
    lines += ['## By field of view (regions present in the ground truth)', '',
              md(vert_table(v2, 'fov').sort_index()), '']
    v2['starts_at'] = v2.top.map(lambda t: 'C1/C2' if t in ('C1', 'C2') else f'{t[0]} (below C2)'
                                 if isinstance(t, str) and t else '?')
    lines += ['## By where the scan starts (top ground-truth vertebra)', '',
              md(vert_table(v2, 'starts_at').sort_index()), '']
    worst = s.sort_values('dice').head(20)[['scan', 'fov', 'top', 'bottom', 'n_gt', 'dice', 'dice_matched',
                                            'id_rate', 'n_shifted', 'n_missed', 'n_extra']]
    lines += ['## 20 worst scans (level-aware Dice)', '', md(worst.set_index('scan')), '']
    with open(os.path.join(RESULT_DIR, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ------------------------------------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true', help='cluster paths (default)')
    loc.add_argument('-s', '--spark', action='store_true', help='Spark paths')
    p.add_argument('--scans', default=None, help='comma-separated scan ids')
    p.add_argument('--limit', type=int, default=None, help='first N scans only (test)')
    p.add_argument('--metrics-only', action='store_true', help='rescore every saved prediction, no inference')
    p.add_argument('--summary-only', action='store_true', help='only rewrite summary.md')
    p.add_argument('--device', default=None, help='cuda (default when available) or cpu')
    a = p.parse_args()
    a.verse, a.ts, a.out = (SPARK_VERSE, SPARK_TS, SPARK_OUT) if a.spark else (CLUSTER_VERSE, CLUSTER_TS, CLUSTER_OUT)
    return a


def main():
    a = parse_args()
    os.makedirs(RESULT_DIR, exist_ok=True)
    pred_dir = os.path.join(a.out, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)
    scans = scan_list(a.verse)
    n_total = len(scans)
    if a.summary_only:
        write_summary(n_total)
        print(f'summary -> {os.path.join(RESULT_DIR, "summary.md")}')
        return
    if a.scans:
        want = set(a.scans.split(','))
        scans = [s for s in scans if s['scan'] in want]
        if want - {s['scan'] for s in scans}:
            sys.exit(f'unknown scan ids: {sorted(want - {s["scan"] for s in scans})}')
    if a.limit:
        scans = scans[:a.limit]
    sp, vp = os.path.join(RESULT_DIR, 'per_scan.csv'), os.path.join(RESULT_DIR, 'per_vertebra.csv')
    if a.metrics_only:
        for p in (sp, vp):
            if os.path.exists(p):
                os.remove(p)
    done = finished_scans(sp)
    todo = [s for s in scans if s['scan'] not in done]
    print(f'{n_total} prepared scans, {len(scans)} selected, {len(todo)} to do; predictions -> {pred_dir}', flush=True)

    pool = ProcessPoolExecutor(METRIC_WORKERS, mp_context=mp.get_context('spawn'))
    pending = {}
    t_start = time.time()

    def collect(block=False):
        if not pending:
            return
        ready, _ = wait(list(pending), return_when=FIRST_COMPLETED, timeout=None if block else 0)
        for fut in ready:
            s = pending.pop(fut)
            try:
                srow, verts = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f'  scoring {s["scan"]} FAILED: {type(e).__name__}: {e}', flush=True)
                log_failure(s['scan'], 'score', e)
                continue
            append_csv(vp, VERT_COLS, verts)
            append_csv(sp, SCAN_COLS, [srow])
            print(f'  scored {s["scan"]}: {srow["fov"]} {srow["top"]}-{srow["bottom"]}, {srow["n_gt"]} vertebrae, '
                  f'Dice {srow["dice"]:.3f}, matched {srow["dice_matched"]:.3f}, id {srow["id_rate"]:.2f}, '
                  f'shifted {srow["n_shifted"]}, missed {srow["n_missed"]} ({srow["score_s"]:.0f} s)', flush=True)

    pred = device = None
    for i, s in enumerate(todo, 1):
        path = os.path.join(pred_dir, s['scan'] + '.nii.gz')
        meta = dict(subject=s['subject'], release=s['release'])
        if not os.path.exists(path):
            if a.metrics_only:
                continue
            if s['voxels'] > BIG_SCAN:
                while pending:
                    collect(block=True)
            while psutil.virtual_memory().available / 2 ** 30 < MIN_FREE_GB and pending:
                collect(block=True)
            free = psutil.virtual_memory().available / 2 ** 30
            if free < MIN_FREE_GB:
                print(f'only {free:.1f} GB RAM free (< {MIN_FREE_GB}): stopped before {s["scan"]}; rerun to resume',
                      flush=True)
                break
            if pred is None:
                import torch
                device = torch.device(a.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
                pred = predictor(a.ts, device)
            t0 = time.time()
            try:
                img = nib.load(s['img'])
                if not np.allclose(img.header.get_zooms()[:3], SPACING, atol=1e-3):
                    raise ValueError(f'spacing {img.header.get_zooms()[:3]}, expected {SPACING} mm')
                ct = np.asarray(img.dataobj, dtype=np.float32)
                lab = predict_scan(pred, ct, device)
                del ct
                out = nib.Nifti1Image(lab, nib.load(s['seg']).affine)
                out.set_data_dtype(np.uint8)
                tmp = path[:-len('.nii.gz')] + '.tmp.nii.gz'
                nib.save(out, tmp)
                os.replace(tmp, path)
                del lab, out
            except Exception as e:  # noqa: BLE001  one broken scan must not stop the run
                print(f'[{i}/{len(todo)}] {s["scan"]} inference FAILED: {type(e).__name__}: {e}', flush=True)
                log_failure(s['scan'], 'inference', e)
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            meta['infer_s'] = round(time.time() - t0, 1)
            el = time.time() - t_start
            print(f'[{i}/{len(todo)}] {s["scan"]} {s["voxels"] / 1e6:.0f} M voxels: predicted in {meta["infer_s"]:.0f} s '
                  f'({el / 60:.0f} min so far)', flush=True)
        pending[pool.submit(score_scan, (s['scan'], s['seg'], path, meta))] = s
        while len(pending) >= METRIC_WORKERS * 2:
            collect(block=True)
        collect()
    while pending:
        collect(block=True)
    pool.shutdown()
    write_summary(n_total)
    print(f'done in {(time.time() - t_start) / 60:.1f} min -> {os.path.join(RESULT_DIR, "summary.md")}', flush=True)


if __name__ == '__main__':
    main()
