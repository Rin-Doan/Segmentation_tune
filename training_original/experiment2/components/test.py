"""Test the components run and zero-shot TotalSegmentator on the two test sets, VerSe test and RSNA2022: body / arch
/ spinous masks scored at 0.7 mm against the ground-truth component masks (prepare/components.py).

Test sets (never used for training, validation or the choice of the checkpoint)
  verse_test  ../split.csv test: the official VerSe test sets, VerSe 2019 test (40 scans) + VerSe 2020 test (73)
              = 113 scans
  rsna        RSNA2022: all 87 studies with a ground-truth mask (external test set)

Models
  components        checkpoint_best.pth of the run by default (the epoch with the highest VerSe val mean part Dice
                    of the quick validation, see training.py); --checkpoint final / latest for the others. Input = the
                    whole CT (no crop, no ground truth used), flipped into TotalSegmentator's orientation, resampled
                    to 1.5 mm and normalised as in training (training.ct_to_net); sliding window (half-window steps,
                    Gaussian weights, + left-right mirror tta); the class probabilities are flipped back, interpolated
                    to the 0.7 mm grid (trilinear, the mapping of nnU-Net's resampling) and the most likely class is
                    taken.
  TotalSegmentator  the released vertebrae model (Dataset292), zero-shot, input = the CT. Its saved predictions are
                    read, not run again: VerSe by validation/evaluate/evaluation.py, RSNA by
                    experiment1/binary/generate_binary.py (ts_labels/); the same inference for both, labels in VerSe
                    numbers (also the RSNA numbers). TotalSegmentator has no body / arch / spinous classes, so every
                    one of its vertebrae is split by the rules that made the ground-truth parts
                    (prepare/components.py split_vertebra: the canal, the body in front of it, the spinous process
                    behind the junction of the laminae, the arch the rest), with TotalSegmentator's own level for the
                    cervical / thoracolumbar rules. Its S1 and sacrum stay background. A vertebra the rules cannot
                    split (no canal, no spinous process, a part too small, ...) stays bone without a part ("unsplit"):
                    bone for the bone Dice, wrong for every part.

Scores (both models the same; ground-truth voxels labelled 255 are not scored, a prediction there is free)
  per scan     Dice of body / arch / spinous, mean part Dice, bone Dice (any part vs any part), part accuracy (share
               of the ground-truth bone given the right part), missed (share of it predicted background), fp_ml (bone
               predicted on ground-truth background), ignore_ml (bone predicted on ignore voxels, information only),
               unsplit_ml (bone left without a part: TotalSegmentator only)
  per vertebra every kept ground-truth vertebra (level from the instance ground truth): correct share, missed share,
               unsplit share, recall of each part
  confusion    voxels, rows = ground truth (background, body, arch, spinous), columns = prediction (the same + unsplit)

Outputs (CSV / markdown in evaluation/ next to this file)
  evaluation/<run>/<checkpoint>/<test set>/
      per_scan.csv, per_vertebra.csv, confusion.csv, summary.md   components model
      comparison.csv, comparison.md                                components vs TotalSegmentator, scans scored by both
      run.json                                                     the checkpoint these results are from
  evaluation/totalsegmentator/<test set>/per_scan.csv, per_vertebra.csv, confusion.csv, summary.md
  <out>/<run>/test_<checkpoint>/<test set>/segmentations_nii/<scan>.nii.gz
      the components model's masks, in the data folder (too large here), saved as the component masks are: uint8
      0 background / 1 body / 2 arch / 3 spinous, 0.7 mm, header of the ground-truth component mask, so four_colour
      can read the folder in place of Data/*_components/segmentations_nii. There is no 255 in a prediction: C1, C2,
      the sacrum, cut vertebrae etc. get part labels too.
Resumable: scans already in a per_scan.csv are skipped (--overwrite starts again). The model results of a test set
start again by themselves when the checkpoint changed (its epoch or file time differs from run.json).

  uv run test.py -s                         # both test sets, checkpoint_best, tta
  uv run test.py -s --test-set rsna         # one test set (verse_test | rsna)
  uv run test.py -s --checkpoint final      # another checkpoint -> evaluation/<run>/final/
  uv run test.py -s --limit 2               # first 2 scans of each test set
  uv run test.py -s --skip-model            # TotalSegmentator only, and rewrite the comparisons
  uv run test.py -s --skip-totalsegmentator # components model only
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from training import (IGNORE, N_CLASSES, PART_NAMES, SPLIT_CSV, SRC_SPACING, add_location_args, build_net,
                      confusion_scores, ct_image, ct_to_net, find_volume, free_gb, list_scans, load_comp,
                      resolve_paths, sliding_probs)

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, 'evaluation')
RULES_PATH = os.path.normpath(os.path.join(HERE, '..', '..', 'prepare', 'components.py'))
TEST_SETS = ('verse_test', 'rsna')
DATASET = {'verse_test': 'verse', 'rsna': 'rsna'}
TITLE = {'verse_test': 'VerSe test', 'rsna': 'RSNA2022 (external test set)'}
TS_PREDICTIONS = {
    'spark': {'verse': '/home/rindoan/Documents/PhD/Data/segmentation/validation/zero_shot/predictions',
              'rsna': '/home/rindoan/Documents/PhD/Data/binary/ts_labels'},
    'cluster': {'verse': '/vast/s222440401/segmentation/validation/zero_shot/predictions',
                'rsna': '/vast/s222440401/binary/ts_labels'},
}
TS_NO_PARTS = (26, 27)                  # TotalSegmentator S1, sacrum (VerSe numbers): background
UNSPLIT = 4                             # prediction value: bone the rules could not split into parts
N_PRED = N_CLASSES + 1                  # prediction columns of the confusion: background, 3 parts, unsplit
MIN_FREE_GB = 48                        # the largest VerSe scans (~1.4 G voxels at 0.7 mm) peak at ~45 GB RAM
TS_WORKERS = 4                          # processes splitting TotalSegmentator's vertebrae (CPU)
TS_MIN_FREE_GB = 24                     # free RAM needed to start one more of them
EXIT_LOW_RAM = 75                       # run_training.sh runs the script again after a pause
UPSAMPLE_CHUNK = 16 * 2 ** 20           # 0.7 mm voxels interpolated at a time
SCAN_FIELDS = ['scan', 'fov', 'n_vertebrae', 'dice_body', 'dice_arch', 'dice_spinous', 'dice_mean', 'dice_bone',
               'part_accuracy', 'missed', 'fp_ml', 'ignore_ml', 'unsplit_ml', 'seconds']
MODEL_FIELDS = SCAN_FIELDS + ['windows_shape']
TS_FIELDS = SCAN_FIELDS + ['n_ts_vertebrae', 'n_unsplit', 'unsplit']
VERT_FIELDS = ['scan', 'level', 'name', 'region', 'voxels', 'correct', 'missed', 'unsplit'] + \
    [f'recall_{n}' for n in PART_NAMES] + [f'voxels_{n}' for n in PART_NAMES]
CONF_FIELDS = ['scan'] + [f'g{i}p{j}' for i in range(N_CLASSES) for j in range(N_PRED)]
PRED_NAMES = ['background'] + list(PART_NAMES) + ['unsplit']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_location_args(p)
    p.add_argument('--test-set', choices=TEST_SETS + ('both',), default='both')
    p.add_argument('--checkpoint', choices=('best', 'final', 'latest'), default='best')
    p.add_argument('--no-tta', action='store_true', help='no left-right mirror averaging')
    p.add_argument('--overwrite', action='store_true', help='score every scan again')
    p.add_argument('--limit', type=int, default=0, help='only the first N scans of each test set (tests)')
    p.add_argument('--skip-model', action='store_true', help='do not run the components model')
    p.add_argument('--skip-totalsegmentator', action='store_true', help='do not score TotalSegmentator')
    p.add_argument('--eval-dir', default=EVAL_DIR, help=f'results folder (default {EVAL_DIR})')
    args = p.parse_args()
    args = resolve_paths(p, args)
    if args.run_name == 'totalsegmentator':
        p.error('--run-name totalsegmentator is the folder of the TotalSegmentator results')
    args.sets = TEST_SETS if args.test_set == 'both' else (args.test_set,)
    args.ts_dirs = TS_PREDICTIONS['spark' if args.spark else 'cluster']
    args.fov = fov_of_scans()
    return args


# ----------------------------------------------------------------------------------------------- helpers
_RULES = None


def rules():
    """prepare/components.py (the rules that made the ground-truth parts), loaded once per process."""
    global _RULES
    if _RULES is None:
        spec = importlib.util.spec_from_file_location('part_rules', RULES_PATH)
        _RULES = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_RULES)
    return _RULES


def level_name(level, dataset):
    level = int(level)
    if dataset == 'verse':
        names = {28: 'T13', 25: 'L6', 26: 'S1', 27: 'sacrum'}
        if level in names:
            return names[level]
        return f'C{level}' if level <= 7 else f'T{level - 7}' if level <= 19 else f'L{level - 19}'
    return f'C{level}' if level <= 7 else f'T{level - 7}'


def level_rank(level, dataset):
    """Anatomical order (for the per-level table): VerSe T13 (28) after T12, L6 (25) after L5."""
    level = int(level)
    if dataset == 'verse':
        return {28: 19.5}.get(level, level)
    return level


def region(name):
    return {'C': 'cervical', 'T': 'thoracic', 'L': 'lumbar'}.get(name[0], 'other')


def fov_of_scans():
    with open(SPLIT_CSV) as f:
        return {r['scan']: r['fov'] for r in csv.DictReader(f)}


def test_scans(args, test_set):
    if test_set == 'rsna':
        names = list_scans(args.paths['rsna']['comp'])
    else:
        with open(SPLIT_CSV) as f:
            names = sorted(r['scan'] for r in csv.DictReader(f) if r['split'] == 'test')
    return names[:args.limit] if args.limit else names


def fov(args, dataset, scan):
    return args.fov.get(scan, 'C' if dataset == 'rsna' else '')


def model_dir(args, test_set):
    return os.path.join(args.eval_dir, args.run_name, args.checkpoint, test_set)


def ts_dir(args, test_set):
    return os.path.join(args.eval_dir, 'totalsegmentator', test_set)


def append(path, fields, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerows(rows)


def read(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def remove(*paths):
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


def conf_row(scan, cm):
    return {'scan': scan, **{f'g{a}p{b}': int(cm[a, b]) for a in range(N_CLASSES) for b in range(N_PRED)}}


def read_confusion(path):
    return {r['scan']: np.array([int(r[f'g{i}p{j}']) for i in range(N_CLASSES) for j in range(N_PRED)])
            .reshape(N_CLASSES, N_PRED) for r in read(path)}


def load_gt(dataset, scan, paths, shape):
    """Instance ground truth (levels, int16); zeros when there is none."""
    gp = find_volume(paths[dataset]['gt'], scan)
    if gp is None:
        return np.zeros(shape, np.int16)
    gt = np.asarray(nib.load(gp).dataobj)
    return (np.rint(gt) if gt.dtype.kind == 'f' else gt).astype(np.int16)


# ----------------------------------------------------------------------------------------------- scoring
def bbox_slices(*masks):
    """Bounding box of the union of boolean masks (None when all are empty)."""
    lo, hi = None, None
    for m in masks:
        idx = [np.nonzero(m.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
        if any(len(i) == 0 for i in idx):
            continue
        l, h = np.array([i[0] for i in idx]), np.array([i[-1] + 1 for i in idx])
        lo, hi = (l, h) if lo is None else (np.minimum(lo, l), np.maximum(hi, h))
    return None if lo is None else tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def confusion_np(pred, comp):
    """(N_CLASSES, N_PRED) voxel counts, rows = ground truth, columns = prediction; IGNORE voxels left out."""
    valid = comp != IGNORE
    k = comp[valid].astype(np.int64) * N_PRED + pred[valid].astype(np.int64)
    return np.bincount(k, minlength=N_CLASSES * N_PRED).reshape(N_CLASSES, N_PRED)


def score_scan(pred, comp, gt, dataset):
    """-> (scan scores, per-vertebra rows, confusion). pred uint8 0..3 (+ UNSPLIT), comp uint8 0..3 / IGNORE,
    gt = instance levels. training.confusion_scores reads the unsplit column as bone of no part."""
    vox_ml = SRC_SPACING ** 3 / 1000
    sl = bbox_slices(pred > 0, comp > 0)
    if sl is None:
        return {}, [], np.zeros((N_CLASSES, N_PRED), np.int64)
    p, c, g = pred[sl], comp[sl], gt[sl]
    cm = confusion_np(p, c)
    s = confusion_scores(cm)
    for k, n in enumerate(PART_NAMES, 1):
        if cm[k].sum() == 0:
            s[f'dice_{n}'] = float('nan')
    gb = cm[1:].sum()
    s.update(missed=cm[1:, 0].sum() / gb if gb else float('nan'), fp_ml=float(cm[0, 1:].sum() * vox_ml),
             ignore_ml=float(((c == IGNORE) & (p > 0)).sum() * vox_ml), unsplit_ml=float(cm[:, UNSPLIT].sum() * vox_ml))
    kept = (c > 0) & (c != IGNORE) & (g > 0)
    lv, cc, pp = g[kept].astype(np.int64), c[kept].astype(np.int64), p[kept].astype(np.int64)
    rows = []
    if len(lv):
        levels = np.unique(lv)
        k = np.searchsorted(levels, lv)
        t = np.bincount((k * N_CLASSES + cc) * N_PRED + pp,
                        minlength=len(levels) * N_CLASSES * N_PRED).reshape(len(levels), N_CLASSES, N_PRED)
        for i, level in enumerate(levels):
            m = t[i]
            n = int(m.sum())
            name = level_name(level, dataset)
            r = dict(level=int(level), name=name, region=region(name), voxels=n, correct=np.trace(m[1:, 1:]) / n,
                     missed=m[1:, 0].sum() / n, unsplit=m[1:, UNSPLIT].sum() / n)
            for j, part in enumerate(PART_NAMES, 1):
                r[f'voxels_{part}'] = int(m[j].sum())
                r[f'recall_{part}'] = m[j, j] / m[j].sum() if m[j].sum() else float('nan')
            rows.append(r)
    s['n_vertebrae'] = len(rows)
    return s, rows, cm


# ----------------------------------------------------------------------------------------------- components model
@torch.no_grad()
def labels_at_native(probs, native_shape):
    """probs (N_CLASSES, d, h, w) at SPACING in layout (I, P, L) -> uint8 labels on the SRC_SPACING grid of
    native_shape: trilinear interpolation with the mapping of nnU-Net's resampling / F.interpolate (align_corners
    False: source coordinate (i + 0.5) * d / D - 0.5, clamped), most likely class. Only the bounding box of the bone
    predicted at SPACING (+ 2 voxels) is interpolated: outside it every 1.5 mm neighbour is background, so the
    interpolated background wins too."""
    out = np.zeros(native_shape, np.uint8)
    bone = probs.argmax(0) > 0
    if not bool(bone.any()):
        return out
    dev = probs.device
    small = probs.shape[1:]
    axes_src, region_ = [], []
    for ax in range(3):
        nz = torch.nonzero(bone.any(dim=tuple(a for a in range(3) if a != ax)))[:, 0]
        lo15, hi15 = max(0, int(nz[0]) - 2), min(small[ax], int(nz[-1]) + 3)
        r = native_shape[ax] / small[ax]
        a = max(0, int(math.floor((lo15 - 1) * r)))
        b = min(native_shape[ax], int(math.ceil((hi15 + 1) * r)) + 1)
        i = torch.arange(a, b, dtype=torch.float32, device=dev)
        s = ((i + 0.5) / r - 0.5).clamp(0, small[ax] - 1)
        axes_src.append(2 * s / max(small[ax] - 1, 1) - 1)                  # grid_sample, align_corners=True
        region_.append((a, b))
    (za, zb), (ya, yb), (xa, xb) = region_
    step = max(1, UPSAMPLE_CHUNK // ((yb - ya) * (xb - xa)))
    inp = probs[None].float()
    for z0 in range(0, zb - za, step):
        zs = axes_src[0][z0:z0 + step]
        gz, gy, gx = torch.meshgrid(zs, axes_src[1], axes_src[2], indexing='ij')
        grid = torch.stack([gx, gy, gz], -1)[None]
        p = F.grid_sample(inp, grid, mode='bilinear', padding_mode='border', align_corners=True)[0]
        out[za + z0:za + z0 + len(zs), ya:yb, xa:xb] = p.argmax(0).to(torch.uint8).cpu().numpy()
    return out


@torch.no_grad()
def predict_scan(model, args, dataset, scan, nii_dir, device):
    t0 = time.time()
    cimg, comp = load_comp(dataset, scan, args.paths)
    img = ct_image(dataset, scan, args.paths, comp.shape)
    x = ct_to_net(np.asarray(img.dataobj, dtype=np.float32))
    shape15 = x.shape
    ct = torch.from_numpy(x).to(device).half()
    del x
    probs = sliding_probs(model, ct, tta=not args.no_tta)
    del ct
    pred = labels_at_native(probs.flip((1, 2, 3)), comp.shape)
    del probs
    torch.cuda.empty_cache()
    out = nib.Nifti1Image(pred, cimg.affine, cimg.header)
    out.set_data_dtype(np.uint8)
    out.header.set_slope_inter(1, 0)
    path = os.path.join(nii_dir, scan + '.nii.gz')
    nib.save(out, path[:-7] + '.tmp.nii.gz')
    os.replace(path[:-7] + '.tmp.nii.gz', path)
    gt = load_gt(dataset, scan, args.paths, comp.shape)
    s, rows, cm = score_scan(pred, comp, gt, dataset)
    s.update(scan=scan, fov=fov(args, dataset, scan), windows_shape='x'.join(map(str, shape15)),
             seconds=time.time() - t0)
    for r in rows:
        r['scan'] = scan
    return s, rows, cm


def checkpoint_path(args):
    ck = os.path.join(args.run_dir, f'checkpoint_{args.checkpoint}.pth')
    if not os.path.exists(ck):
        print(f'no checkpoint {ck} (train first, or choose another with --checkpoint)', flush=True)
        sys.exit(2)                         # run_training.sh does not retry exit code 2
    return ck


def load_model(args, device):
    ck = checkpoint_path(args)
    model = build_net().to(device)
    state = torch.load(ck, map_location=device, weights_only=False)
    model.load_state_dict(state['model'])
    model.eval()
    info = {'run': args.run_name, 'checkpoint': args.checkpoint, 'path': ck, 'epoch': int(state['epoch']),
            'mtime': os.path.getmtime(ck), 'tta': not args.no_tta}
    return model, info


def start_fresh_if_changed(out_dir, info, overwrite, files):
    """Results of another checkpoint (or --overwrite) are removed; run.json records the checkpoint used."""
    meta = os.path.join(out_dir, 'run.json')
    old = None
    if os.path.exists(meta):
        with open(meta) as f:
            old = json.load(f)
    changed = old is not None and (old.get('epoch'), old.get('mtime'), old.get('tta')) != \
        (info['epoch'], info['mtime'], info['tta'])
    if changed and not overwrite:
        print(f'{out_dir}: the checkpoint changed since these results (epoch {old.get("epoch")} -> {info["epoch"]}): '
              'starting again', flush=True)
    if overwrite or changed:
        remove(*files)
    with open(meta, 'w') as f:
        json.dump(info, f, indent=1)


def run_model(args, test_set, names, model, info, device):
    dataset = DATASET[test_set]
    out_dir = model_dir(args, test_set)
    nii_dir = os.path.join(args.run_dir, f'test_{args.checkpoint}', test_set, 'segmentations_nii')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(nii_dir, exist_ok=True)
    scan_csv, vert_csv, conf_csv = (os.path.join(out_dir, n) for n in
                                    ('per_scan.csv', 'per_vertebra.csv', 'confusion.csv'))
    start_fresh_if_changed(out_dir, info, args.overwrite, [scan_csv, vert_csv, conf_csv])
    done = {r['scan'] for r in read(scan_csv)}
    todo = [s for s in names if s not in done]
    print(f'{info["path"]} (epoch {info["epoch"]}): {len(todo)} of {len(names)} {test_set} scans to predict '
          f'-> {out_dir}', flush=True)
    failed = []
    for i, scan in enumerate(todo):
        if free_gb() < MIN_FREE_GB:
            print(f'only {free_gb():.0f} GB RAM free: stopping (run again to continue)', flush=True)
            sys.exit(EXIT_LOW_RAM)
        try:
            s, rows, cm = predict_scan(model, args, dataset, scan, nii_dir, device)
        except Exception as e:  # noqa: BLE001
            print(f'{scan}: FAILED {e!r}', flush=True)
            failed.append(scan)
            torch.cuda.empty_cache()
            continue
        append(scan_csv, MODEL_FIELDS, [s])
        append(vert_csv, VERT_FIELDS, rows)
        append(conf_csv, CONF_FIELDS, [conf_row(scan, cm)])
        print(f'[{i + 1}/{len(todo)}] components {scan}: {s.get("n_vertebrae", 0)} vertebrae, Dice body '
              f'{s.get("dice_body", float("nan")):.3f} arch {s.get("dice_arch", float("nan")):.3f} spinous '
              f'{s.get("dice_spinous", float("nan")):.3f} bone {s.get("dice_bone", float("nan")):.3f}, fp '
              f'{s.get("fp_ml", float("nan")):.1f} ml, {s["seconds"]:.0f} s', flush=True)
    write_summary(out_dir, f'components model: {args.run_name}, {TITLE[test_set]}',
                  f'checkpoint {info["checkpoint"]} (epoch {info["epoch"]}), tta {info["tta"]}, input = whole CT.',
                  dataset, names)
    return failed


# ----------------------------------------------------------------------------------------------- TotalSegmentator
def ts_parts(labels, spacing):
    """TotalSegmentator levels (VerSe numbers) -> uint8 0 / body / arch / spinous / UNSPLIT, each vertebra split by
    prepare/components.py split_vertebra on a crop of it (with more margin than the rules crop: same result)."""
    R = rules()
    out = np.zeros(labels.shape, np.uint8)
    margin = np.ceil(R.MARGIN_MM / spacing).astype(int) + 2
    unsplit, n = [], 0
    for level, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None or level in TS_NO_PARTS:
            continue
        n += 1
        sub = tuple(slice(max(0, s.start - m), min(size, s.stop + m)) for s, m, size in zip(box, margin, labels.shape))
        lab = labels[sub]
        try:
            status, part, sl, _ = R.split_vertebra(lab, level, spacing)
        except Exception as e:  # noqa: BLE001 -- the rules failing on one vertebra = that vertebra is unsplit
            status, part = f'error_{type(e).__name__}', None
        o = out[sub]
        if status == 'kept':
            oo = o[sl]
            oo[part > 0] = part[part > 0]
        else:
            o[lab == level] = UNSPLIT
            unsplit.append(f'{R.NAMES.get(level, str(level))}:{status}')
    return out, n, unsplit


def ts_job(job):
    """One scan: TotalSegmentator labels -> parts -> scores. Runs in a worker process."""
    t0 = time.time()
    dataset, scan = job['dataset'], job['scan']
    cimg, comp = load_comp(dataset, scan, job['paths'])
    labels = np.asarray(nib.load(job['ts_path']).dataobj)
    labels = (np.rint(labels) if labels.dtype.kind == 'f' else labels).astype(np.uint8)
    if labels.shape != comp.shape:
        raise ValueError(f'{scan}: TotalSegmentator {labels.shape} vs component mask {comp.shape}')
    spacing = np.array(cimg.header.get_zooms()[:3], np.float64)
    pred, n_ts, unsplit = ts_parts(labels, spacing)
    del labels
    gt = load_gt(dataset, scan, job['paths'], comp.shape)
    s, rows, cm = score_scan(pred, comp, gt, dataset)
    s.update(scan=scan, fov=job['fov'], n_ts_vertebrae=n_ts, n_unsplit=len(unsplit), unsplit=' '.join(unsplit),
             seconds=time.time() - t0)
    for r in rows:
        r['scan'] = scan
    return s, rows, cm


def run_totalsegmentator(args, test_set, names):
    dataset = DATASET[test_set]
    src = args.ts_dirs[dataset]
    if not os.path.isdir(src):
        print(f'no TotalSegmentator predictions in {src}', flush=True)
        sys.exit(2)
    out_dir = ts_dir(args, test_set)
    os.makedirs(out_dir, exist_ok=True)
    scan_csv, vert_csv, conf_csv = (os.path.join(out_dir, n) for n in
                                    ('per_scan.csv', 'per_vertebra.csv', 'confusion.csv'))
    if args.overwrite:
        remove(scan_csv, vert_csv, conf_csv)
    done = {r['scan'] for r in read(scan_csv)}
    failed, jobs = [], []
    for scan in names:
        if scan in done:
            continue
        path = find_volume(src, scan)
        if path is None:
            print(f'{scan}: FAILED no TotalSegmentator prediction in {src}', flush=True)
            failed.append(scan)
            continue
        jobs.append(dict(dataset=dataset, scan=scan, ts_path=path, paths=args.paths, fov=fov(args, dataset, scan)))
    jobs.sort(key=lambda j: -os.path.getsize(j['ts_path']))          # largest first: better load balance
    print(f'TotalSegmentator {src}: {len(jobs)} of {len(names)} {test_set} scans to split into parts and score '
          f'({TS_WORKERS} processes) -> {out_dir}', flush=True)
    k = 0
    with ProcessPoolExecutor(TS_WORKERS) as pool:
        pending, running = list(jobs), {}
        while pending or running:
            while pending and len(running) < TS_WORKERS and (not running or free_gb() > TS_MIN_FREE_GB):
                job = pending.pop(0)
                running[pool.submit(ts_job, job)] = job['scan']
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                scan = running.pop(fut)
                try:
                    s, rows, cm = fut.result()
                except Exception as e:  # noqa: BLE001
                    print(f'{scan}: FAILED {e!r}', flush=True)
                    failed.append(scan)
                    continue
                k += 1
                append(scan_csv, TS_FIELDS, [s])
                append(vert_csv, VERT_FIELDS, rows)
                append(conf_csv, CONF_FIELDS, [conf_row(scan, cm)])
                print(f'[{k}/{len(jobs)}] TotalSegmentator {scan}: {s.get("n_vertebrae", 0)} vertebrae, Dice body '
                      f'{s.get("dice_body", float("nan")):.3f} arch {s.get("dice_arch", float("nan")):.3f} spinous '
                      f'{s.get("dice_spinous", float("nan")):.3f} bone {s.get("dice_bone", float("nan")):.3f}, '
                      f'{s["n_unsplit"]} of {s["n_ts_vertebrae"]} vertebrae unsplit, {s["seconds"]:.0f} s', flush=True)
    write_summary(out_dir, f'zero-shot TotalSegmentator + part rules: {TITLE[test_set]}',
                  f'input = CT ({src}); every TotalSegmentator vertebra split by prepare/components.py.', dataset,
                  names)
    return failed


# ----------------------------------------------------------------------------------------------- reports
def num(r, k):
    v = r.get(k, '')
    return float(v) if v not in ('', 'nan', None) else float('nan')


def mean(rows, k):
    vals = [num(r, k) for r in rows]
    vals = [v for v in vals if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float('nan')


SCAN_COLS = [('body', 'dice_body', 3), ('arch', 'dice_arch', 3), ('spinous', 'dice_spinous', 3),
             ('mean part', 'dice_mean', 3), ('bone', 'dice_bone', 3), ('part accuracy', 'part_accuracy', 3),
             ('missed', 'missed', 3), ('fp ml', 'fp_ml', 1), ('ignore ml', 'ignore_ml', 1),
             ('unsplit ml', 'unsplit_ml', 1)]
VERT_COLS = [('correct share', 'correct'), ('missed', 'missed'), ('unsplit', 'unsplit'),
             ('body recall', 'recall_body'), ('arch recall', 'recall_arch'), ('spinous recall', 'recall_spinous')]


def scan_header(first='scans'):
    return [f'| {first} | n | ' + ' | '.join(c[0] for c in SCAN_COLS) + ' |', '|---' * (len(SCAN_COLS) + 2) + '|']


def scan_line(name, rows):
    if not rows:
        return f'| {name} | 0 |' + ' |' * len(SCAN_COLS)
    return f'| {name} | {len(rows)} | ' + ' | '.join(f'{mean(rows, k):.{d}f}' for _, k, d in SCAN_COLS) + ' |'


def vert_header(first='vertebrae'):
    return [f'| {first} | n | ' + ' | '.join(c[0] for c in VERT_COLS) + ' |', '|---' * (len(VERT_COLS) + 2) + '|']


def vert_line(name, rows):
    if not rows:
        return f'| {name} | 0 |' + ' |' * len(VERT_COLS)
    return f'| {name} | {len(rows)} | ' + ' | '.join(f'{mean(rows, k):.3f}' for _, k in VERT_COLS) + ' |'


def confusion_lines(tot):
    lines = ['| ground truth \\ predicted | ' + ' | '.join(PRED_NAMES) + ' |', '|---' * (N_PRED + 1) + '|']
    for i, n in enumerate(PRED_NAMES[:N_CLASSES]):
        row = tot[i] / max(tot[i].sum(), 1)
        lines.append(f'| {n} ({tot[i].sum()}) | ' + ' | '.join(f'{v:.4f}' for v in row) + ' |')
    return lines


def write_summary(out_dir, title, header, dataset, names):
    """summary.md of the scans of this test set (names): the CSVs keep the rows of every scan ever scored there, e.g.
    TotalSegmentator's of an earlier split's test set."""
    wanted = set(names)
    sc = [r for r in read(os.path.join(out_dir, 'per_scan.csv')) if r['scan'] in wanted]
    vt = [r for r in read(os.path.join(out_dir, 'per_vertebra.csv')) if r['scan'] in wanted]
    if not sc:
        return
    header = f'{len(sc)} of {len(names)} scans. {header}'
    cms = read_confusion(os.path.join(out_dir, 'confusion.csv'))
    lines = [f'# {title}', '',
             f'{header} Scored at {SRC_SPACING} mm on the voxels that are not ignore (255) in the ground-truth component '
             'mask. Dice per scan, mean over the scans (a part only over the scans that have it); fp = bone predicted '
             'on ground-truth background, ignore = bone predicted on ignore voxels (C1, C2, sacrum, cut / dropped / '
             'unannotated vertebrae: free), unsplit = bone without a part.', '',
             '## Per scan', ''] + scan_header() + [scan_line('all', sc)]
    if dataset == 'verse':
        for f in sorted({r['fov'] for r in sc}):
            lines.append(scan_line(f'FOV {f}', [r for r in sc if r['fov'] == f]))
    if cms:
        tot = sum(cms[r['scan']] for r in sc if r['scan'] in cms)
        lines += ['', '## Confusion (all scans, share of each ground-truth class; voxels in brackets)', '']
        lines += confusion_lines(tot)
        lines += ['', 'Overall: ' + ', '.join(f'{k} {v:.4f}' for k, v in confusion_scores(tot).items())]
    lines += ['', '## Per vertebra (kept ground-truth vertebrae)', ''] + vert_header() + [vert_line('all', vt)]
    for reg in ('cervical', 'thoracic', 'lumbar'):
        lines.append(vert_line(reg, [r for r in vt if r['region'] == reg]))
    lines += [''] + vert_header('level')
    for level in sorted({int(r['level']) for r in vt}, key=lambda l: level_rank(l, dataset)):
        rows = [r for r in vt if int(r['level']) == level]
        lines.append(vert_line(rows[0]['name'], rows))
    bad = sorted(sc, key=lambda r: num(r, 'dice_mean') if not math.isnan(num(r, 'dice_mean')) else -1)[:15]
    lines += ['', '## Worst scans (mean part Dice)', '',
              '| scan | FOV | vertebrae | body | arch | spinous | bone | missed | fp ml | unsplit ml |',
              '|---|---|---|---|---|---|---|---|---|---|']
    lines += [f'| {r["scan"]} | {r["fov"]} | {r["n_vertebrae"]} | {num(r, "dice_body"):.3f} | {num(r, "dice_arch"):.3f} '
              f'| {num(r, "dice_spinous"):.3f} | {num(r, "dice_bone"):.3f} | {num(r, "missed"):.3f} '
              f'| {num(r, "fp_ml"):.1f} | {num(r, "unsplit_ml"):.1f} |' for r in bad]
    with open(os.path.join(out_dir, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


COMP_FIELDS = ['scan', 'fov', 'n_vertebrae'] + [f'{m}_{k}' for k in ('dice_body', 'dice_arch', 'dice_spinous',
                                                                     'dice_mean', 'dice_bone', 'part_accuracy',
                                                                     'missed', 'fp_ml') for m in ('model', 'ts')] + \
    ['ts_n_unsplit', 'ts_unsplit']


def write_comparison(args, test_set, names, info):
    dataset = DATASET[test_set]
    out_dir, t_dir = model_dir(args, test_set), ts_dir(args, test_set)
    wanted = set(names)
    m_sc = {r['scan']: r for r in read(os.path.join(out_dir, 'per_scan.csv')) if r['scan'] in wanted}
    t_sc = {r['scan']: r for r in read(os.path.join(t_dir, 'per_scan.csv')) if r['scan'] in wanted}
    both = sorted(set(m_sc) & set(t_sc))
    if not both:
        print(f'{test_set}: no scan is scored for both models yet', flush=True)
        return
    both_set = set(both)
    m_vt = [r for r in read(os.path.join(out_dir, 'per_vertebra.csv')) if r['scan'] in both_set]
    t_vt = [r for r in read(os.path.join(t_dir, 'per_vertebra.csv')) if r['scan'] in both_set]
    m_cm = read_confusion(os.path.join(out_dir, 'confusion.csv'))
    t_cm = read_confusion(os.path.join(t_dir, 'confusion.csv'))
    paired = []
    for scan in both:
        a, b = m_sc[scan], t_sc[scan]
        row = dict(scan=scan, fov=a['fov'], n_vertebrae=a['n_vertebrae'], ts_n_unsplit=b['n_unsplit'],
                   ts_unsplit=b['unsplit'])
        for k in ('dice_body', 'dice_arch', 'dice_spinous', 'dice_mean', 'dice_bone', 'part_accuracy', 'missed',
                  'fp_ml'):
            row[f'model_{k}'], row[f'ts_{k}'] = a.get(k, ''), b.get(k, '')
        paired.append(row)
    with open(os.path.join(out_dir, 'comparison.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COMP_FIELDS)
        w.writeheader()
        w.writerows(paired)

    models = (('components', [m_sc[s] for s in both], m_vt, m_cm), ('TotalSegmentator', [t_sc[s] for s in both], t_vt,
                                                                    t_cm))
    n_ts = sum(int(t_sc[s]['n_ts_vertebrae']) for s in both)
    n_un = sum(int(t_sc[s]['n_unsplit']) for s in both)
    lines = [f'# components vs zero-shot TotalSegmentator + part rules: {TITLE[test_set]}', '',
             f'{len(both)} of {len(names)} scans scored for both. components run {args.run_name}, checkpoint '
             f'{info["checkpoint"]} (epoch {info["epoch"]}), tta {info["tta"]}, input = whole CT. TotalSegmentator '
             f'input = CT ({args.ts_dirs[dataset]}), its vertebrae split into body / arch / spinous by the rules that '
             f'made the ground truth (prepare/components.py); {n_un} of its {n_ts} vertebrae could not be split '
             '(unsplit = bone of no part). Scored at 0.7 mm on the voxels that are not ignore (255) in the '
             'ground-truth component mask; Dice per scan, mean over the scans.', '',
             '## Per scan', ''] + scan_header('model')
    for title, sc, _, _ in models:
        lines.append(scan_line(title, sc))
    if dataset == 'verse':
        for f in sorted({m_sc[s]['fov'] for s in both}):
            for title, sc, _, _ in models:
                lines.append(scan_line(f'{title}, FOV {f}', [r for r in sc if r['fov'] == f]))
    lines += ['', '## All voxels pooled', '',
              '| model | body | arch | spinous | mean part | bone | part accuracy |', '|---|---|---|---|---|---|---|']
    for title, _, _, cms in models:
        tot = sum(cms[s] for s in both if s in cms)
        o = confusion_scores(tot)
        lines.append(f'| {title} | {o["dice_body"]:.4f} | {o["dice_arch"]:.4f} | {o["dice_spinous"]:.4f} '
                     f'| {o["dice_mean"]:.4f} | {o["dice_bone"]:.4f} | {o["part_accuracy"]:.4f} |')
    for title, _, _, cms in models:
        tot = sum(cms[s] for s in both if s in cms)
        lines += ['', f'Confusion, {title} (share of each ground-truth class; voxels in brackets)', '']
        lines += confusion_lines(tot)
    lines += ['', '## Per vertebra (kept ground-truth vertebrae)', ''] + vert_header('model, vertebrae')
    for title, _, vt, _ in models:
        lines.append(vert_line(f'{title}, all', vt))
        for reg in ('cervical', 'thoracic', 'lumbar'):
            lines.append(vert_line(f'{title}, {reg}', [r for r in vt if r['region'] == reg]))

    md = np.array([num(r, 'model_dice_mean') for r in paired])
    td = np.array([num(r, 'ts_dice_mean') for r in paired])
    ok = ~(np.isnan(md) | np.isnan(td))
    better = int((md[ok] > td[ok] + 1e-4).sum())
    worse = int((td[ok] > md[ok] + 1e-4).sum())
    lines += ['', '## Paired mean part Dice (per scan)', '',
              f'components minus TotalSegmentator: mean {np.mean(md[ok] - td[ok]):+.3f} over {int(ok.sum())} scans. '
              f'components higher on {better} scans, lower on {worse}, tied on {int(ok.sum()) - better - worse}.', '',
              '| scan | FOV | vertebrae | components | TotalSegmentator | components bone | TotalSegmentator bone '
              '| TotalSegmentator unsplit |', '|---|---|---|---|---|---|---|---|']
    gap = sorted([r for r, o in zip(paired, ok) if o], key=lambda r: num(r, 'model_dice_mean') - num(r, 'ts_dice_mean'))
    show = gap[:8] + [r for r in gap[-8:] if r not in gap[:8]]
    for r in show:
        lines.append(f'| {r["scan"]} | {r["fov"]} | {r["n_vertebrae"]} | {num(r, "model_dice_mean"):.3f} '
                     f'| {num(r, "ts_dice_mean"):.3f} | {num(r, "model_dice_bone"):.3f} | {num(r, "ts_dice_bone"):.3f} '
                     f'| {r["ts_unsplit"]} |')
    lines += ['', 'Largest gaps, lowest first and then highest (at most eight each). Every scan is in comparison.csv.']
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out_dir, 'comparison.md'), 'w') as f:
        f.write(text)
    print(text, flush=True)


def main():
    args = parse_args()
    if not args.skip_model:
        checkpoint_path(args)               # a missing checkpoint stops here, before any work
        if not torch.cuda.is_available():
            sys.exit('needs a GPU')
    scans = {t: test_scans(args, t) for t in args.sets}
    failed = []
    # TotalSegmentator first: its worker processes start before CUDA is initialised in this process
    if not args.skip_totalsegmentator:
        for test_set in args.sets:
            print(f'=== TotalSegmentator, {TITLE[test_set]}: {len(scans[test_set])} scans', flush=True)
            failed += run_totalsegmentator(args, test_set, scans[test_set])
    info = None
    if not args.skip_model:
        device = torch.device('cuda')
        torch.backends.cudnn.benchmark = True
        model, info = load_model(args, device)
        for test_set in args.sets:
            print(f'=== components model, {TITLE[test_set]}: {len(scans[test_set])} scans', flush=True)
            failed += run_model(args, test_set, scans[test_set], model, info, device)
        del model
    for test_set in args.sets:
        meta = os.path.join(model_dir(args, test_set), 'run.json')
        info_set = info
        if info_set is None and os.path.exists(meta):
            with open(meta) as f:
                info_set = json.load(f)
        if info_set is not None:
            write_comparison(args, test_set, scans[test_set], info_set)
    if failed:
        print(f'{len(failed)} scans failed: {failed}', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
