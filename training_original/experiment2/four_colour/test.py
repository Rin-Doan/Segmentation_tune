"""Test the 4-colour run and zero-shot TotalSegmentator on the two test sets, VerSe test and RSNA2022.

Test sets (never used for training, validation or the choice of the checkpoint)
  verse_test  ../split.csv test: the official VerSe test sets, VerSe 2019 test (40 scans) + VerSe 2020 test (73)
              = 113 scans (the per-scan comparison also shows the two releases apart: split.csv test_reason)
  rsna        RSNA2022: all 87 studies with a ground-truth mask (external test set)

Models
  4-colour          checkpoint_best.pth of the run by default (the epoch with the best VerSe val quick validation,
                    see training.py); --checkpoint final / latest for the others. Input = the ground-truth component
                    mask, cropped and averaged to 1.5 mm as in training (same cache). The colour probabilities of
                    training.predict_colours (windows along the spine, each aligned by its best colour shift,
                    left-right mirror tta) are interpolated back to the 0.7 mm crop (trilinear); every kept part voxel
                    gets its most likely colour; connected pieces per colour = vertebrae (pieces < MIN_INST_ML join
                    the vertebra they touch most), numbered top first.
  TotalSegmentator  the released vertebrae model (Dataset292), zero-shot, input = the CT. Its saved predictions are
                    scored, not run again: VerSe by validation/evaluate/evaluation.py, RSNA by
                    experiment1/binary/generate_binary.py (ts_labels/). Both used the same inference (nnU-Net
                    preprocessing, logits back to the 0.7 mm grid) and save labels in VerSe numbers, which are also
                    the RSNA numbers (1-7 C1-C7, 8-19 T1-T12).

Scores: both models on the same voxels, the kept body / arch / spinous voxels of the ground-truth component mask
(255 ignore is not scored), with training.score_instances. Per ground-truth vertebra:
  clean    one predicted vertebra holds >= 80 % of it and not >= 20 % of another vertebra
  split    >= 2 predicted vertebrae hold >= 20 % of it
  merged   its main predicted vertebra holds >= 20 % of another one
  dice     Dice with the predicted vertebra it is paired with (Hungarian on Dice)
per scan: n_gt, n_pred (pieces >= MIN_INST_ML), count_ok, all_clean, order_ok (the main predicted vertebrae of the
ground-truth vertebrae, top to bottom, are distinct and in order), matched_dice. These are instance separation, not
level names. TotalSegmentator also gets a level-aware Dice (its own label against the ground-truth level on those
voxels); the 4-colour model has no level output. 4-colour only: steps_bad (consecutive predicted vertebrae whose
colour does not step +1), windows, min_agree (worst alignment agreement of a window; < LOW_AGREE = flagged),
independent (windows without enough overlap to align).

Outputs (CSV / markdown in evaluation/ next to this file)
  evaluation/<run>/<checkpoint>/<test set>/
      per_scan.csv, per_vertebra.csv, summary.md    4-colour
      comparison.csv, comparison.md                  4-colour vs TotalSegmentator on the scans scored by both
      run.json                                       the checkpoint these results are from
  evaluation/totalsegmentator/<test set>/per_scan.csv, per_vertebra.csv
  <out>/<run>/test_<checkpoint>/<test set>/predictions/<scan>.nii.gz
      4-colour vertebrae 1..N top first (uint8, header of the component mask), in the data folder (too large here)
Resumable: scans already in a per_scan.csv are skipped (--overwrite starts again). The 4-colour results of a test
set start again by themselves when the checkpoint changed (its epoch or file time differs from run.json).

  uv run test.py -s                         # both test sets, checkpoint_best, tta
  uv run test.py -s --test-set rsna         # one test set (verse_test | rsna)
  uv run test.py -s --checkpoint final      # another checkpoint -> evaluation/<run>/final/
  uv run test.py -s --limit 2               # first 2 scans of each test set
  uv run test.py -s --skip-model            # score TotalSegmentator only and rewrite the comparisons
  uv run test.py -s --skip-totalsegmentator # 4-colour only
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from training import (COMP_IGNORE, COMP_PARTS, IGNORE, LOW_AGREE, SPLIT_CSV, SRC_SPACING, VERSE_ORDER,
                      add_location_args, build_cache, build_unet, cache_path, colour_instances, colour_steps, free_gb,
                      level_name, level_order, list_scans, load_pair, min_vox, predict_colours, region, resolve_paths,
                      score_instances)

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, 'evaluation')
TEST_SETS = ('verse_test', 'rsna')
DATASET = {'verse_test': 'verse', 'rsna': 'rsna'}
TITLE = {'verse_test': 'VerSe test', 'rsna': 'RSNA2022 (external test set)'}
# split.csv test_reason of the verse_test scans = their VerSe release (../make_split.py)
TEST_RELEASES = (('test19', 'VerSe 2019 test'), ('test20', 'VerSe 2020 test'))
TS_PREDICTIONS = {
    'spark': {'verse': '/home/rindoan/Documents/PhD/Data/segmentation/validation/zero_shot/predictions',
              'rsna': '/home/rindoan/Documents/PhD/Data/binary/ts_labels'},
    'cluster': {'verse': '/vast/s222440401/segmentation/validation/zero_shot/predictions',
                'rsna': '/vast/s222440401/binary/ts_labels'},
}
MIN_FREE_GB = 16
EXIT_LOW_RAM = 75                       # run_training.sh runs the script again after a pause
SCAN_FIELDS = ['scan', 'n_gt', 'n_pred', 'count_ok', 'clean', 'all_clean', 'order_ok', 'matched_dice', 'split',
               'merged', 'steps_bad', 'windows', 'min_agree', 'independent', 'low_agree', 'seconds']
VERT_FIELDS = ['scan', 'level', 'name', 'region', 'voxels', 'cover_main', 'dice', 'clean', 'split', 'merged']
TS_SCAN_FIELDS = ['scan', 'n_gt', 'n_pred', 'count_ok', 'clean', 'all_clean', 'order_ok', 'matched_dice',
                  'dice_level', 'split', 'merged', 'seconds']
TS_VERT_FIELDS = ['scan', 'level', 'name', 'region', 'voxels', 'cover_main', 'dice', 'dice_level', 'clean',
                  'split', 'merged']
PAIR_FIELDS = ['scan', 'test_reason', 'n_gt', 'fc_n_pred', 'ts_n_pred', 'fc_clean', 'ts_clean', 'fc_all_clean',
               'ts_all_clean', 'fc_count_ok', 'ts_count_ok', 'fc_order_ok', 'ts_order_ok', 'fc_dice', 'ts_dice',
               'ts_dice_level', 'fc_split', 'ts_split', 'fc_merged', 'ts_merged']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_location_args(p)
    p.add_argument('--test-set', choices=TEST_SETS + ('both',), default='both')
    p.add_argument('--checkpoint', choices=('best', 'final', 'latest'), default='best')
    p.add_argument('--no-tta', action='store_true', help='no left-right mirror averaging')
    p.add_argument('--overwrite', action='store_true', help='score every scan again')
    p.add_argument('--limit', type=int, default=0, help='only the first N scans of each test set (tests)')
    p.add_argument('--skip-model', action='store_true', help='do not run the 4-colour model')
    p.add_argument('--skip-totalsegmentator', action='store_true', help='do not score TotalSegmentator')
    p.add_argument('--eval-dir', default=EVAL_DIR, help=f'results folder (default {EVAL_DIR})')
    args = p.parse_args()
    args = resolve_paths(p, args)
    if args.run_name == 'totalsegmentator':
        p.error('--run-name totalsegmentator is the folder of the TotalSegmentator results')
    args.sets = TEST_SETS if args.test_set == 'both' else (args.test_set,)
    args.ts_dirs = TS_PREDICTIONS['spark' if args.spark else 'cluster']
    return args


def test_scans(args, test_set):
    """[(scan, test reason)] of a test set."""
    if test_set == 'rsna':
        rows = [(s, '') for s in list_scans(args.paths['rsna']['comp'])]
    else:
        with open(SPLIT_CSV) as f:
            rows = sorted((r['scan'], r['test_reason']) for r in csv.DictReader(f) if r['split'] == 'test')
    return rows[:args.limit] if args.limit else rows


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


# ----------------------------------------------------------------------------------------------- 4-colour
def load_model(args, device):
    ck = os.path.join(args.run_dir, f'checkpoint_{args.checkpoint}.pth')
    if not os.path.exists(ck):
        print(f'no checkpoint {ck} (train first, or choose another with --checkpoint)', flush=True)
        sys.exit(2)                         # run_training.sh does not retry exit code 2
    model = build_unet().to(device)
    state = torch.load(ck, map_location=device, weights_only=False)
    model.load_state_dict(state['model'])
    model.eval()
    info = {'run': args.run_name, 'checkpoint': args.checkpoint, 'path': ck, 'epoch': int(state['epoch']),
            'mtime': os.path.getmtime(ck), 'tta': not args.no_tta}
    return model, info


@torch.no_grad()
def predict_scan(model, args, dataset, scan, nii_dir, device):
    t0 = time.time()
    d = np.load(cache_path(args.cache, dataset, scan))
    lo, hi = d['lo'], d['hi']
    x = torch.from_numpy(d['x']).to(device)
    probs, log = predict_colours(model, x, tta=not args.no_tta)
    crop = tuple(int(h - l) for l, h in zip(lo, hi))
    col = F.interpolate(probs[None, 1:].half(), size=crop, mode='trilinear', align_corners=False)[0]
    col = (col.argmax(0) + 1).to(torch.uint8).cpu().numpy()
    del probs
    img, comp, gt = load_pair(dataset, scan, args.paths)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    bone = np.isin(comp[sl], COMP_PARTS)
    inst, cols = colour_instances(np.where(bone, col, 0).astype(np.uint8), min_vox(SRC_SPACING))
    full = np.zeros(comp.shape, inst.dtype)
    full[sl] = inst
    out = nib.Nifti1Image(full, img.affine, img.header)
    out.set_data_dtype(full.dtype)
    path = os.path.join(nii_dir, scan + '.nii.gz')
    nib.save(out, path[:-7] + '.tmp.nii.gz')
    os.replace(path[:-7] + '.tmp.nii.gz', path)

    g = gt[sl]
    slot = level_order(np.unique(g[g > 0]), dataset)
    lut = np.zeros(max(max(slot), int(g.max())) + 1, np.int64)
    for l, s in slot.items():
        lut[l] = s + 1
    gid = np.where(bone & (g > 0), lut[np.maximum(g, 0)], 0)
    gid[(comp[sl] == COMP_IGNORE) | (bone & (g == 0))] = IGNORE
    s, verts = score_instances(inst, gid, min_vox(SRC_SPACING))
    agrees = [w['agree'] for w in log if not math.isnan(w['agree'])]
    s.update(scan=scan, steps_bad=colour_steps(cols), windows=len(log),
             min_agree=min(agrees) if agrees else float('nan'), independent=sum(math.isnan(w['agree']) for w in log[1:]),
             seconds=time.time() - t0)
    s['low_agree'] = bool(agrees) and s['min_agree'] < LOW_AGREE
    by_slot = {v: k for k, v in slot.items()}
    rows = []
    for k, v in verts.items():
        level = by_slot[k - 1]
        name = level_name(level, dataset)
        rows.append(dict(scan=scan, level=level, name=name, region=region(name), **v))
    return s, rows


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


def run_model(args, test_set, scans, model, info, device):
    dataset = DATASET[test_set]
    out_dir = model_dir(args, test_set)
    nii_dir = os.path.join(args.run_dir, f'test_{args.checkpoint}', test_set, 'predictions')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(nii_dir, exist_ok=True)
    scan_csv, vert_csv = os.path.join(out_dir, 'per_scan.csv'), os.path.join(out_dir, 'per_vertebra.csv')
    start_fresh_if_changed(out_dir, info, args.overwrite, [scan_csv, vert_csv])
    names = [s for s, _ in scans]
    done = {r['scan'] for r in read(scan_csv)}
    todo = [s for s in names if s not in done and os.path.exists(cache_path(args.cache, dataset, s))]
    print(f'{info["path"]} (epoch {info["epoch"]}): {len(todo)} of {len(names)} {test_set} scans to predict '
          f'-> {out_dir}', flush=True)
    failed = []
    for i, scan in enumerate(todo):
        if free_gb() < MIN_FREE_GB:
            print(f'only {free_gb():.0f} GB RAM free: stopping (run again to continue)', flush=True)
            sys.exit(EXIT_LOW_RAM)
        try:
            s, rows = predict_scan(model, args, dataset, scan, nii_dir, device)
        except Exception as e:  # noqa: BLE001
            print(f'{scan}: FAILED {e!r}', flush=True)
            failed.append(scan)
            continue
        append(scan_csv, SCAN_FIELDS, [s])
        append(vert_csv, VERT_FIELDS, rows)
        print(f'[{i + 1}/{len(todo)}] 4-colour {scan}: {s["n_gt"]} vertebrae, {s["n_pred"]} predicted, clean '
              f'{s["clean"]:.2f}, matched Dice {s["matched_dice"]:.3f}, colour steps off {s["steps_bad"]}, '
              f'{s["windows"]} windows (min agreement {s["min_agree"]:.2f}), {s["seconds"]:.0f} s', flush=True)
        torch.cuda.empty_cache()
    missing = [s for s in names if not os.path.exists(cache_path(args.cache, dataset, s))]
    if missing:
        print(f'{len(missing)} scans without a cache entry (see the cache build above): {missing}', flush=True)
        failed += missing
    write_summary(args, test_set, info)
    return failed


def write_summary(args, test_set, info):
    out_dir = model_dir(args, test_set)
    sc, vt = read(os.path.join(out_dir, 'per_scan.csv')), read(os.path.join(out_dir, 'per_vertebra.csv'))
    if not sc:
        return
    b = lambda r, k: r[k] == 'True'
    f = lambda r, k: float(r[k])

    def vert_line(name, rows):
        if not rows:
            return f'| {name} | 0 | | | | | |'
        n = len(rows)
        return (f'| {name} | {n} | {sum(b(r, "clean") for r in rows) / n:.3f} | {sum(b(r, "split") for r in rows) / n:.3f} '
                f'| {sum(b(r, "merged") for r in rows) / n:.3f} | {np.mean([f(r, "dice") for r in rows]):.3f} '
                f'| {np.mean([f(r, "cover_main") for r in rows]):.3f} |')

    def scan_line(name, rows):
        if not rows:
            return f'| {name} | 0 | | | | | |'
        return (f'| {name} | {len(rows)} | {np.mean([b(r, "all_clean") for r in rows]):.3f} '
                f'| {np.mean([b(r, "count_ok") for r in rows]):.3f} | {np.mean([b(r, "order_ok") for r in rows]):.3f} '
                f'| {np.mean([f(r, "matched_dice") for r in rows]):.3f} '
                f'| {np.mean([b(r, "low_agree") for r in rows]):.3f} |')

    lines = [f'# 4-colour vertebra separation: {args.run_name}, {TITLE[test_set]}', '',
             f'checkpoint {info["checkpoint"]} (epoch {info["epoch"]}), tta {info["tta"]}, input = ground-truth '
             f'component mask, {SRC_SPACING} mm', '',
             '## Per vertebra', '', '| vertebrae | n | clean | split | merged | matched Dice | main share |',
             '|---|---|---|---|---|---|---|', vert_line('all', vt)]
    for reg in ('cervical', 'thoracic', 'lumbar'):
        lines.append(vert_line(reg, [r for r in vt if r['region'] == reg]))
    lines += ['', '## Per scan', '',
              '| scans | n | all clean | count ok | order ok | matched Dice | alignment flagged |',
              '|---|---|---|---|---|---|---|', scan_line('all', sc)]
    for name, lo, hi in (('<= 6 vertebrae', 0, 6), ('7-12', 7, 12), ('13+', 13, 999)):
        lines.append(scan_line(name, [r for r in sc if lo <= int(r['n_gt']) <= hi]))
    bad = sorted(sc, key=lambda r: float(r['clean']))[:15]
    lines += ['', '## Worst scans (share of clean vertebrae)', '',
              '| scan | n_gt | n_pred | clean | split | merged | steps_bad | min_agree |', '|---|---|---|---|---|---|---|---|']
    lines += [f'| {r["scan"]} | {r["n_gt"]} | {r["n_pred"]} | {float(r["clean"]):.2f} | {r["split"]} | {r["merged"]} '
              f'| {r["steps_bad"]} | {float(r["min_agree"]):.2f} |' for r in bad]
    with open(os.path.join(out_dir, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


# ----------------------------------------------------------------------------------------------- TotalSegmentator
def kept_ground_truth(comp, gt, dataset):
    """Instance ids on kept part voxels, with the same slots as predict_scan."""
    present = np.unique(gt[gt > 0])
    slot = level_order(present, dataset)
    lut = np.zeros(max([0, *slot, int(gt.max())]) + 1, np.int64)
    for level, s in slot.items():
        lut[level] = s + 1
    bone = np.isin(comp, COMP_PARTS)
    gid = np.where(bone & (gt > 0), lut[np.maximum(gt, 0)], 0)
    gid[(comp == COMP_IGNORE) | (bone & (gt == 0))] = IGNORE
    return gid, slot


def anatomical_ids(labels):
    """VerSe level numbers -> ids that increase down the spine, T13 between T12 and L1."""
    rank = np.zeros(max(int(labels.max()) + 1, len(VERSE_ORDER) + 1), np.int16)
    for i, level in enumerate(VERSE_ORDER):
        if level < len(rank):
            rank[level] = i + 1
    return rank[np.clip(labels, 0, len(rank) - 1)]


def level_dice(labels, gid, level, slot_id):
    """Dice of TotalSegmentator label `level` with ground-truth slot `slot_id`, on scored voxels only."""
    scored = (gid > 0) & (gid != IGNORE)
    gmask = gid == slot_id
    inter = np.count_nonzero(gmask & (labels == level))
    size = int(gmask.sum()) + int(np.count_nonzero(scored & (labels == level)))
    return (2 * inter / size) if size else 0.0


def score_totalsegmentator(args, dataset, scan):
    """Score one saved zero-shot prediction. Returns (scan row, vertebra rows)."""
    t0 = time.time()
    path = None
    for ext in ('.nii.gz', '.nii'):
        if os.path.exists(os.path.join(args.ts_dirs[dataset], scan + ext)):
            path = os.path.join(args.ts_dirs[dataset], scan + ext)
            break
    if path is None:
        raise FileNotFoundError(f'no TotalSegmentator prediction of {scan} in {args.ts_dirs[dataset]}')
    labels = np.asarray(nib.load(path).dataobj)
    labels = (np.rint(labels) if labels.dtype.kind == 'f' else labels).astype(np.int16)
    _, comp, gt = load_pair(dataset, scan, args.paths)
    if labels.shape != comp.shape:
        raise ValueError(f'{scan}: TotalSegmentator {labels.shape} vs component mask {comp.shape}')
    gid, slot = kept_ground_truth(comp, gt, dataset)
    summary, verts = score_instances(anatomical_ids(labels), gid, min_vox(SRC_SPACING))
    by_slot = {v: k for k, v in slot.items()}
    rows = []
    for k, v in verts.items():
        level = by_slot[k - 1]
        name = level_name(level, dataset)
        v = dict(v)
        v['dice_level'] = level_dice(labels, gid, level, k)
        rows.append(dict(scan=scan, level=level, name=name, region=region(name), **v))
    summary.update(scan=scan, dice_level=float(np.mean([r['dice_level'] for r in rows])) if rows else float('nan'),
                   seconds=time.time() - t0)
    return summary, rows


def run_totalsegmentator(args, test_set, scans):
    dataset = DATASET[test_set]
    if not os.path.isdir(args.ts_dirs[dataset]):
        print(f'no TotalSegmentator predictions in {args.ts_dirs[dataset]}', flush=True)
        sys.exit(2)
    out_dir = ts_dir(args, test_set)
    os.makedirs(out_dir, exist_ok=True)
    scan_csv, vert_csv = os.path.join(out_dir, 'per_scan.csv'), os.path.join(out_dir, 'per_vertebra.csv')
    if args.overwrite:
        remove(scan_csv, vert_csv)
    done = {r['scan'] for r in read(scan_csv)}
    todo = [s for s, _ in scans if s not in done]
    print(f'TotalSegmentator {args.ts_dirs[dataset]}: {len(todo)} of {len(scans)} {test_set} scans to score '
          f'-> {out_dir}', flush=True)
    failed = []
    for i, scan in enumerate(todo):
        try:
            s, verts = score_totalsegmentator(args, dataset, scan)
        except Exception as e:  # noqa: BLE001
            print(f'{scan}: FAILED {e!r}', flush=True)
            failed.append(scan)
            continue
        append(scan_csv, TS_SCAN_FIELDS, [s])
        append(vert_csv, TS_VERT_FIELDS, verts)
        print(f'[{i + 1}/{len(todo)}] TotalSegmentator {scan}: {s["n_gt"]} vertebrae, {s["n_pred"]} predicted, '
              f'clean {s["clean"]:.2f}, matched Dice {s["matched_dice"]:.3f}, '
              f'level Dice {s["dice_level"]:.3f}, {s["seconds"]:.0f} s', flush=True)
    return failed


# ----------------------------------------------------------------------------------------------- comparison
def truth(row, key):
    return row[key] == 'True'


def fmt(rows, key, digits=3):
    vals = [r[key] for r in rows if str(r.get(key, '')) != '']
    if not vals:
        return ''
    return f'{np.mean([float(v) for v in vals]):.{digits}f}'


def rate(rows, key):
    if not rows:
        return ''
    return f'{np.mean([truth(r, key) for r in rows]):.3f}'


def vert_line(name, rows):
    if not rows:
        return f'| {name} | 0 | | | | | | |'
    return (f'| {name} | {len(rows)} | {rate(rows, "clean")} | {rate(rows, "split")} | {rate(rows, "merged")} '
            f'| {fmt(rows, "dice")} | {fmt(rows, "dice_level")} | {fmt(rows, "cover_main")} |')


def scan_line(name, rows):
    if not rows:
        return f'| {name} | 0 | | | | | | |'
    return (f'| {name} | {len(rows)} | {rate(rows, "all_clean")} | {rate(rows, "count_ok")} | {rate(rows, "order_ok")} '
            f'| {fmt(rows, "matched_dice")} | {fmt(rows, "dice_level")} |')


def write_comparison(args, test_set, scans, info):
    out_dir = model_dir(args, test_set)
    t_dir = ts_dir(args, test_set)
    reasons = dict(scans)
    fc_scans = {r['scan']: r for r in read(os.path.join(out_dir, 'per_scan.csv')) if r['scan'] in reasons}
    ts_scans = {r['scan']: r for r in read(os.path.join(t_dir, 'per_scan.csv')) if r['scan'] in reasons}
    fc_verts = read(os.path.join(out_dir, 'per_vertebra.csv'))
    ts_verts = read(os.path.join(t_dir, 'per_vertebra.csv'))
    both = sorted(set(fc_scans) & set(ts_scans))
    if not both:
        print(f'{test_set}: no scan is scored for both models yet', flush=True)
        return
    paired = []
    for scan in both:
        a, b = fc_scans[scan], ts_scans[scan]
        paired.append(dict(
            scan=scan, test_reason=reasons.get(scan, ''), n_gt=a['n_gt'], fc_n_pred=a['n_pred'],
            ts_n_pred=b['n_pred'], fc_clean=a['clean'], ts_clean=b['clean'], fc_all_clean=a['all_clean'],
            ts_all_clean=b['all_clean'], fc_count_ok=a['count_ok'], ts_count_ok=b['count_ok'],
            fc_order_ok=a['order_ok'], ts_order_ok=b['order_ok'], fc_dice=a['matched_dice'],
            ts_dice=b['matched_dice'], ts_dice_level=b['dice_level'], fc_split=a['split'], ts_split=b['split'],
            fc_merged=a['merged'], ts_merged=b['merged']))
    with open(os.path.join(out_dir, 'comparison.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        w.writeheader()
        w.writerows(paired)

    def blank_level(rows):
        return [dict(r, dice_level='') for r in rows]

    both_set = set(both)
    fc_both = [r for r in fc_verts if r['scan'] in both_set]
    ts_both = [r for r in ts_verts if r['scan'] in both_set]
    ts_source = args.ts_dirs[DATASET[test_set]]
    lines = [
        f'# 4-colour vs zero-shot TotalSegmentator: {TITLE[test_set]}', '',
        f'{len(both)} of {len(scans)} scans scored for both. 4-colour run {args.run_name}, checkpoint '
        f'{info["checkpoint"]} (epoch {info["epoch"]}), tta {info["tta"]}, input = ground-truth component mask. '
        f'TotalSegmentator input = CT ({ts_source}).', '',
        'Shared scores use the kept body / arch / spinous voxels only. clean / split / merged / matched Dice '
        'ignore level names. level Dice is TotalSegmentator\'s own label against the ground-truth level on those '
        'voxels; the 4-colour model does not predict a level, so that column is empty for it. '
        'order ok for TotalSegmentator means those matched labels increase down the spine, so a uniform naming '
        'shift still passes. order ok for 4-colour means the pieces numbered from the top stay in that order.'
        + (' VerSe test = the official test sets of VerSe 2019 and VerSe 2020 (shown apart per scan).'
           if test_set == 'verse_test' else ''), '',
        '## Per vertebra', '',
        '| model | vertebrae | n | clean | split | merged | matched Dice | level Dice | main share |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for title, rows, blank in (('4-colour', fc_both, True), ('TotalSegmentator', ts_both, False)):
        groups = [('all', rows)]
        for reg in ('cervical', 'thoracic', 'lumbar'):
            groups.append((reg, [r for r in rows if r['region'] == reg]))
        for name, group in groups:
            shown = blank_level(group) if blank else group
            lines.append(f'| {title} {vert_line(name, shown)}')
    lines += ['', '## Per scan', '',
              '| model | scans | n | all clean | count ok | order ok | matched Dice | level Dice |',
              '|---|---|---|---|---|---|---|---|']
    fc_sc = [fc_scans[s] for s in both]
    ts_sc = [ts_scans[s] for s in both]
    for title, rows, blank in (('4-colour', fc_sc, True), ('TotalSegmentator', ts_sc, False)):
        shown = [dict(r, dice_level='') for r in rows] if blank else rows
        lines.append(f'| {title} {scan_line("all", shown)}')
        if test_set == 'verse_test':
            for reason, label in TEST_RELEASES:
                subset = [r for r, scan in zip(shown, both) if reasons.get(scan) == reason]
                lines.append(f'| {title} {scan_line(label, subset)}')

    fc_d = np.array([float(r['fc_dice']) for r in paired])
    ts_d = np.array([float(r['ts_dice']) for r in paired])
    better = int((fc_d > ts_d + 1e-4).sum())
    worse = int((ts_d > fc_d + 1e-4).sum())
    lines += ['', '## Paired matched Dice (per scan)', '',
              f'4-colour minus TotalSegmentator: mean {fc_d.mean() - ts_d.mean():+.3f}. '
              f'4-colour higher on {better} scans, lower on {worse}, tied on {len(paired) - better - worse}.',
              '',
              '| scan | reason | n_gt | 4-colour Dice | TotalSegmentator Dice | level Dice | 4-colour clean | '
              'TotalSegmentator clean |',
              '|---|---|---|---|---|---|---|---|']
    gap = sorted(paired, key=lambda r: float(r['fc_dice']) - float(r['ts_dice']))
    show = gap[:8] + [r for r in gap[-8:] if r not in gap[:8]]
    for r in show:
        lines.append(f'| {r["scan"]} | {r["test_reason"]} | {r["n_gt"]} | {float(r["fc_dice"]):.3f} '
                     f'| {float(r["ts_dice"]):.3f} | {float(r["ts_dice_level"]):.3f} | {float(r["fc_clean"]):.2f} '
                     f'| {float(r["ts_clean"]):.2f} |')
    lines += ['', 'Largest matched-Dice gaps, lowest first and then highest (at most eight each). '
              'Every scan is in comparison.csv.']
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out_dir, 'comparison.md'), 'w') as f:
        f.write(text)
    print(text, flush=True)


def main():
    args = parse_args()
    model, info, device = None, None, None
    scans_of = {t: test_scans(args, t) for t in args.sets}
    if not args.skip_model:
        if not torch.cuda.is_available():
            sys.exit('needs a GPU')
        os.makedirs(args.cache, exist_ok=True)      # before CUDA is initialised: build_cache starts processes
        for test_set in args.sets:
            build_cache([(DATASET[test_set], s, args.paths, args.cache) for s, _ in scans_of[test_set]], test_set)
        device = torch.device('cuda')
        model, info = load_model(args, device)
    failed = []
    for test_set in args.sets:
        scans = scans_of[test_set]
        print(f'=== {TITLE[test_set]}: {len(scans)} scans', flush=True)
        if model is not None:
            failed += run_model(args, test_set, scans, model, info, device)
        if not args.skip_totalsegmentator:
            failed += run_totalsegmentator(args, test_set, scans)
        meta = os.path.join(model_dir(args, test_set), 'run.json')
        if info is None and os.path.exists(meta):
            with open(meta) as f:
                info_set = json.load(f)
        else:
            info_set = info
        if info_set is not None:
            write_comparison(args, test_set, scans, info_set)
    if failed:
        print(f'{len(failed)} scans failed: {failed}', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
