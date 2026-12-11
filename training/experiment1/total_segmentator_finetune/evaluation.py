"""Evaluate the trained TotalSegmentator decoder on every prepared VerSe scan.

The CT goes through the same 1.5 mm resampling and normalisation as training.
Ground truth is class-agnostic, as in training: the most superior vertebra with
at least MIN_VERT_VOX voxels at 1.5 mm is 1, and each vertebra below it is one
more. Order is the superior-inferior centroid, not the VerSe label number
(label 28 is T13 and sits between T12 and L1). Pieces smaller than that are
background. Full scans and the same cuts 1..7 are scored with the training
metrics.

Results are written next to this file, in verse/per_study.csv and verse/summary.md.
A scan already present in the csv is skipped, so a stopped job can be submitted again.

    uv run evaluation.py -c
    uv run evaluation.py -s
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import torch

import finetune as net

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(HERE, 'verse')
CSV_NAME = 'per_study.csv'
SUMMARY_NAME = 'summary.md'
FAIL_NAME = 'failures.csv'
WORKERS = 4

CLUSTER_VERSE = '/vast/s222440401/Verse_validation'
SPARK_VERSE = '/home/rindoan/Documents/PhD/Data/Verse'


def list_scans(root):
    images, segs = os.path.join(root, 'images_nii'), os.path.join(root, 'segmentations_nii')
    ids = []
    for name in os.listdir(images):
        if name.endswith('.nii.gz'):
            scan = name[:-len('.nii.gz')]
        elif name.endswith('.nii'):
            scan = name[:-len('.nii')]
        else:
            continue
        if net.find_volume(segs, scan):
            ids.append(scan)
    return sorted(ids)


def cache_scan(job):
    """Prepared VerSe scan -> <cache>/<scan>.npz. CT matches training; labels stay VerSe ids."""
    scan, root, cache = job
    out = os.path.join(cache, scan + '.npz')
    if os.path.exists(out):
        return scan
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape
    img = nib.load(net.find_volume(os.path.join(root, 'images_nii'), scan))
    if not np.allclose(img.header.get_zooms()[:3], net.SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: spacing {img.header.get_zooms()[:3]}, expected {net.SRC_SPACING} mm')
    ct = np.asanyarray(img.dataobj).astype(np.float32)
    seg = np.rint(np.asanyarray(nib.load(net.find_volume(os.path.join(root, 'segmentations_nii'), scan)).dataobj))
    shape = ct.shape
    new_shape = [int(round(s * net.SRC_SPACING / net.TS_SPACING)) for s in shape]
    ct = np.ascontiguousarray(np.flip(ct, (0, 1, 2)))
    seg = np.ascontiguousarray(np.flip(seg.astype(np.int16), (0, 1, 2)))
    spacing = dict(current_spacing=[net.SRC_SPACING] * 3, new_spacing=[net.TS_SPACING] * 3,
                   order_z=0, force_separate_z=False)
    ct = resample_data_or_seg_to_shape(ct[None], new_shape, is_seg=False, order=3, **spacing)[0]
    seg = resample_data_or_seg_to_shape(seg[None], new_shape, is_seg=True, order=1, **spacing)[0]
    ct = (np.clip(ct, *net.CT_CLIP) - net.CT_MEAN) / net.CT_STD
    seg = np.rint(seg).astype(np.int16)
    tmp = f'{out[:-4]}.tmp.{os.getpid()}.npz'
    np.savez(tmp, ct=ct.astype(np.float16), seg=seg, shape=np.array(shape))
    os.replace(tmp, out)
    return scan


def build_cache(scans, root, cache):
    os.makedirs(cache, exist_ok=True)
    todo = [s for s in scans if not os.path.exists(os.path.join(cache, s + '.npz'))]
    if not todo:
        return
    print(f'building the 1.5 mm VerSe cache for {len(todo)} scans -> {cache}', flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, s in enumerate(ex.map(cache_scan, [(s, root, cache) for s in todo]), 1):
            print(f'  [{i}/{len(todo)}] {s}', flush=True)


def class_agnostic(seg):
    """VerSe labels at 1.5 mm (axis 0 inferior -> superior) -> class-agnostic volume, the original
    label of vertebra 1, 2, ... (most superior first) and the voxel coordinates of each."""
    seg = np.asarray(seg)
    order = []
    for label in range(1, int(seg.max()) + 1):
        idx = np.nonzero(seg == label)
        n = len(idx[0])
        if n >= net.MIN_VERT_VOX:
            order.append((float(idx[0].mean()), label))
    order.sort(key=lambda item: -item[0])
    lut = np.zeros(int(seg.max()) + 1, np.uint8)
    levels = []
    for rank, (_, label) in enumerate(order, 1):
        lut[label] = rank
        levels.append(label)
    lab = lut[seg].astype(np.uint8)
    if not levels:
        return lab, levels, []
    nz = np.nonzero(lab)
    pts, val = np.stack(nz, 1).astype(np.float32), lab[nz]
    vox = [pts[val == i] for i in range(1, len(levels) + 1)]
    return lab, levels, vox


class VerseScan:
    """The fields evaluate()'s scoring uses. lab is class-agnostic: 1 = most superior."""

    def __init__(self, scan, cache, device):
        d = np.load(os.path.join(cache, scan + '.npz'))
        self.id = scan
        self.ct = torch.from_numpy(d['ct']).to(device)
        lab, self.levels, self.vox = class_agnostic(d['seg'])
        self.lab = torch.from_numpy(lab).to(device)
        self.native_shape = tuple(int(v) for v in d['shape'])


def finished(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline='') as f:
        return {row['study_id'] for row in csv.DictReader(f)}


def append_rows(path, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def one_scan(model, scan, root, cache, device):
    st = VerseScan(scan, cache, device)
    gt_nii = nib.load(net.find_volume(os.path.join(root, 'segmentations_nii'), scan))
    levels = np.rint(np.asanyarray(gt_nii.dataobj)).astype(np.int32)
    if levels.shape != st.native_shape:
        raise ValueError(f'{scan}: mask {levels.shape}, image {st.native_shape}')
    rows = []
    for j, top in net.scan_versions(st):
        outs = net.predict(model, st.ct if top is None else st.ct[:top + 1])
        first = 0 if top is None else net.native_first_kept(top, st.ct.shape[0], st.native_shape[0])
        gt, optional = net.native_truth(st, levels, top)
        for name in net.OUTPUTS:
            pred = net.to_native(outs[name], st.native_shape, st.ct.shape[0])
            pred[:first] = 0
            rows.append({'study_id': scan, 'cut': j, 'output': name, **net.score(pred, gt, optional)})
    del st
    return rows


def write_summary(csv_path, summary_path, n_fail, verse):
    import pandas as pd
    df = pd.read_csv(csv_path)
    df['scan'] = np.where(df['cut'] == 0, 'full', 'cut')
    df['wrong_count'] = (df['n_pred'] != df['n_gt']).astype(int)
    n = df['study_id'].nunique()
    n_cut = len(df[(df['scan'] == 'cut') & (df['output'] == net.OUTPUTS[0])])
    lines = [
        '# VerSe validation: TotalSegmentator fine-tune, class-agnostic labels', '',
        f'{n} VerSe scans at 0.7 mm from {verse}. Ground truth is class-agnostic, as in training: '
        f'1 = most superior vertebra with at least {net.MIN_VERT_VOX} voxels at 1.5 mm, then +1 downwards '
        f'(centroid order, so T13 / label 28 stays between T12 and L1). full = whole scans; cut = the same '
        f'scans ending halfway between vertebra j and j+1 (j = {net.CUT_EVAL[0]}..{net.CUT_EVAL[-1]}), '
        f'{n_cut} scans. finetune = renumbered by centroid from the top, finetune_raw = the decoder\'s own '
        f'numbering; zero_shot = TotalSegmentator. Failing vertebra = Dice < {net.FAIL_DICE}; '
        f'sliver_dropped = scans scored without a top vertebra that is < {net.OPTIONAL_TOP:.0%} visible. '
        f'Scans that failed to run: {n_fail}.', '',
    ]
    for scan in ('full', 'cut'):
        d = df[df['scan'] == scan]
        if d.empty:
            continue
        table = d.groupby('output', sort=False).agg(
            scans=('study_id', 'size'), dice_ordered=('dice_ordered', 'mean'),
            dice_matched=('dice_matched', 'mean'), dice_fg=('dice_fg', 'mean'), top_ok=('top_ok', 'mean'),
            failing=('n_fail', 'sum'), failing_shape=('n_fail_shape', 'sum'), shifted=('n_shifted', 'sum'),
            wrong_count=('wrong_count', 'sum'), sliver_dropped=('top_dropped', 'sum')).reindex(net.OUTPUTS)
        lines += [f'## {scan} scans', '', '```', table.round(4).to_string(), '```', '']
        tables = {o: g.set_index(['study_id', 'cut']) for o, g in d.groupby('output')}
        for a, b in ((net.OUTPUTS[1], net.OUTPUTS[0]), (net.OUTPUTS[2], net.OUTPUTS[0]),
                     (net.OUTPUTS[1], net.OUTPUTS[2])):
            diff = (tables[a]['dice_ordered'] - tables[b]['dice_ordered'].reindex(tables[a].index)).dropna()
            lines.append(f'- {a} vs {b} ({scan}): ordered Dice {diff.mean():+.4f}, '
                         f'better in {(diff > 1e-4).sum()}, worse in {(diff < -1e-4).sum()} of {len(diff)} scans')
        lines.append('')
    per_cut = df.pivot_table(index='cut', columns='output', values='dice_ordered', aggfunc='mean')
    per_cut = per_cut.reindex(columns=[o for o in net.OUTPUTS if o in per_cut.columns])
    lines += ['## Ordered Dice per cut (0 = full scan)', '', '```', per_cut.round(4).to_string(), '```', '']
    text = '\n'.join(lines) + '\n'
    with open(summary_path, 'w') as f:
        f.write(text)
    print('\n' + text, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true',
                     help=f'cluster weights and VerSe ({CLUSTER_VERSE}); this is also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'Spark weights and VerSe ({SPARK_VERSE})')
    args = p.parse_args()
    if args.spark:
        args.verse = SPARK_VERSE
        args.run_dir = os.path.join(net.SPARK_OUT, net.RUN)
        where = 'Spark'
    else:
        args.verse = CLUSTER_VERSE
        args.run_dir = os.path.join(net.CLUSTER_OUT, net.RUN)
        where = 'cluster'
    args.checkpoint = os.path.join(args.run_dir, 'checkpoint_final.pth')
    args.ts = net.SPARK_TS if args.spark else net.CLUSTER_TS
    args.cache = os.path.join(args.run_dir, 'verse_cache_1.5mm')
    for path in (args.verse, args.checkpoint, args.ts):
        if not os.path.exists(path):
            p.error(f'not found: {path} (expected on the {where})')
    return args


def main():
    args = parse_args()
    scans = list_scans(args.verse)
    if not scans:
        sys.exit(f'no scans in {args.verse}')
    os.makedirs(RESULT_DIR, exist_ok=True)
    csv_path = os.path.join(RESULT_DIR, CSV_NAME)
    done = finished(csv_path)
    todo = [s for s in scans if s not in done]
    print(f'VerSe {args.verse}: {len(scans)} scans, {len(done)} already scored, {len(todo)} to do', flush=True)
    print(f'checkpoint {args.checkpoint}', flush=True)
    print(f'results {RESULT_DIR}', flush=True)
    build_cache(todo, args.verse, args.cache)

    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    model = net.FinetuneNet(args.ts).to(device)
    model.load_trainable(torch.load(args.checkpoint, map_location=device, weights_only=False)['model'])
    model.eval()
    print(f'loaded {args.checkpoint}', flush=True)

    failures = []
    for i, scan in enumerate(todo, 1):
        t0 = time.time()
        try:
            rows = one_scan(model, scan, args.verse, args.cache, device)
            append_rows(csv_path, rows)
            full = [r for r in rows if r['output'] == net.OUTPUTS[1] and r['cut'] == 0][0]
            cut = [r['dice_ordered'] for r in rows if r['output'] == net.OUTPUTS[1] and r['cut'] > 0]
            cut_m = f'{np.mean(cut):.3f}' if cut else 'n/a'
            print(f'  [{i}/{len(todo)}] {scan}  {net.OUTPUTS[1]} ordered Dice full {full["dice_ordered"]:.3f} '
                  f'cut {cut_m}  ({time.time() - t0:.0f} s)', flush=True)
        except Exception as e:
            failures.append({'study_id': scan, 'error': f'{type(e).__name__}: {e}'})
            print(f'  [{i}/{len(todo)}] FAILED {scan}: {type(e).__name__}: {e}', flush=True)
            torch.cuda.empty_cache()
    if failures:
        append_rows(os.path.join(RESULT_DIR, FAIL_NAME), failures)
    if os.path.exists(csv_path):
        write_summary(csv_path, os.path.join(RESULT_DIR, SUMMARY_NAME), len(failures), args.verse)
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
