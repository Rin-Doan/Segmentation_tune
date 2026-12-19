"""Evaluate the trained binary-input nnU-Net (training.py) on every prepared VerSe scan.

Same evaluation as ../nn_unet/evaluation.py (the CT-input arm), so the two VerSe summaries compare directly:
  Ground truth is class-agnostic, as in training: the most superior vertebra with at least MIN_VERT_VOX voxels at
  1.5 mm is 1, and each vertebra below it is one more. Order is the superior-inferior centroid, not the VerSe label
  number (label 28 is T13 and sits between T12 and L1). Pieces smaller than that are background. Full scans and the
  same cuts 1..7 (the scan ends halfway between vertebra j and j+1) are scored with the training metrics, plus the size
  rule of training.py (size_pairs / size_out / size_out_gt, typical ratios from <run>/size_prior.csv; level pairs not
  seen in training, e.g. lumbar, use 1).

Input of the network: the binary zero-shot TotalSegmentator mask of each VerSe scan, i.e. the predictions of
../../../validation/evaluate/evaluation.py (raw CT, nnU-Net predictor, the same pipeline as generate_binary.py for
RSNA), any vertebra class -> 1, sacrum and background -> 0, resampled to 1.5 mm as in training. The CT is only used by
the frozen TotalSegmentator of the zero_shot reference output. As in training.py, the binary input of a cut scan is
the full-scan mask cut at the same height.

Caches: <run>/verse_cache_1.5mm (CT + labels: the same function as the other experiment 1 VerSe evaluations, so an
existing identical file of another run is hard-linked instead of recomputed, see SHARED_CACHES) and
<run>/verse_binary_cache_1.5mm. Prediction keeps one model's probabilities at a time (largest VerSe scan: 142 M voxels
at 1.5 mm, 1.4 G at 0.7 mm) so it fits the Spark's 64 GB cap; results are identical to training.py's predict.

Results next to this file: verse/per_study.csv, verse/summary.md, verse/failures.csv (another --run-name:
verse_<run>/). A scan already in the csv is skipped, so a stopped job can be run again.

    uv run evaluation.py -s                       # Spark paths; run 'binary'
    uv run evaluation.py -c                       # cluster paths; no flag = same as -c
    uv run evaluation.py -s --run-name x --limit 3
On the Spark, run_training.sh runs this after training (tmux 'run', 64 GB cap).
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

import training as net

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_NAME = 'per_study.csv'
SUMMARY_NAME = 'summary.md'
FAIL_NAME = 'failures.csv'
WORKERS = 3                     # cache building (the largest VerSe scans need ~12 GB each)
MIN_SPARE_GB = 16              # RAM left free beyond a scan's estimate (GB10: GPU memory = system RAM)
WAIT_MIN = 30                  # minutes to wait for that before skipping the scan
VERSE_SACRUM = 27               # VerSe numbers of the zero-shot predictions: 1-24 C1-L5, 26 S1, 27 sacrum

SPARK_VERSE = os.path.join(net.SPARK_DATA, 'Verse')
SPARK_VERSE_BINARY = os.path.join(net.SPARK_DATA, 'segmentation/validation/zero_shot/predictions')
CLUSTER_VERSE = os.path.join(net.CLUSTER_DATA, 'Verse_validation')
CLUSTER_VERSE_BINARY = os.path.join(net.CLUSTER_DATA, 'segmentation/validation/zero_shot/predictions')
# CT + label caches of other runs built by the identical cache_scan (hard-linked when present)
SHARED_CACHES = ['frozen_head/verse_cache_1.5mm', 'nnunet/verse_cache_1.5mm']


# ----------------------------------------------------------------------------------------------- data
def list_scans(root, binary_dir):
    images, segs = os.path.join(root, 'images_nii'), os.path.join(root, 'segmentations_nii')
    ids = []
    for name in os.listdir(images):
        scan = name.split('.nii')[0]
        if name.endswith(('.nii', '.nii.gz')) and net.find_volume(segs, scan) and net.find_volume(binary_dir, scan):
            ids.append(scan)
    return sorted(ids)


def cache_scan(job):
    """Prepared VerSe scan -> <cache>/<scan>.npz (CT as in training, labels stay VerSe ids). Same as
    ../nn_unet/evaluation.py; an identical file of another run's cache is hard-linked."""
    scan, root, cache, shared = job
    out = os.path.join(cache, scan + '.npz')
    if os.path.exists(out):
        return scan
    for folder in shared:
        src = os.path.join(folder, scan + '.npz')
        if os.path.exists(src):
            try:
                os.link(src, out)
                return scan
            except OSError:
                pass
    resample, spacing = net.resampling()
    img = nib.load(net.find_volume(os.path.join(root, 'images_nii'), scan))
    if not np.allclose(img.header.get_zooms()[:3], net.SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: spacing {img.header.get_zooms()[:3]}, expected {net.SRC_SPACING} mm')
    ct = np.asanyarray(img.dataobj).astype(np.float32)
    seg = np.rint(np.asanyarray(nib.load(net.find_volume(os.path.join(root, 'segmentations_nii'), scan)).dataobj))
    shape = ct.shape
    new_shape = [int(round(s * net.SRC_SPACING / net.TS_SPACING)) for s in shape]
    ct = np.ascontiguousarray(np.flip(ct, (0, 1, 2)))
    seg = np.ascontiguousarray(np.flip(seg.astype(np.int16), (0, 1, 2)))
    ct = resample(ct[None], new_shape, is_seg=False, order=3, **spacing)[0]
    seg = resample(seg[None], new_shape, is_seg=True, order=1, **spacing)[0]
    ct = (np.clip(ct, *net.CT_CLIP) - net.CT_MEAN) / net.CT_STD
    net.save_npz(out, ct=ct.astype(np.float16), seg=np.rint(seg).astype(np.int16), shape=np.array(shape))
    return scan


def cache_binary(job):
    """Zero-shot prediction (0.7 mm, VerSe numbers) -> <binary cache>/<scan>.npz: 'binary' (float16, 0..1) on the 1.5 mm
    grid of the CT cache (same flip and resampling as training.py's cache_binary)."""
    scan, binary_dir, cache, _ = job
    out = os.path.join(cache, scan + '.npz')
    if os.path.exists(out):
        return scan
    resample, spacing = net.resampling()
    img = nib.load(net.find_volume(binary_dir, scan))
    if not np.allclose(img.header.get_zooms()[:3], net.SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: prediction spacing {img.header.get_zooms()[:3]}, expected {net.SRC_SPACING} mm')
    lev = np.asanyarray(img.dataobj)
    b = ((lev > 0) & (lev != VERSE_SACRUM)).astype(np.float32)
    del lev
    new_shape = [int(round(s * net.SRC_SPACING / net.TS_SPACING)) for s in b.shape]
    b = np.ascontiguousarray(np.flip(b, (0, 1, 2)))
    b = np.clip(resample(b[None], new_shape, is_seg=False, order=1, **spacing)[0], 0, 1)
    net.save_npz(out, binary=b.astype(np.float16))
    return scan


def build_cache(fn, scans, src, cache, what, shared=()):
    os.makedirs(cache, exist_ok=True)
    todo = [s for s in scans if not os.path.exists(os.path.join(cache, s + '.npz'))]
    if not todo:
        return
    print(f'building the 1.5 mm VerSe {what} cache for {len(todo)} scans -> {cache}', flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, s in enumerate(ex.map(fn, [(s, src, cache, shared) for s in todo]), 1):
            if i % 25 == 0 or i == len(todo):
                print(f'  [{i}/{len(todo)}] {s}', flush=True)


def class_agnostic(seg):
    """VerSe labels at 1.5 mm (axis 0 inferior -> superior) -> class-agnostic volume, the original label of vertebra
    1, 2, ... (most superior first) and the voxel coordinates of each (as ../nn_unet/evaluation.py)."""
    seg = np.asarray(seg)
    order = []
    for label in range(1, int(seg.max()) + 1):
        idx = np.nonzero(seg == label)
        if len(idx[0]) >= net.MIN_VERT_VOX:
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
    return lab, levels, [pts[val == i] for i in range(1, len(levels) + 1)]


class VerseScan:
    """The fields training.py's scoring uses (as training.Study). lab is class-agnostic: 1 = most superior."""

    def __init__(self, scan, cache, binary_cache, device):
        d = np.load(os.path.join(cache, scan + '.npz'))
        self.id = scan
        self.ct = torch.from_numpy(d['ct']).to(device)
        self.binary = torch.from_numpy(np.load(os.path.join(binary_cache, scan + '.npz'))['binary']).to(device)
        lab, self.levels, self.vox = class_agnostic(d['seg'])
        if tuple(self.binary.shape) != lab.shape or tuple(self.ct.shape) != lab.shape:
            raise ValueError(f'{scan}: binary {tuple(self.binary.shape)} / CT {tuple(self.ct.shape)} vs labels '
                             f'{lab.shape} at 1.5 mm')
        self.lab = torch.from_numpy(lab).to(device)
        self.top0 = [float(v[:, 0].max()) for v in self.vox]
        faces = np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])
        on_edge = set(np.unique(faces).tolist())
        self.complete = [i not in on_edge for i in range(1, len(self.vox) + 1)]
        self.native_shape = tuple(int(v) for v in d['shape'])
        self.shape = tuple(lab.shape)


def read_prior(run_dir):
    """{RSNA / VerSe level of the upper vertebra: typical V(lower) / V(upper)} as used in training (default 1)."""
    prior = defaultdict(lambda: 1.0)
    with open(os.path.join(run_dir, 'size_prior.csv')) as f:
        for r in csv.DictReader(f):
            prior[int(r['level'])] = float(r['typical_used'])
    return prior


# ----------------------------------------------------------------------------------------------- inference
def sliding(fn, x, pad_value):
    """training.py's sliding window for ONE model: fn(window (1, 1, P, P, P)) -> logits (27, P, P, P);
    -> softmax probabilities (27, *x.shape) float32, computed in place (one 27-channel volume in memory)."""
    shape = tuple(x.shape)
    pad = [max(net.PATCH - s, 0) for s in shape]
    lo = [p // 2 for p in pad]
    xp = F.pad(x.float(), (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]), value=pad_value)
    pshape = xp.shape
    gauss = net.gaussian_weights(xp.device)
    acc = torch.zeros((net.N_CLASSES,) + tuple(pshape), device=xp.device)
    wsum = torch.zeros(pshape, device=xp.device)
    for z in net.window_starts(pshape[0]):
        for y in net.window_starts(pshape[1]):
            for w in net.window_starts(pshape[2]):
                sl = (slice(z, z + net.PATCH), slice(y, y + net.PATCH), slice(w, w + net.PATCH))
                with torch.autocast('cuda', dtype=net.amp()):
                    o = fn(xp[sl][None, None]).float()
                acc[(slice(None),) + sl] += o * gauss
                wsum[sl] += gauss
    del xp
    crop = tuple(slice(lo[d], lo[d] + shape[d]) for d in range(3))
    if any(pad):
        acc, wsum = acc[(slice(None),) + crop].contiguous(), wsum[crop].contiguous()
    step = max(1, int(16e6 // (shape[1] * shape[2])))
    for z in range(0, shape[0], step):                 # softmax in place, slab by slab
        a = acc[:, z:z + step]
        a.div_(wsum[z:z + step])
        a.copy_(torch.softmax(a, 0))
    return acc


def top_first_order(p):
    """training.top_first as a channel order: [0, vertebra channels by centroid, most superior first], channels
    winning < MIN_VERT_VOX voxels left out."""
    lab = p.argmax(0).flatten()
    counts = torch.bincount(lab, minlength=p.shape[0])
    z = torch.arange(p.shape[1], device=p.device, dtype=torch.float64)[:, None, None].expand(p.shape[1:]).flatten()
    zsum = torch.bincount(lab, weights=z, minlength=p.shape[0])
    del lab, z
    keys = sorted((-float(zsum[k] / counts[k]), k) for k in range(1, p.shape[0]) if counts[k] >= net.MIN_VERT_VOX)
    return [0] + [k for _, k in keys]


def to_native(p, channels, native_shape, full_d):
    """training.to_native on the channels `channels` of p (label i = channels[i]), one channel at a time."""
    best = torch.full(native_shape, -1.0, device=p.device)
    arg = torch.zeros(native_shape, dtype=torch.uint8, device=p.device)
    for i, c in enumerate(channels):
        ch = p[c]
        if full_d > ch.shape[0]:
            fill = torch.full((full_d - ch.shape[0],) + tuple(ch.shape[1:]), 1.0 if c == 0 else 0.0, device=p.device)
            ch = torch.cat([ch, fill], 0)
        u = F.interpolate(ch.flip((0, 1, 2))[None, None], size=native_shape, mode='trilinear',
                          align_corners=False)[0, 0]
        arg.masked_fill_(u > best, i)              # in place: boolean-mask indexing would build int64 indices
        torch.maximum(best, u, out=best)
        del u, ch
    del best
    return arg.cpu().numpy()


@torch.no_grad()
def predict_native(model, binary, ct, native_shape, full_d):
    """{output: labels on the 0.7 mm grid} for one scan version, one model's probabilities at a time."""
    out = {}
    p = sliding(lambda w: model.ts(w)[0], ct, net.AIR)
    out['zero_shot'] = to_native(p, top_first_order(p), native_shape, full_d)
    del p
    p = sliding(lambda w: model(w)[0][0], binary, 0.0)
    out['nnunet'] = to_native(p, top_first_order(p), native_shape, full_d)
    out['nnunet_raw'] = to_native(p, list(range(p.shape[0])), native_shape, full_d)
    del p
    return out


# ----------------------------------------------------------------------------------------------- per scan
def need_gb(scan, cache):
    """Rough peak memory of one scan (GPU memory = system RAM on the GB10): one 27-channel float32 volume at 1.5 mm,
    ~14 bytes per 0.7 mm voxel on the GPU (upsampling) and ~8 on the CPU (ground truth, predictions, scoring)."""
    d = np.load(os.path.join(cache, scan + '.npz'))
    n15, n07 = float(np.prod(d['ct'].shape)), float(np.prod(d['shape']))
    return (net.N_CLASSES * 4 * n15 + 22 * n07) / 2 ** 30 + 4


def wait_for_ram(scan, cache):
    """True when MemAvailable leaves MIN_SPARE_GB after this scan's estimate; waits up to WAIT_MIN minutes."""
    need = need_gb(scan, cache)
    for _ in range(WAIT_MIN * 2):
        if net.free_gb() >= need + MIN_SPARE_GB:
            return True
        print(f'    {scan}: needs ~{need:.0f} GB, {net.free_gb():.0f} GB free: waiting', flush=True)
        time.sleep(30)
    return False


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


def one_scan(model, scan, args, prior, device):
    st = VerseScan(scan, args.cache, args.binary_cache, device)
    gt_nii = nib.load(net.find_volume(os.path.join(args.verse, 'segmentations_nii'), scan))
    levels = np.asanyarray(gt_nii.dataobj)                              # VerSe ids <= 28
    levels = (np.rint(levels) if levels.dtype.kind == 'f' else levels).astype(np.uint8)
    if levels.shape != st.native_shape:
        raise ValueError(f'{scan}: mask {levels.shape}, image {st.native_shape}')
    rows = []
    for j, top in net.scan_versions(st):
        binary, ct = net.version(st, top)
        preds = predict_native(model, binary, ct, st.native_shape, st.shape[0])
        first = 0 if top is None else net.native_first_kept(top, st.shape[0], st.native_shape[0])
        gt, optional = net.native_truth(st, levels, top)
        pairs = net.scan_pairs(st, top)
        for name in net.OUTPUTS:
            pred = preds[name]
            pred[:first] = 0
            rows.append({'study_id': scan, 'cut': j, 'output': name, **net.score(pred, gt, optional, pairs, prior)})
        del preds, gt
    del st, levels
    return rows


def write_summary(csv_path, summary_path, n_fail, args):
    import pandas as pd
    df = pd.read_csv(csv_path)
    df['scan'] = np.where(df['cut'] == 0, 'full', 'cut')
    df['wrong_count'] = (df['n_pred'] != df['n_gt']).astype(int)
    n = df['study_id'].nunique()
    n_cut = len(df[(df['scan'] == 'cut') & (df['output'] == net.OUTPUTS[0])])
    lines = [
        '# VerSe validation: nnU-Net on the binary TotalSegmentator mask (shape only), class-agnostic labels', '',
        f'{n} VerSe scans at 0.7 mm from {args.verse}, checkpoint {args.checkpoint}. Input of nnunet / nnunet_raw = '
        f'binary zero-shot TotalSegmentator mask ({args.verse_binary}); zero_shot = TotalSegmentator on the CT. '
        f'Ground truth is class-agnostic, as in training: 1 = most superior vertebra with at least '
        f'{net.MIN_VERT_VOX} voxels at 1.5 mm, then +1 downwards (centroid order, so T13 / label 28 stays between '
        f'T12 and L1). full = whole scans; cut = the same scans ending halfway between vertebra j and j+1 '
        f'(j = {net.CUT_EVAL[0]}..{net.CUT_EVAL[-1]}), {n_cut} scans. nnunet = renumbered by centroid from the top, '
        f'nnunet_raw = the network\'s own numbering. Failing vertebra = Dice < {net.FAIL_DICE}; matched = best '
        f'one-to-one match (shape only); sliver_dropped = scans scored without a top vertebra that is '
        f'< {net.OPTIONAL_TOP:.0%} visible; size_out = complete neighbour pairs (C3 and lower) whose ordered volumes '
        f'break the size band (size_out_gt: the ground truth itself), of size_pairs. Scans that failed to run: '
        f'{n_fail}.', '']
    for scan in ('full', 'cut'):
        d = df[df['scan'] == scan]
        if d.empty:
            continue
        table = d.groupby('output', sort=False).agg(
            scans=('study_id', 'size'), dice_ordered=('dice_ordered', 'mean'),
            dice_matched=('dice_matched', 'mean'), dice_fg=('dice_fg', 'mean'), top_ok=('top_ok', 'mean'),
            failing=('n_fail', 'sum'), failing_shape=('n_fail_shape', 'sum'), shifted=('n_shifted', 'sum'),
            wrong_count=('wrong_count', 'sum'), sliver_dropped=('top_dropped', 'sum'),
            size_pairs=('size_pairs', 'sum'), size_out=('size_out', 'sum'),
            size_out_gt=('size_out_gt', 'sum')).reindex(net.OUTPUTS)
        lines += [f'## {scan} scans', '', '```', table.round(4).to_string(), '```', '']
        tables = {o: g.set_index(['study_id', 'cut']) for o, g in d.groupby('output')}
        for a, b in (('nnunet', 'zero_shot'), ('nnunet_raw', 'zero_shot'), ('nnunet', 'nnunet_raw')):
            diff = (tables[a]['dice_ordered'] - tables[b]['dice_ordered'].reindex(tables[a].index)).dropna()
            lines.append(f'- {a} vs {b} ({scan}): ordered Dice {diff.mean():+.4f}, '
                         f'better in {(diff > 1e-4).sum()}, worse in {(diff < -1e-4).sum()} of {len(diff)} scans')
        lines.append('')
    if not df.empty:
        full = df[(df['scan'] == 'full') & (df['output'] == 'nnunet')]
        bins = pd.cut(full['n_gt'], [0, 8, 12, 16, 100], labels=['<=8', '9-12', '13-16', '>16'])
        by = full.groupby(bins, observed=True).agg(scans=('study_id', 'size'), dice_ordered=('dice_ordered', 'mean'),
                                                   dice_matched=('dice_matched', 'mean'))
        lines += ['## nnunet on full scans by number of ground-truth vertebrae', '', '```', by.round(4).to_string(),
                  '```', '']
    per_cut = df.pivot_table(index='cut', columns='output', values='dice_ordered', aggfunc='mean')
    per_cut = per_cut.reindex(columns=[o for o in net.OUTPUTS if o in per_cut.columns])
    lines += ['## Ordered Dice per cut (0 = full scan)', '', '```', per_cut.round(4).to_string(), '```', '']
    text = '\n'.join(lines) + '\n'
    with open(summary_path, 'w') as f:
        f.write(text)
    print('\n' + text, flush=True)


# ----------------------------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true',
                     help=f'cluster paths ({CLUSTER_VERSE}); this is also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'Spark paths ({SPARK_VERSE})')
    p.add_argument('--run-name', default=net.RUN, help=f'training run to evaluate (default {net.RUN})')
    p.add_argument('--limit', type=int, default=0, help='only the first N scans (test)')
    args = p.parse_args()
    if args.spark:
        args.verse, args.verse_binary, out, args.ts, where = (SPARK_VERSE, SPARK_VERSE_BINARY, net.SPARK_OUT,
                                                               net.SPARK_TS, 'Spark')
    else:
        args.verse, args.verse_binary, out, args.ts, where = (CLUSTER_VERSE, CLUSTER_VERSE_BINARY, net.CLUSTER_OUT,
                                                               net.CLUSTER_TS, 'cluster')
    args.run_dir = os.path.join(out, args.run_name)
    args.checkpoint = os.path.join(args.run_dir, 'checkpoint_final.pth')
    args.cache = os.path.join(args.run_dir, 'verse_cache_1.5mm')
    args.binary_cache = os.path.join(args.run_dir, 'verse_binary_cache_1.5mm')
    args.shared = [os.path.join(out, s) for s in SHARED_CACHES]
    args.result_dir = os.path.join(HERE, 'verse' if args.run_name == net.RUN else f'verse_{args.run_name}')
    for path in (args.verse, args.verse_binary, args.checkpoint, args.ts,
                 os.path.join(args.run_dir, 'size_prior.csv')):
        if not os.path.exists(path):
            p.error(f'not found: {path} (expected on the {where}; train first, and the VerSe zero-shot predictions '
                    f'come from validation/evaluate/evaluation.py)')
    return args


def main():
    args = parse_args()
    scans = list_scans(args.verse, args.verse_binary)
    if args.limit:
        scans = scans[:args.limit]
    if not scans:
        sys.exit(f'no scans with ground truth and a zero-shot prediction in {args.verse} / {args.verse_binary}')
    os.makedirs(args.result_dir, exist_ok=True)
    csv_path = os.path.join(args.result_dir, CSV_NAME)
    done = finished(csv_path)
    todo = [s for s in scans if s not in done]
    print(f'VerSe {args.verse}: {len(scans)} scans, {len(done)} already scored, {len(todo)} to do', flush=True)
    print(f'checkpoint {args.checkpoint}\nresults {args.result_dir}', flush=True)
    build_cache(cache_scan, todo, args.verse, args.cache, 'CT / label', args.shared)
    build_cache(cache_binary, todo, args.verse_binary, args.binary_cache, 'binary mask')

    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    model = net.BinaryNnUNet(args.ts).to(device)
    model.load_trainable(torch.load(args.checkpoint, map_location=device, weights_only=False)['model'])
    model.eval()
    prior = read_prior(args.run_dir)

    failures = []
    t_all = time.time()
    for i, scan in enumerate(todo, 1):
        t0 = time.time()
        if not wait_for_ram(scan, args.cache):
            failures.append({'study_id': scan, 'error': 'skipped: not enough free RAM'})
            print(f'  [{i}/{len(todo)}] SKIPPED {scan}: not enough free RAM', flush=True)
            continue
        try:
            rows = one_scan(model, scan, args, prior, device)
            append_rows(csv_path, rows)
            full = [r for r in rows if r['output'] == 'nnunet' and r['cut'] == 0][0]
            zs = [r for r in rows if r['output'] == 'zero_shot' and r['cut'] == 0][0]
            cut = [r['dice_ordered'] for r in rows if r['output'] == 'nnunet' and r['cut'] > 0]
            print(f'  [{i}/{len(todo)}] {scan}  nnunet ordered / matched Dice full {full["dice_ordered"]:.3f} / '
                  f'{full["dice_matched"]:.3f} (zero_shot {zs["dice_ordered"]:.3f} / {zs["dice_matched"]:.3f}), cut '
                  f'{np.mean(cut) if cut else float("nan"):.3f}  ({time.time() - t0:.0f} s)', flush=True)
        except Exception as e:  # noqa: BLE001  one scan must not stop the rest
            failures.append({'study_id': scan, 'error': f'{type(e).__name__}: {e}'})
            print(f'  [{i}/{len(todo)}] FAILED {scan}: {type(e).__name__}: {e}', flush=True)
        torch.cuda.empty_cache()
    print(f'done in {(time.time() - t_all) / 60:.0f} min', flush=True)
    if failures:
        append_rows(os.path.join(args.result_dir, FAIL_NAME), failures)
    if os.path.exists(csv_path):
        write_summary(csv_path, os.path.join(args.result_dir, SUMMARY_NAME), len(failures), args)
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
