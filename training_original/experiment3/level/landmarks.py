"""Experiment 3, landmarks: the frozen TotalSegmentator ribs model (Dataset295: 24 ribs, sternum, costal cartilages)
and muscles model (Dataset294: hip bones, skull, clavicles, ...) on every VerSe and RSNA2022 CT. Their label maps at
1.5 mm are what the level model's landmark features are computed from (training.py): rib contact and rib length per
side, distance to the sacrum / hip bones / skull / sternum. The sacrum, C1 and C2 come from the vertebrae model
(Dataset292), whose predictions already exist (VerSe: validation/evaluate/evaluation.py, RSNA:
experiment1/binary/generate_binary.py).

Both models are used as released (frozen, nothing trained). The rib NUMBERS of the ribs model are never a feature:
training.py merges all ribs into one class (per side) and uses the label only to tell touching ribs apart.

Input: the prepared CT (0.7 mm, layout (I, P, L), HU clipped to [-200, 1800] by prepare.py).
Grid: the whole scan at 1.5 mm, shape round(N * 0.7 / 1.5) per axis; voxel i lies at native index
(i + 0.5) * N / n - 0.5 (nnU-Net's resampling = F.interpolate with align_corners False). training.py's cache uses the
same grid, so these volumes need no resampling there.
Inference (as experiment2/components and TotalSegmentator): nnU-Net's resampling (order 3) to 1.5 mm, all axes flipped
(TotalSegmentator's orientation, verified for Dataset292 in experiment2/components; checked here per scan with the
left / right labels: lr_ok in the log), the CT normalisation of each model's plans, 128^3 sliding window (half-window
steps, Gaussian weights, no mirroring: both were trained without), most likely class.
Checkpoints are loaded with torch.load(weights_only=True) and a small numpy allow-list (no pickled code runs).

Outputs (<out> = Data/segmentation/experiment3/landmarks on the Spark)
  <out>/<dataset>/ribs/<scan>.nii.gz      uint8 Dataset295 labels (1-12 left ribs 1-12, 13-24 right ribs, 25 sternum,
                                          26 costal cartilages) on the 1.5 mm grid above
  <out>/<dataset>/muscles/<scan>.nii.gz   uint8 Dataset294 labels (9 / 10 hip left / right, 23 skull, 5 / 6
                                          clavicle left / right, 11 spinal cord, ...)
  <out>/<dataset>/landmarks_log.csv       one row per scan: shapes, seconds, ml of the structures used, lr_ok
Resumable: scans with both outputs are skipped (their log row stays).

    uv run landmarks.py -s                      # VerSe (374 scans) and RSNA2022 (87 studies)
    uv run landmarks.py -s --dataset rsna --limit 2
    uv run landmarks.py -c                      # cluster paths (CLUSTER_* below); no flag = -c
    ./run_landmarks.sh                          # Spark: tmux 'run', memory cap, retries, email
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

# ----------------------------------------------------------------------------------------------- paths
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
CLUSTER_DATA = '/vast/s222440401'       # edit to the cluster layout
MODEL_DIRS = {
    'ribs': 'Dataset295_TotalSegmentator_part5_ribs_1559subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres',
    'muscles': 'Dataset294_TotalSegmentator_part4_muscles_1559subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres',
}
PATHS = {
    'spark': dict(images=dict(verse=f'{SPARK_DATA}/Verse/images_nii', rsna=f'{SPARK_DATA}/segmentation/agg_data/images_nii'),
                  ts=f'{SPARK_DATA}/totalsegmentator_weights', out=f'{SPARK_DATA}/segmentation/experiment3/landmarks'),
    'cluster': dict(images=dict(verse=f'{CLUSTER_DATA}/Verse_validation/images_nii', rsna=f'{CLUSTER_DATA}/agg_data/images_nii'),
                    ts=f'{CLUSTER_DATA}/totalsegmentator_weights', out=f'{CLUSTER_DATA}/segmentation/experiment3/landmarks'),
}
DATASETS = ('verse', 'rsna')

# ----------------------------------------------------------------------------------------------- settings
SRC_SPACING = 0.7                       # mm, prepared grid
SPACING = 1.5                           # mm, TotalSegmentator's grid
PATCH = 128                             # TotalSegmentator's window
WINDOW_BATCH = 2                        # windows per forward pass
WORKERS = 3                             # CPU processes resampling the CTs while the GPU runs ...
MEM_BUDGET_GB = 40                      # ... within this RAM (nnU-Net's order-3 resampling works in float64)
BYTES_PER_VOXEL = 24                    # peak RAM per 0.7 mm voxel of one scan while resampling (upper bound)
MIN_FREE_GB = 24                        # stop when less RAM than this is free (GPU memory = system RAM)
EXIT_LOW_RAM = 75                       # exit code of that stop: run_landmarks.sh runs it again after a pause
# structures reported in the log (ml), label lists per model
QC_LABELS = {'ribs': {'ribs_left': list(range(1, 13)), 'ribs_right': list(range(13, 25)), 'sternum': [25]},
             'muscles': {'hip_left': [9], 'hip_right': [10], 'skull': [23], 'clavicles': [5, 6]}}
LR_PAIRS = {'ribs': (list(range(1, 13)), list(range(13, 25))), 'muscles': ([9, 5, 3], [10, 6, 4])}   # (left, right)
LOG_FIELDS = (['scan', 'native_shape', 'net_shape', 's_resample', 's_gpu']
              + [k for m in QC_LABELS.values() for k in m] + ['lr_ok_ribs', 'lr_ok_muscles'])

_np_core = getattr(np, '_core', None) or np.core
SAFE_GLOBALS = [(_np_core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype, type(np.dtype('float64')),
                type(np.dtype('float32')), type(np.dtype('int64'))]


def find_volume(folder, scan):
    for ext in ('.nii.gz', '.nii'):
        p = os.path.join(folder, scan + ext)
        if os.path.exists(p):
            return p
    return None


def list_scans(folder):
    return sorted(f[:-7] if f.endswith('.nii.gz') else f[:-4] for f in os.listdir(folder)
                  if (f.endswith('.nii.gz') or f.endswith('.nii')) and '.tmp' not in f)


def net_shape(shape):
    return [max(1, int(round(s * SRC_SPACING / SPACING))) for s in shape]


def grid_affine(native_affine, native_shape, shape):
    """Affine of the 1.5 mm grid: voxel i -> native index (i + 0.5) * N / n - 0.5 -> native affine."""
    m = np.eye(4)
    for ax in range(3):
        r = native_shape[ax] / shape[ax]
        m[ax, ax] = r
        m[ax, 3] = 0.5 * r - 0.5
    return native_affine @ m


def free_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2 ** 20
    return float('inf')


# ----------------------------------------------------------------------------------------------- models
def build_ts_unet(n_classes):
    """TotalSegmentator's PlainConvUNet (the 3d_fullres plans of all its parts: 6 stages, 32-320 features)."""
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    return PlainConvUNet(
        input_channels=1, n_stages=6, features_per_stage=[32, 64, 128, 256, 320, 320], conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * 6, strides=[[1, 1, 1]] + [[2, 2, 2]] * 5, n_conv_per_stage=[2] * 6,
        num_classes=n_classes, n_conv_per_stage_decoder=[2] * 5, conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True}, nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace': True},
        deep_supervision=False)


def load_ts(model_dir, device):
    """-> (network, (clip low, clip high, mean, sd) of its CT normalisation, label names)."""
    with open(os.path.join(model_dir, 'plans.json')) as f:
        plans = json.load(f)
    with open(os.path.join(model_dir, 'dataset.json')) as f:
        labels = json.load(f)['labels']
    cfg = plans['configurations']['3d_fullres']
    if list(cfg['patch_size']) != [PATCH] * 3 or list(cfg['spacing']) != [SPACING] * 3:
        raise ValueError(f'{model_dir}: patch {cfg["patch_size"]}, spacing {cfg["spacing"]}')
    ip = plans['foreground_intensity_properties_per_channel']['0']
    net = build_ts_unet(len(labels))
    with torch.serialization.safe_globals(SAFE_GLOBALS):
        sd = torch.load(os.path.join(model_dir, 'fold_0', 'checkpoint_final.pth'), map_location='cpu', weights_only=True)
    net.load_state_dict(sd['network_weights'])
    net.to(device).eval()
    norm = (float(ip['percentile_00_5']), float(ip['percentile_99_5']), float(ip['mean']), float(ip['std']))
    return net, norm, labels


_GAUSS = {}


def gaussian_weights(device):
    if device not in _GAUSS:
        g = np.zeros((PATCH,) * 3)
        g[(PATCH // 2,) * 3] = 1
        g = ndimage.gaussian_filter(g, PATCH / 8, 0, mode='constant', cval=0)
        g = torch.from_numpy(g / g.max()).float().to(device)
        _GAUSS[device] = g.clamp_min(g[g > 0].min())
    return _GAUSS[device]


def window_starts(length):
    if length <= PATCH:
        return [0]
    n = math.ceil((length - PATCH) / (PATCH / 2)) + 1
    return sorted({int(round(v)) for v in np.linspace(0, length - PATCH, n)})


@torch.no_grad()
def sliding_labels(net, x, n_classes, amp):
    """x (D, H, W) normalised, TotalSegmentator's orientation, on the GPU -> uint8 labels (D, H, W) on the GPU.
    Gaussian-weighted softmax averaged over half-overlapping windows (float16 accumulator), padded with air."""
    dev = x.device
    shape = x.shape
    pad = [max(PATCH - s, 0) for s in shape]
    lo = [p // 2 for p in pad]
    xp = F.pad(x, (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]), value=float(x.min()))
    P = xp.shape
    gauss = gaussian_weights(dev)
    acc = torch.zeros((n_classes,) + tuple(P), dtype=torch.float16, device=dev)
    starts = [(z, y, w) for z in window_starts(P[0]) for y in window_starts(P[1]) for w in window_starts(P[2])]
    for i in range(0, len(starts), WINDOW_BATCH):
        batch = starts[i:i + WINDOW_BATCH]
        xs = torch.stack([xp[z:z + PATCH, y:y + PATCH, w:w + PATCH] for z, y, w in batch])[:, None]
        with torch.autocast('cuda', dtype=amp):
            prob = torch.softmax(net(xs).float(), 1)
        for (z, y, w), p in zip(batch, prob):
            acc[:, z:z + PATCH, y:y + PATCH, w:w + PATCH] += (p * gauss).half()
    lab = acc.argmax(0).to(torch.uint8)
    del acc
    return lab[lo[0]:lo[0] + shape[0], lo[1]:lo[1] + shape[1], lo[2]:lo[2] + shape[2]]


# ----------------------------------------------------------------------------------------------- per scan
def resample_ct(job):
    """(dataset, scan, CT path) -> (dataset, scan, CT at 1.5 mm float32 in layout (I, P, L), native shape, native
    affine, seconds). Runs in a worker process."""
    dataset, scan, path = job
    t0 = time.time()
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape
    img = nib.load(path)
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    ct = np.asarray(img.dataobj, dtype=np.float32)
    shape = net_shape(ct.shape)
    ct15 = resample_data_or_seg_to_shape(ct[None], shape, current_spacing=[SRC_SPACING] * 3,
                                         new_spacing=[SPACING] * 3, is_seg=False, order=3, order_z=0,
                                         force_separate_z=False)[0].astype(np.float32)
    return dataset, scan, ct15, np.array(ct.shape), img.affine, time.time() - t0


def lr_ok(lab, left, right):
    """Left structures lie at larger axis-2 indices than right ones (layout I-P-L: axis 2 runs right -> left);
    None when one side is missing."""
    xs = np.arange(lab.shape[2])
    ml, mr = np.isin(lab, left), np.isin(lab, right)
    if ml.sum() < 50 or mr.sum() < 50:
        return None
    return bool((ml.sum((0, 1)) @ xs) / ml.sum() > (mr.sum((0, 1)) @ xs) / mr.sum())


def save_labels(lab, affine, path):
    img = nib.Nifti1Image(lab, affine)
    img.set_data_dtype(np.uint8)
    tmp = path[:-7] + '.tmp.nii.gz'
    nib.save(img, tmp)
    os.replace(tmp, path)


def run_models(models, item, out, device, amp):
    """One resampled scan -> both label maps saved; -> log row."""
    dataset, scan, ct15, native_shape, native_affine, s_resample = item
    t0 = time.time()
    shape = ct15.shape
    aff = grid_affine(native_affine, native_shape, shape)
    x = torch.from_numpy(np.ascontiguousarray(np.flip(ct15, (0, 1, 2)))).to(device)
    row = {'scan': scan, 'native_shape': 'x'.join(map(str, native_shape)), 'net_shape': 'x'.join(map(str, shape)),
           's_resample': round(s_resample, 1)}
    vox_ml = (np.prod(native_shape) * SRC_SPACING ** 3 / np.prod(shape)) / 1000.0
    for name, (net, (c_lo, c_hi, mean, sd), labels) in models.items():
        xn = (x.clamp(c_lo, c_hi) - mean) / sd
        lab = sliding_labels(net, xn, len(labels), amp).flip((0, 1, 2)).cpu().numpy()
        del xn
        save_labels(lab, aff, os.path.join(out, dataset, name, f'{scan}.nii.gz'))
        counts = np.bincount(lab.ravel(), minlength=len(labels))
        for k, ids in QC_LABELS[name].items():
            row[k] = round(float(counts[ids].sum() * vox_ml), 2)
        ok = lr_ok(lab, *LR_PAIRS[name])
        row[f'lr_ok_{name}'] = '' if ok is None else int(ok)
    del x
    torch.cuda.empty_cache()
    row['s_gpu'] = round(time.time() - t0, 1)
    return row


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, restval='')
        if new:
            w.writeheader()
        w.writerow(row)


# ----------------------------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true', help=f'cluster paths ({CLUSTER_DATA}); also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'DGX Spark paths ({SPARK_DATA})')
    p.add_argument('--dataset', choices=DATASETS + ('all',), default='all')
    p.add_argument('--only', nargs='+', default=None, help='these scans only')
    p.add_argument('--limit', type=int, default=0, help='first N scans of each dataset (tests)')
    p.add_argument('--out', default=None, help='output folder instead of the default of -s / -c (tests)')
    args = p.parse_args()
    args.paths = PATHS['spark' if args.spark else 'cluster']
    args.out = args.out or args.paths['out']
    for name, d in MODEL_DIRS.items():
        if not os.path.exists(os.path.join(args.paths['ts'], d, 'fold_0', 'checkpoint_final.pth')):
            p.error(f'TotalSegmentator {name} weights not found in {args.paths["ts"]}/{d}')
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    jobs = []
    for ds in (DATASETS if args.dataset == 'all' else (args.dataset,)):
        folder = args.paths['images'][ds]
        scans = args.only or list_scans(folder)
        if args.limit:
            scans = scans[:args.limit]
        for name in MODEL_DIRS:
            os.makedirs(os.path.join(args.out, ds, name), exist_ok=True)
        for s in scans:
            if all(os.path.exists(os.path.join(args.out, ds, name, f'{s}.nii.gz')) for name in MODEL_DIRS):
                continue
            path = find_volume(folder, s)
            if path is None:
                print(f'{ds} {s}: no CT in {folder}', flush=True)
                continue
            jobs.append((int(np.prod(nib.load(path).shape[:3])) * BYTES_PER_VOXEL / 1e9, (ds, s, path)))
    if not jobs:
        print('every scan has its landmark masks', flush=True)
        return
    models = {name: load_ts(os.path.join(args.paths['ts'], d), device) for name, d in MODEL_DIRS.items()}
    print(f'{len(jobs)} scans; models {", ".join(f"{n} ({len(m[2])} labels)" for n, m in models.items())} -> '
          f'{args.out}', flush=True)
    jobs.sort(key=lambda j: -j[0])                      # largest first, so the budget packs the small ones around them
    t0 = time.time()
    done, bad, running = 0, [], {}
    with ProcessPoolExecutor(WORKERS) as ex:
        while jobs or running:
            i = 0
            while i < len(jobs) and len(running) < WORKERS:
                if not running or sum(g for g, _ in running.values()) + jobs[i][0] <= MEM_BUDGET_GB:
                    gb, job = jobs.pop(i)
                    running[ex.submit(resample_ct, job)] = (gb, job)
                else:
                    i += 1
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                _, job = running.pop(f)
                try:
                    item = f.result()
                    if free_gb() < MIN_FREE_GB:
                        print(f'only {free_gb():.0f} GB RAM free: stopped; run again to resume', flush=True)
                        ex.shutdown(wait=False, cancel_futures=True)
                        sys.exit(EXIT_LOW_RAM)
                    row = run_models(models, item, args.out, device, amp)
                    append_row(os.path.join(args.out, job[0], 'landmarks_log.csv'), row)
                    flags = [k for k in ('lr_ok_ribs', 'lr_ok_muscles') if row.get(k) == 0]
                    if flags:
                        print(f'  {job[1]}: left / right check FAILED ({", ".join(flags)})', flush=True)
                except Exception as e:  # noqa: BLE001 -- one bad scan must not stop the others
                    bad.append((job[1], f'{type(e).__name__}: {e}'))
                    print(f'  {job[0]} {job[1]} failed: {type(e).__name__}: {e}', flush=True)
                done += 1
                if done % 20 == 0 or (not jobs and not running):
                    print(f'  {done} scans ({time.time() - t0:.0f} s)', flush=True)
    print(f'finished: {done - len(bad)} ok, {len(bad)} failed {bad[:5]}', flush=True)
    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
