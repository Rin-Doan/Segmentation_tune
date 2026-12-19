"""Experiment 2, components: TotalSegmentator fine-tuned to split every vertebra of a CT into 3 parts -- body, arch,
spinous process. This is the input ../four_colour needs. four_colour was trained and evaluated on the ground-truth
component mask (prepare/components.py); this model makes that mask from the CT, so the 4-colour separation can run
(and later be trained) on predicted masks.

Data (prepare/components.py output, 0.7 mm, layout (I, P, L): axis 0 runs superior -> inferior)
  input   the CT, whole scan (Data/Verse/images_nii; RSNA: segmentation/agg_data/images_nii; HU clipped to
          [-200, 1800] by prepare.py). No bone mask.
  target  Data/{VerSe,RSNA2022}_components/segmentations_nii: 0 background, 1 body, 2 arch, 3 spinous, 255 ignore
          (C1, C2, sacrum, vertebrae cut by the top / bottom slice, geometry failures, bone that zero-shot
          TotalSegmentator calls vertebra where the ground truth has none). Ignore voxels are left out of the loss and
          of every score: what the model predicts there is free.
  split   ../split.csv (../make_split.py): the official VerSe split, VerSe 2019 + 2020 combined (2026-12-18): VerSe
          train (141 scans: 2019 training 80 + 2020 training 61) for training; VerSe val (120: validation 40 + 80) for
          the quick validation (the same sets as four_colour and the level model). The test sets are not used here
          (test.py): VerSe test (113: test 40 + 73) and RSNA2022 (all 87 studies = external test set).
  cache   <out>/cache_1.5mm/<dataset>__<scan>.npz: the scan cropped to its labelled voxels (parts + ignore) +
          CROP_MARGIN_MM; flipped into TotalSegmentator's orientation (all 3 axes: axis 0 inferior -> superior, as
          experiment1/total_segmentator_finetune; the I-P-L arrays as they are give zero-shot Dice ~0); resampled to
          1.5 mm with nnU-Net's resampling (order 3, TotalSegmentator's plans); normalised as TotalSegmentator (clip
          -96..1514 HU, mean 367.3, sd 320.9). Label of a 1.5 mm voxel = the class with the largest share of it (area
          averaging), 255 when the ignore share is the largest. Up to MAX_LOCATIONS voxels per part are kept to centre
          training windows on.

Network: TotalSegmentator's vertebrae model (Dataset292 = part 2; nnU-Net v2 PlainConvUNet, 6 stages, 32-320 features,
128^3 windows at 1.5 mm, 31 M parameters). All weights are loaded except the output layers: 27 levels -> 4 classes
(background, body, arch, spinous), new 1x1x1 convolutions with nnU-Net's He init. Deep supervision with nnU-Net's
weights (1, 1/2, 1/4, 1/8, 0, normalised). The whole network is trained (--freeze-encoder: the encoder stays as
TotalSegmentator's). Warm-up: the pretrained weights get learning rate 0 in epoch 1, so the new output layers settle
first, then a linear ramp to the schedule's rate by epoch WARMUP_EPOCHS + 1. The output layers follow the schedule from
the start. Optimiser and schedule as nnU-Net: SGD Nesterov 0.99, lr 1e-2 poly 0.9, weight decay 3e-5, gradient clip 12.
BATCH = 2 is TotalSegmentator's plans. Loss = cross-entropy + batch Dice of the parts present in the batch (nnU-Net's
DC_and_CE with an ignore label).

Training windows (128^3): in P_FG of the cases around a voxel of a random part present in the scan (each part equally
likely, so the small spinous processes are seen as often as the bodies; that voxel within +-MAX_SHIFT of the window
centre), otherwise anywhere in the cached crop. Rotation, scaling, left-right mirroring (the parts are left-right
symmetric) and intensity augmentation (as experiment1). Outside the scan: air and background. Beyond a crop face that is
not the edge of the scan the cache has no CT: air there, ignored in the loss (rare with CROP_MARGIN_MM = 160 mm).

Quick validation (every VAL_EVERY epochs, VerSe val only, on the cached crop at 1.5 mm, no tta): Dice per part and
of the bone (any part) on the voxels that are not ignored, averaged over the scans that have the part. The full
evaluation (whole scans, 0.7 mm, test sets) is test.py.
Best model: checkpoint_best.pth = the quick-validated epoch with the highest VerSe val mean part Dice (BEST_METRIC).
VerSe val chose it, so its VerSe val scores are slightly optimistic; the test sets (VerSe test, RSNA) play no part. A
run resumed without a checkpoint_best.pth picks the best of the epochs validated after the resume (the weights of
earlier epochs are gone).

Run (one GPU job at a time on the Spark: GPU memory is system RAM)
  ../../run_all.sh                          # the pipeline's run (components_frozen_encoder_official, --freeze-encoder),
                                            # then four_colour, the level model, their tests and inference/
  ./run_training.sh                         # Spark (-s): tmux 'run', 64 GB cap, retries, wandb, then test.py
  uv run training.py -s --run-name x        # another run folder <out>/x
  uv run training.py -c                     # cluster paths (CLUSTER_* below); no flag = -c
Running the same command again resumes from <out>/<run>/checkpoint_latest.pth (and the same wandb run).
Outputs: <out>/<run>/checkpoint_{latest,best,final}.pth, log.csv, config.json. <out> is this code tree's own data folder
(Data/segmentation/training_original/...), so the runs of training/ (the earlier split) are never resumed or replaced.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from wandb_logger import wandb_finish, wandb_init, wandb_log, wandb_summary

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_CSV = os.path.join(HERE, '..', 'split.csv')
RUN = 'components_official'             # default --run-name (official VerSe split; training/: 'components')

# ----------------------------------------------------------------------------------------------- paths
TS_MODEL = ('Dataset292_TotalSegmentator_part2_vertebrae_1532subj/'
            'nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth')
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
CLUSTER_DATA = '/vast/s222440401'       # edit to the cluster layout
PATHS = {
    'spark': dict(
        verse=dict(image=f'{SPARK_DATA}/Verse/images_nii', comp=f'{SPARK_DATA}/VerSe_components/segmentations_nii',
                   gt=f'{SPARK_DATA}/Verse/segmentations_nii'),
        rsna=dict(image=f'{SPARK_DATA}/segmentation/agg_data/images_nii',
                  comp=f'{SPARK_DATA}/RSNA2022_components/segmentations_nii',
                  gt=f'{SPARK_DATA}/segmentation/agg_data/segmentations_nii'),
        ts=f'{SPARK_DATA}/totalsegmentator_weights/{TS_MODEL}',
        out=f'{SPARK_DATA}/segmentation/training_original/experiment2/components'),
    'cluster': dict(
        verse=dict(image=f'{CLUSTER_DATA}/Verse_validation/images_nii',
                   comp=f'{CLUSTER_DATA}/VerSe_components/segmentations_nii',
                   gt=f'{CLUSTER_DATA}/Verse_validation/segmentations_nii'),
        rsna=dict(image=f'{CLUSTER_DATA}/agg_data/images_nii', comp=f'{CLUSTER_DATA}/RSNA2022_components/segmentations_nii',
                  gt=f'{CLUSTER_DATA}/agg_data/segmentations_nii'),
        ts=f'{CLUSTER_DATA}/totalsegmentator_weights/{TS_MODEL}',
        out=f'{CLUSTER_DATA}/segmentation/training_original/experiment2/components'),
}

# ----------------------------------------------------------------------------------------------- data
SRC_SPACING = 0.7                       # mm, prepare.py / components.py output
SPACING = 1.5                           # mm, TotalSegmentator's grid
PATCH = 128                             # TotalSegmentator's window (voxels per axis)
PART_NAMES = ('body', 'arch', 'spinous')
N_CLASSES = 4                           # 0 background, 1 body, 2 arch, 3 spinous (components.py labels)
IGNORE = 255
CT_CLIP = (-96.0, 1514.0)               # TotalSegmentator's CT normalisation (plans of Dataset292)
CT_MEAN, CT_STD = 367.32929817099546, 320.8587389393513
AIR = (CT_CLIP[0] - CT_MEAN) / CT_STD   # normalised value outside the scan
CROP_MARGIN_MM = 160.0                  # cache crop around the labelled voxels
MAX_LOCATIONS = 20000                   # voxels per part kept in the cache to centre windows on
WORKERS = 4                             # processes building the cache ...
MEM_BUDGET_GB = 48                      # ... within this RAM (nnU-Net's order-3 resampling works in float64)
BYTES_PER_VOXEL = 24                    # peak RAM per 0.7 mm voxel of one scan while caching (upper bound)

# ----------------------------------------------------------------------------------------------- training
EPOCHS = 100
ITERS_PER_EPOCH = 250
BATCH = 2                               # TotalSegmentator's plans
LR = 1e-2                               # SGD, Nesterov, poly decay (nnU-Net)
WARMUP_EPOCHS = 5                       # pretrained weights: lr 0 in epoch 1, linear ramp to the schedule by epoch 6
MOMENTUM = 0.99
WEIGHT_DECAY = 3e-5
GRAD_CLIP = 12.0
P_FG = 0.67                             # windows centred near a part voxel (else anywhere in the crop)
MAX_SHIFT = 40                          # voxels: that part voxel within +-MAX_SHIFT of the window centre
P_ROTATE, MAX_ROTATE_DEG = 0.3, 20.0
P_SCALE, SCALE_RANGE = 0.3, (0.8, 1.25)
P_MIRROR = 0.5                          # left-right
VAL_EVERY = 10                          # epochs
BEST_METRIC = 'val_verse_dice_mean'     # checkpoint_best.pth: highest VerSe val mean part Dice (quick validation)
MIN_FREE_GB = 12                        # stop (checkpoint saved) when less RAM than this is free
EXIT_LOW_RAM = 75                       # exit code of that stop: run_training.sh runs it again after a pause
SEED = 0


def amp():
    """Mixed precision: bfloat16 on GPUs that have it (Ampere and newer, the GB10), else float16 + loss scaling."""
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def find_volume(folder, scan):
    for ext in ('.nii.gz', '.nii'):
        p = os.path.join(folder, scan + ext)
        if os.path.exists(p):
            return p
    return None


def list_scans(folder):
    return sorted(f[:-7] if f.endswith('.nii.gz') else f[:-4] for f in os.listdir(folder)
                  if (f.endswith('.nii.gz') or f.endswith('.nii')) and '.tmp' not in f)


def read_split():
    with open(SPLIT_CSV) as f:
        rows = list(csv.DictReader(f))
    return {s: [r['scan'] for r in rows if r['split'] == s] for s in ('train', 'val', 'test')}


def cache_path(cache, dataset, scan):
    return os.path.join(cache, f'{dataset}__{scan}.npz')


def save_npz(out, **arrays):
    tmp = f'{out[:-4]}.tmp.{os.getpid()}.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, out)


# ----------------------------------------------------------------------------------------------- resampling
def net_shape(shape):
    """Shape at SPACING of a SRC_SPACING volume (the CT and the labels use the same grid)."""
    return [max(1, int(round(s * SRC_SPACING / SPACING))) for s in shape]


def ct_to_net(ct):
    """CT (D, H, W) in HU at SRC_SPACING, layout (I, P, L) -> float32 at SPACING in TotalSegmentator's orientation (all
    axes flipped), nnU-Net's resampling (order 3), normalised as TotalSegmentator."""
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape
    ct = np.asarray(ct, dtype=np.float32)
    shape = net_shape(ct.shape)
    # resampled first, flipped after (the resampling maps voxel centres and pads by the edge value, so it is
    # mirror-symmetric: same result as flipping first, without a full-size copy of the 0.7 mm CT)
    ct = resample_data_or_seg_to_shape(ct[None], shape, current_spacing=[SRC_SPACING] * 3,
                                       new_spacing=[SPACING] * 3, is_seg=False, order=3, order_z=0,
                                       force_separate_z=False)[0]
    ct = np.ascontiguousarray(np.flip(ct, (0, 1, 2)))
    return ((np.clip(ct, *CT_CLIP) - CT_MEAN) / CT_STD).astype(np.float32)


def labels_to_net(comp):
    """Component mask (D, H, W) uint8 at SRC_SPACING, layout (I, P, L) -> uint8 at SPACING in TotalSegmentator's
    orientation: the class with the largest share of each voxel (area averaging); IGNORE when ignore has it."""
    shape = net_shape(comp.shape)
    out = np.zeros(shape, np.uint8)
    best = None
    for c in (0, 1, 2, 3, IGNORE):
        m = torch.from_numpy(np.ascontiguousarray(comp == c, dtype=np.float32))[None, None]
        f = F.interpolate(m, size=shape, mode='area')[0, 0].numpy()
        del m
        if best is None:
            best = f
            continue
        upd = f > best
        out[upd] = c
        best = np.maximum(best, f)
    return np.ascontiguousarray(np.flip(out, (0, 1, 2)))     # area bins are mirror-symmetric: flipped after


def labelled_box(comp, margin_vox):
    """Bounding box (lo, hi) at SRC_SPACING of the labelled voxels (> 0) + margin; the whole scan when nothing is."""
    idx = [np.nonzero(comp.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    if any(len(i) == 0 for i in idx):
        return np.zeros(3, int), np.array(comp.shape)
    lo = np.array([max(0, i[0] - margin_vox) for i in idx])
    hi = np.array([min(s, i[-1] + 1 + margin_vox) for i, s in zip(idx, comp.shape)])
    return lo, hi


def load_comp(dataset, scan, paths):
    """(component image, component mask uint8) at SRC_SPACING."""
    cp = find_volume(paths[dataset]['comp'], scan)
    if cp is None:
        raise FileNotFoundError(f'{dataset} {scan}: no component mask in {paths[dataset]["comp"]}')
    img = nib.load(cp)
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    return img, np.asarray(img.dataobj).astype(np.uint8)


def ct_image(dataset, scan, paths, shape):
    ip = find_volume(paths[dataset]['image'], scan)
    if ip is None:
        raise FileNotFoundError(f'{dataset} {scan}: no CT in {paths[dataset]["image"]}')
    img = nib.load(ip)
    if tuple(img.shape[:3]) != tuple(shape):
        raise ValueError(f'{scan}: CT {img.shape} vs component mask {tuple(shape)}')
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: CT spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    return img


def cache_scan(job):
    """One scan -> <cache>/<dataset>__<scan>.npz (see the module docstring)."""
    dataset, scan, paths, cache = job
    out = cache_path(cache, dataset, scan)
    if os.path.exists(out):
        return scan, 'cached'
    torch.set_num_threads(2)
    _, comp = load_comp(dataset, scan, paths)
    img = ct_image(dataset, scan, paths, comp.shape)
    full_shape = np.array(comp.shape)
    lo, hi = labelled_box(comp > 0, int(math.ceil(CROP_MARGIN_MM / SRC_SPACING)))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    comp = comp[sl]
    ct = np.asarray(img.dataobj[sl], dtype=np.float32)
    x = ct_to_net(ct)
    del ct
    lab = labels_to_net(comp)
    del comp
    if x.shape != lab.shape:
        raise ValueError(f'{scan}: CT {x.shape} vs labels {lab.shape} at {SPACING} mm')
    # crop faces that are the scan's own edges, in the flipped (network) orientation: low side = I-P-L high side
    edge_lo = hi == full_shape
    edge_hi = lo == 0
    rng = np.random.default_rng(0)
    locs = {}
    for c in (1, 2, 3):
        idx = np.argwhere(lab == c)
        if len(idx) > MAX_LOCATIONS:
            idx = idx[rng.choice(len(idx), MAX_LOCATIONS, replace=False)]
        locs[f'loc{c}'] = idx.astype(np.int16)
    save_npz(out, ct=x.astype(np.float16), lab=lab, lo=lo, hi=hi, full_shape=full_shape, edge_lo=edge_lo,
             edge_hi=edge_hi, **locs)
    return scan, 'built'


def build_cache(jobs, what):
    """Cache the scans not cached yet, in parallel within MEM_BUDGET_GB (largest first)."""
    todo = [j for j in jobs if not os.path.exists(cache_path(j[3], j[0], j[1]))]
    if not todo:
        return
    pending = []
    for j in todo:
        p = find_volume(j[2][j[0]]['comp'], j[1])
        pending.append(((int(np.prod(nib.load(p).shape[:3])) if p else 0) * BYTES_PER_VOXEL / 1e9, j))
    pending.sort(key=lambda e: -e[0])
    print(f'building the {SPACING} mm cache for {len(todo)} {what} scans ({WORKERS} processes, {MEM_BUDGET_GB} GB)',
          flush=True)
    t0 = time.time()
    bad, running, n_done = [], {}, 0
    with ProcessPoolExecutor(WORKERS) as ex:
        while pending or running:
            i = 0
            while i < len(pending) and len(running) < WORKERS:
                if not running or sum(g for g, _ in running.values()) + pending[i][0] <= MEM_BUDGET_GB:
                    gb, j = pending.pop(i)
                    running[ex.submit(cache_scan, j)] = (gb, j[1])
                else:
                    i += 1
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                _, name = running.pop(f)
                try:
                    scan, status = f.result()
                except Exception as e:  # noqa: BLE001 -- one bad scan must not stop the others
                    scan, status = name, f'{type(e).__name__}: {e}'
                if status not in ('built', 'cached'):
                    bad.append((scan, status))
                n_done += 1
                if n_done % 25 == 0 or n_done == len(todo):
                    print(f'  {n_done}/{len(todo)} ({time.time() - t0:.0f} s)', flush=True)
    if bad:
        print(f'  not cached: {bad}', flush=True)


class Scan:
    """One cached scan on the GPU (network orientation, SPACING)."""

    def __init__(self, dataset, scan, cache, device):
        d = np.load(cache_path(cache, dataset, scan))
        self.dataset, self.name = dataset, scan
        self.ct = torch.from_numpy(d['ct']).to(device)                   # (D, H, W) float16, normalised
        self.lab = torch.from_numpy(d['lab']).to(device)                 # (D, H, W) uint8, 0..3 / IGNORE
        self.shape = tuple(self.ct.shape)
        self.edge_lo, self.edge_hi = d['edge_lo'].astype(bool), d['edge_hi'].astype(bool)
        self.loc = {c: d[f'loc{c}'] for c in (1, 2, 3) if len(d[f'loc{c}'])}


# ----------------------------------------------------------------------------------------------- windows
def augmentation(rng):
    a = np.eye(3)
    if rng.random() < P_ROTATE:
        x, y, z = np.deg2rad(rng.uniform(-MAX_ROTATE_DEG, MAX_ROTATE_DEG, 3))
        rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
        a = rx @ ry @ rz
    if rng.random() < P_SCALE:
        a = a * rng.uniform(*SCALE_RANGE)
    return a, rng.random() < P_MIRROR


def intensity_aug(x, rng):
    if rng.random() < 0.1:
        x = x + torch.randn_like(x) * math.sqrt(rng.uniform(0, 0.1))
    if rng.random() < 0.15:
        x = x * rng.uniform(0.75, 1.25)
    if rng.random() < 0.15:
        lo, hi, m = x.min(), x.max(), x.mean()
        x = ((x - m) * rng.uniform(0.75, 1.25) + m).clamp(lo, hi)
    if rng.random() < 0.3:
        lo, hi = x.min(), x.max()
        r = (hi - lo).clamp_min(1e-6)
        x = ((x - lo) / r).pow(rng.uniform(0.7, 1.5)) * r + lo
    return x


_GRID = {}


def patch_grid(device):
    if device not in _GRID:
        u = torch.arange(PATCH, dtype=torch.float32, device=device) - (PATCH - 1) / 2
        _GRID[device] = torch.stack(torch.meshgrid(u, u, u, indexing='ij')).reshape(3, -1)
    return _GRID[device]


def warp(st, centre, a, mirror):
    """PATCH^3 window (CT float32, labels long) around `centre` (scan voxels), rotated / scaled by a. Only the block of
    the scan the window touches is read. Outside the scan: air; labels background beyond the scan's own edges, IGNORE
    beyond crop faces that are not (no CT cached there)."""
    dev = st.ct.device
    src = torch.tensor(centre, dtype=torch.float32, device=dev)[:, None] + \
        torch.tensor(a, dtype=torch.float32, device=dev) @ patch_grid(dev)          # (3, PATCH^3) scan coordinates
    smin, smax = src.min(1).values.tolist(), src.max(1).values.tolist()
    lo = [min(max(0, math.floor(m)), s - 2) for m, s in zip(smin, st.shape)]
    hi = [max(min(s, math.floor(m) + 2), l + 2) for m, s, l in zip(smax, st.shape, lo)]
    box = tuple(slice(l, h) for l, h in zip(lo, hi))
    bshape = torch.tensor([h - l for l, h in zip(lo, hi)], dtype=torch.float32, device=dev)
    rel = src - torch.tensor(lo, dtype=torch.float32, device=dev)[:, None]
    coords = (2 * rel / (bshape[:, None] - 1) - 1).flip(0).T.reshape(1, PATCH, PATCH, PATCH, 3)
    ct = F.grid_sample((st.ct[box].float() - AIR)[None, None], coords, mode='bilinear', padding_mode='zeros',
                       align_corners=True)[0, 0] + AIR
    lab = F.grid_sample(st.lab[box].float()[None, None], coords, mode='nearest', padding_mode='zeros',
                        align_corners=True)[0, 0].long()
    outside = torch.zeros(src.shape[1], dtype=torch.bool, device=dev)
    for ax in range(3):
        if not st.edge_lo[ax]:
            outside |= src[ax] < -0.5
        if not st.edge_hi[ax]:
            outside |= src[ax] > st.shape[ax] - 0.5
    lab = lab.masked_fill(outside.reshape(PATCH, PATCH, PATCH), IGNORE)
    if mirror:
        ct, lab = ct.flip(2), lab.flip(2)
    return ct, lab


def sample_item(st, rng):
    """(CT window (PATCH^3) float32, labels (PATCH^3) long with IGNORE) of one random training window."""
    if st.loc and rng.random() < P_FG:
        parts = sorted(st.loc)
        v = st.loc[parts[int(rng.integers(len(parts)))]]
        centre = v[int(rng.integers(len(v)))].astype(np.float64) + rng.uniform(-MAX_SHIFT, MAX_SHIFT, 3)
    else:
        centre = rng.uniform(0, 1, 3) * (np.array(st.shape, np.float64) - 1)
    a, mirror = augmentation(rng)
    ct, lab = warp(st, centre, a, mirror)
    return intensity_aug(ct, rng), lab


# ----------------------------------------------------------------------------------------------- network
def build_net(ts_checkpoint=None, deep_supervision=True):
    """TotalSegmentator's PlainConvUNet (plans of Dataset292) with N_CLASSES outputs. ts_checkpoint: load its weights,
    all but the output layers (seg_layers: 27 levels there, N_CLASSES here), which keep nnU-Net's He init."""
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    from dynamic_network_architectures.initialization.weight_init import InitWeights_He
    net = PlainConvUNet(
        input_channels=1, n_stages=6, features_per_stage=[32, 64, 128, 256, 320, 320], conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * 6, strides=[[1, 1, 1]] + [[2, 2, 2]] * 5, n_conv_per_stage=[2] * 6,
        num_classes=N_CLASSES, n_conv_per_stage_decoder=[2] * 5, conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True}, nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace': True},
        deep_supervision=deep_supervision)
    net.apply(InitWeights_He(1e-2))
    if ts_checkpoint:
        sd = torch.load(ts_checkpoint, map_location='cpu', weights_only=False)['network_weights']
        sd = {k: v for k, v in sd.items() if '.seg_layers.' not in k}
        missing, unexpected = net.load_state_dict(sd, strict=False)
        bad = [k for k in missing if '.seg_layers.' not in k] + list(unexpected)
        if bad:
            raise RuntimeError(f'TotalSegmentator weights do not match the network: {bad[:5]}')
    return net


def is_head(name):
    return '.seg_layers.' in name


def ds_weights(n):
    w = np.array([1 / 2 ** i for i in range(n)])
    w[-1] = 0
    return w / w.sum()


# ----------------------------------------------------------------------------------------------- loss
def dc_ce(logits, target):
    """Cross-entropy + batch Dice of the parts present (nnU-Net's DC_and_CE, batch_dice, ignore label).
    logits (B, C, ...), target (B, ...) long with IGNORE -> (loss, hard Dice of the present parts (float) or nan)."""
    logits = logits.float()
    valid = target != IGNORE
    t = target.masked_fill(~valid, 0)
    ce = (F.cross_entropy(logits, t, reduction='none') * valid).sum() / valid.sum().clamp_min(1)
    p = torch.softmax(logits, 1) * valid[:, None]
    oh = F.one_hot(t, N_CLASSES).movedim(-1, 1).float() * valid[:, None]
    dims = (0,) + tuple(range(2, logits.dim()))
    inter, sp, so = (p * oh).sum(dims)[1:], p.sum(dims)[1:], oh.sum(dims)[1:]
    present = so > 0
    if bool(present.any()):
        dice = (2 * inter + 1e-5) / (sp + so + 1e-5)
        loss_d = 1 - dice[present].mean()
    else:
        loss_d = torch.zeros((), device=logits.device)
    with torch.no_grad():
        hard = F.one_hot(logits.argmax(1), N_CLASSES).movedim(-1, 1).float() * valid[:, None]
        hd = 2 * (hard * oh).sum(dims)[1:] / (hard.sum(dims)[1:] + so).clamp_min(1)
        hd = float(hd[present].mean()) if bool(present.any()) else float('nan')
    return ce + loss_d, hd


def train_step(model, x, target):
    with torch.autocast('cuda', dtype=amp()):
        outs = model(x)
    w = ds_weights(len(outs))
    loss, stats = 0.0, {}
    for k, (o, wk) in enumerate(zip(outs, w)):
        if wk == 0:
            continue
        t = target if k == 0 else F.interpolate(target[:, None].float(), size=o.shape[2:], mode='nearest')[:, 0].long()
        lk, hd = dc_ce(o, t)
        loss = loss + float(wk) * lk
        if k == 0:
            stats = {'loss_full': lk.item(), 'dice': hd}
    return loss, stats


# ----------------------------------------------------------------------------------------------- prediction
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
def sliding_probs(model, ct, tta=True):
    """ct (D, H, W) normalised, network orientation, on the GPU -> class probabilities (N_CLASSES, D, H, W): sliding
    window (nnU-Net: half-window steps, Gaussian weights), padded with air to >= PATCH; tta: + the left-right mirror."""
    was_training = model.training
    model.eval()
    model.decoder.deep_supervision = False
    dev = ct.device
    shape = ct.shape
    pad = [max(PATCH - s, 0) for s in shape]
    lo = [p // 2 for p in pad]
    ctp = F.pad(ct.float(), (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]), value=AIR)
    P = ctp.shape
    gauss = gaussian_weights(dev)
    acc = torch.zeros((N_CLASSES,) + tuple(P), device=dev)
    wsum = torch.zeros(P, device=dev)
    for z in window_starts(P[0]):
        for y in window_starts(P[1]):
            for x in window_starts(P[2]):
                sl = (slice(z, z + PATCH), slice(y, y + PATCH), slice(x, x + PATCH))
                w = ctp[sl][None, None]
                with torch.autocast('cuda', dtype=amp()):
                    p = torch.softmax(model(w)[0].float(), 0)
                    if tta:
                        p = (p + torch.softmax(model(w.flip(4))[0].float(), 0).flip(3)) / 2
                acc[(slice(None),) + sl] += p * gauss
                wsum[sl] += gauss
    acc /= wsum
    model.decoder.deep_supervision = True
    model.train(was_training)
    return acc[(slice(None),) + tuple(slice(lo[d], lo[d] + shape[d]) for d in range(3))]


def confusion(pred, lab):
    """(N_CLASSES, N_CLASSES) voxel counts, rows = ground truth, columns = prediction; IGNORE voxels left out."""
    valid = lab != IGNORE
    if isinstance(lab, torch.Tensor):
        k = lab[valid].long() * N_CLASSES + pred[valid].long()
        return torch.bincount(k, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES).cpu().numpy()
    k = lab[valid].astype(np.int64) * N_CLASSES + pred[valid].astype(np.int64)
    return np.bincount(k, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def confusion_scores(cm):
    """Dice per part (nan when the part is in neither), bone Dice (any part vs any part), part accuracy on the
    ground-truth bone (share of its voxels given the right part)."""
    cm = np.asarray(cm, np.float64)
    out = {}
    for c, name in enumerate(PART_NAMES, 1):
        den = cm[c].sum() + cm[:, c].sum()
        out[f'dice_{name}'] = 2 * cm[c, c] / den if den > 0 else float('nan')
    tp = cm[1:, 1:].sum()
    den = cm[1:].sum() + cm[:, 1:].sum()
    out['dice_bone'] = 2 * tp / den if den > 0 else float('nan')
    gb = cm[1:].sum()
    out['part_accuracy'] = np.trace(cm[1:, 1:]) / gb if gb > 0 else float('nan')
    present = [out[f'dice_{n}'] for c, n in enumerate(PART_NAMES, 1) if cm[c].sum() > 0]
    out['dice_mean'] = float(np.mean(present)) if present else float('nan')
    return out


VAL_METRICS = ['dice_body', 'dice_arch', 'dice_spinous', 'dice_mean', 'dice_bone', 'part_accuracy']


@torch.no_grad()
def quick_val(model, scans, tag):
    """Scores of every scan's cached crop at SPACING (no tta), averaged over the scans (a part's Dice over the scans
    that have the part)."""
    rows = []
    for st in scans:
        pred = sliding_probs(model, st.ct, tta=False).argmax(0)
        cm = confusion(pred, st.lab)
        s = confusion_scores(cm)
        for c, n in enumerate(PART_NAMES, 1):
            if cm[c].sum() == 0:
                s[f'dice_{n}'] = float('nan')
        rows.append(s)
    if not rows:
        return {}
    return {f'val_{tag}_{k}': float(np.nanmean([r[k] for r in rows])) for k in VAL_METRICS}


VAL_KEYS = [f'val_{t}_{k}' for t in ('verse',) for k in VAL_METRICS]


# ----------------------------------------------------------------------------------------------- main
def free_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2 ** 20
    return float('inf')


TRAIN_STATS = ('loss', 'loss_full', 'dice')


def append_log(path, row):
    """Add one epoch to log.csv. A log begun by an earlier version of this script keeps its columns (empty where
    this version writes nothing, e.g. the RSNA quick validation that is no longer run); new columns are added."""
    old = []
    if os.path.exists(path):
        with open(path) as f:
            old = next(csv.reader(f), [])
    if old and set(row) <= set(old):
        with open(path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=old, restval='').writerow(row)
        return
    rows = []
    if old:
        with open(path) as f:
            rows = list(csv.DictReader(f))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=old + [k for k in row if k not in old], restval='')
        w.writeheader()
        w.writerows(rows + [row])


def train(model, train_set, val_sets, run_dir, device, epochs, iters):
    heads = [p for n, p in model.named_parameters() if p.requires_grad and is_head(n)]
    body = [p for n, p in model.named_parameters() if p.requires_grad and not is_head(n)]
    opt = torch.optim.SGD([{'params': body, 'name': 'pretrained'}, {'params': heads, 'name': 'heads'}], lr=LR,
                          momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)
    params = body + heads
    scaler = torch.amp.GradScaler('cuda', enabled=amp() == torch.float16)
    ck_path = os.path.join(run_dir, 'checkpoint_latest.pth')
    best_path = os.path.join(run_dir, 'checkpoint_best.pth')
    log_path = os.path.join(run_dir, 'log.csv')
    epoch = 0
    best, best_epoch = -math.inf, 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        epoch = ck['epoch']
        print(f'resumed from {ck_path} (epoch {epoch})', flush=True)
        if os.path.exists(log_path):
            with open(log_path) as f:
                rows = list(csv.reader(f))
            with open(log_path, 'w', newline='') as f:
                csv.writer(f).writerows(rows[:1] + [r for r in rows[1:] if int(r[0]) <= epoch])
        if os.path.exists(best_path):
            b = torch.load(best_path, map_location='cpu', weights_only=False)
            if b['epoch'] <= epoch:
                best, best_epoch = b['score'], b['epoch']
                print(f'best so far: epoch {best_epoch}, {BEST_METRIC} {best:.4f}', flush=True)
    else:                                   # a fresh run: nothing of an earlier run in this folder counts
        for path in (log_path, best_path):
            if os.path.exists(path):
                os.remove(path)
    rng = np.random.default_rng(SEED + epoch)
    torch.manual_seed(SEED + epoch)
    model.train()
    print(f'trainable parameters {sum(p.numel() for p in params) / 1e6:.1f} M (of {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M), '
          f'{epochs} epochs x {iters} iterations x {BATCH} windows {PATCH}^3 at {SPACING} mm, warm-up '
          f'{WARMUP_EPOCHS} epochs', flush=True)
    while epoch < epochs:
        t0 = time.time()
        lr = LR * (1 - epoch / epochs) ** 0.9
        lr_body = lr * min(1.0, epoch / WARMUP_EPOCHS) if WARMUP_EPOCHS > 0 else lr
        for g in opt.param_groups:
            g['lr'] = lr_body if g['name'] == 'pretrained' else lr
        sums, counts = defaultdict(float), defaultdict(int)
        for it in range(iters):
            items = [sample_item(train_set[int(rng.integers(len(train_set)))], rng) for _ in range(BATCH)]
            x = torch.stack([i[0] for i in items])[:, None]
            y = torch.stack([i[1] for i in items])
            loss, stats = train_step(model, x, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            for k, v in [('loss', loss.item())] + list(stats.items()):
                if not math.isnan(v):
                    sums[k] += v
                    counts[k] += 1
            if it % 25 == 0 and free_gb() < MIN_FREE_GB:
                print(f'only {free_gb():.0f} GB RAM free: stopped in epoch {epoch + 1} (last checkpoint = end of epoch '
                      f'{epoch}); run the same command again to resume', flush=True)
                sys.exit(EXIT_LOW_RAM)
        epoch += 1
        row = {'epoch': epoch, 'lr': lr, 'lr_pretrained': lr_body}
        row.update({k: sums[k] / counts[k] if counts[k] else np.nan for k in TRAIN_STATS})
        row.update(seconds=time.time() - t0, **{k: np.nan for k in VAL_KEYS})
        if epoch % VAL_EVERY == 0 or epoch == epochs:
            for tag, scans in val_sets.items():
                row.update(quick_val(model, scans, tag))
        append_log(log_path, row)
        msg = f'epoch {epoch}/{epochs}  loss {row["loss"]:.4f}  train part Dice {row["dice"]:.3f}'
        for tag in val_sets:
            if not math.isnan(row.get(f'val_{tag}_dice_mean', np.nan)):
                msg += (f'  | {tag}: Dice body {row[f"val_{tag}_dice_body"]:.3f} arch {row[f"val_{tag}_dice_arch"]:.3f} '
                        f'spinous {row[f"val_{tag}_dice_spinous"]:.3f} bone {row[f"val_{tag}_dice_bone"]:.3f}')
        score = row.get(BEST_METRIC, np.nan)
        if not math.isnan(score) and score > best:
            best, best_epoch = score, epoch
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'score': score, 'metric': BEST_METRIC},
                       best_path + '.tmp')
            os.replace(best_path + '.tmp', best_path)
            msg += f'  * new best ({BEST_METRIC} {score:.4f})'
        print(msg + f'  {row["seconds"]:.0f} s', flush=True)
        wandb_log({'epoch': epoch, 'lr': lr, 'lr_pretrained': lr_body, 'seconds': row['seconds'],
                   **{f'train_{k}': row[k] for k in TRAIN_STATS}, **{k: row[k] for k in VAL_KEYS}})
        state = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch}
        torch.save(state, ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)
    final = os.path.join(run_dir, 'checkpoint_final.pth')
    torch.save({'model': model.state_dict(), 'epoch': epoch}, final)
    if best_epoch:
        print(f'best model: epoch {best_epoch} ({BEST_METRIC} {best:.4f}) -> {best_path}', flush=True)
    with open(log_path) as f:
        last = [r for r in csv.DictReader(f)][-1]
    out = {k: float(last[k]) for k in VAL_KEYS if last.get(k) not in (None, '', 'nan')}
    if best_epoch:
        out.update(best_epoch=best_epoch, best_score=best)
    return out


def run_config(args, n_train, n_val):
    keys = ['EPOCHS', 'ITERS_PER_EPOCH', 'BATCH', 'LR', 'WARMUP_EPOCHS', 'MOMENTUM', 'WEIGHT_DECAY', 'GRAD_CLIP',
            'P_FG', 'MAX_SHIFT', 'P_ROTATE', 'MAX_ROTATE_DEG', 'P_SCALE', 'SCALE_RANGE', 'P_MIRROR', 'SPACING', 'PATCH',
            'CROP_MARGIN_MM', 'SEED']
    g = globals()
    cfg = {k.lower(): g[k] for k in keys}
    cfg.update(epochs=args.epochs, iters_per_epoch=args.iters, input='CT (whole scan)',
               labels='0 background, 1 body, 2 arch, 3 spinous, 255 ignore', init=TS_MODEL.split('/')[0],
               freeze_encoder=args.freeze_encoder, machine='spark' if args.spark else 'cluster',
               n_train=n_train, n_val=n_val)
    return cfg


def add_location_args(p):
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true', help=f'cluster paths ({CLUSTER_DATA}); also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'DGX Spark paths ({SPARK_DATA})')
    p.add_argument('--run-name', default=RUN, help=f'run folder <out>/<run-name> and wandb name (default {RUN})')
    p.add_argument('--out', default=None, help='output folder instead of the default of -s / -c (tests)')


def resolve_paths(p, args, need_ts=False):
    if not args.run_name or os.sep in args.run_name or args.run_name.startswith('.'):
        p.error(f'--run-name must be a plain folder name, not {args.run_name!r}')
    args.paths = PATHS['spark' if args.spark else 'cluster']
    args.out = args.out or args.paths['out']
    for ds in ('verse', 'rsna'):
        for k in ('image', 'comp', 'gt'):
            if not os.path.isdir(args.paths[ds][k]):
                p.error(f'not found: {args.paths[ds][k]} (use -s for the Spark or -c for the cluster)')
    if need_ts and not os.path.exists(args.paths['ts']):
        p.error(f'TotalSegmentator weights not found: {args.paths["ts"]}')
    args.cache = os.path.join(args.out, 'cache_1.5mm')
    args.run_dir = os.path.join(args.out, args.run_name)
    return args


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_location_args(p)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--iters', type=int, default=ITERS_PER_EPOCH, help='iterations per epoch')
    p.add_argument('--freeze-encoder', action='store_true', help="keep TotalSegmentator's encoder as it is")
    p.add_argument('--limit', type=int, default=0, help='use only the first N scans of each set (tests)')
    args = p.parse_args()
    return resolve_paths(p, args, need_ts=True)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    split = read_split()
    sets = {'train': split['train'], 'verse': split['val']}     # the test sets (VerSe test, RSNA) are not loaded
    if args.limit:
        sets = {k: v[:args.limit] for k, v in sets.items()}
    build_cache([('verse', s, args.paths, args.cache) for s in sets['train'] + sets['verse']], 'VerSe')

    def load(ds, names):
        return [Scan(ds, s, args.cache, device) for s in names if os.path.exists(cache_path(args.cache, ds, s))]

    train_set = load('verse', sets['train'])
    val_sets = {'verse': load('verse', sets['verse'])}
    print(f'{len(train_set)} train / {len(val_sets["verse"])} VerSe val scans, out {args.run_dir}', flush=True)
    cfg = run_config(args, len(train_set), len(val_sets['verse']))
    final = os.path.join(args.run_dir, 'checkpoint_final.pth')
    if os.path.exists(final):
        print(f'training finished earlier ({final}); test.py evaluates it', flush=True)
        return
    with open(os.path.join(args.run_dir, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=1, default=str)
    model = build_net(args.paths['ts']).to(device)
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    fresh = not os.path.exists(os.path.join(args.run_dir, 'checkpoint_latest.pth'))
    wandb_init(cfg, args.run_name, args.run_dir, fresh=fresh)
    summary = train(model, train_set, val_sets, args.run_dir, device, args.epochs, args.iters)
    wandb_summary(summary)
    wandb_finish()


if __name__ == '__main__':
    main()
