"""Experiment 2, 4-colour vertebra separation: an nnU-Net v2 network that takes the body / arch / spinous component
mask (no CT) and gives every vertebra one of 4 colours that repeat down the spine. Same-colour pieces are then
separate vertebrae (class-agnostic instances, numbered top to bottom); the level names are not predicted.

Why colours and not "channel k = k-th vertebra from the top"
  The rank label needs the whole scan to count from the top (experiment1 binary never predicted more than 11
  vertebrae and counted from the visible top of cut scans), and it is undefined inside a training window. A colour
  only has to differ from the vertebrae directly above and below, which a window can see. Measured on the 374 VerSe
  component masks: 3923 / 3934 neighbouring kept vertebrae touch, the kept bone is one connected piece in 372 scans
  (connected components do not separate vertebrae), and only 1 pair two or more levels apart touches (54 voxels).
  With 4 colours, same-colour vertebrae are 4 levels apart.

Data (prepare/components.py, 0.7 mm, (I, P, L): axis 0 runs superior -> inferior)
  input   Data/VerSe_components/segmentations_nii: 1 body, 2 arch, 3 spinous, 255 ignore (C1, C2, sacrum, vertebrae on
          the scan edge, geometry failures, unannotated bone). Ignored voxels are 0 (no bone) in the input.
  target  the instance ground truth (Data/Verse/segmentations_nii) on the kept part voxels. Each vertebra gets the
          slot of its level in the anatomical order C1 .. T12 (T13) L1 .. L5 (L6) (levels that are not annotated keep
          their slot, so the colours step +2 across them), colour = slot mod 4 + 1 (classes 1..4, 0 background,
          255 ignore). The colours step +1 per level going down (inferior).
  split   ../split.csv (../make_split.py): the official VerSe split, VerSe 2019 + 2020 combined (2026-12-18): VerSe
          train (141 scans) for training, VerSe val (120) for the quick validation and the choice of the best
          checkpoint (the same sets as the components and level models). The test sets are not used here (test.py):
          VerSe test (113) and RSNA2022 (Data/RSNA2022_components + agg_data instance labels, all 87 studies =
          external test set).
  cache   <out>/cache_1.5mm/<dataset>__<scan>.npz, cropped to the bone (+ CROP_MARGIN), 1.5 mm by area averaging:
          x (3, D, H, W) float16 = fraction of body / arch / spinous per voxel; inst (D, H, W) uint8 = slot + 1 of the
          vertebra with the largest share (255 ignore, 0 background).

Network: nnU-Net v2 3d_fullres PlainConvUNet as nnU-Net v2's planner builds it for this window and spacing
(get_pool_and_conv_props: 5 stages, strides 1-2-2-2-2, 3x3x3 kernels, 32-64-128-256-320 features, 2 convs per stage,
InstanceNorm + LeakyReLU, He init 1e-2), 3 input channels, 5 output classes, deep supervision with nnU-Net's weights
(1, 1/2, 1/4, 0, normalised). Trained with this script's own loop (not nnUNetv2_train): nnU-Net's trainer cannot use
a loss that is invariant to the colour shift, and its sliding window would average windows whose colours start at
different points. Optimiser and schedule as nnU-Net (SGD Nesterov 0.99, lr 1e-2 poly 0.9, weight decay 3e-5, gradient
clip 12), EPOCHS x ITERS_PER_EPOCH x BATCH windows (the experiment 1 budget; nnU-Net's default is 1000 epochs).

Window: PATCH = 128 x 112 x 96 voxels at 1.5 mm (192 x 168 x 144 mm: S-I x A-P x L-R). Over any 190 mm stretch of
VerSe spine the kept bone is at most 160 mm A-P and 130 mm L-R, so a window holds the whole cross-section and only
moves along the spine. Training windows: centre uniform along the bone (+-PATCH/4 past both ends), axially on the
bone centroid of the window's slab +- AXIAL_SHIFT, rotation / scaling / left-right mirroring (nnU-Net-like).
Input corruption, because at test time the input will be a predicted component mask: part boundaries moved by
smooth noise (P_BOUNDARY), bone thicker / thinner (P_THICK), holes (P_HOLES). Voxels that the corrupted input calls
bone but the ground truth does not are ignored in the loss.

Loss: Dice + cross-entropy (nnU-Net), per window, for each of the 4 cyclic colour shifts (target colour c ->
(c - 1 + s) mod 4 + 1); the smallest one counts (chosen at full resolution, used for every deep-supervision output).
Only cyclic shifts, so the colour still has to step +1 going down.

Prediction (predict_colours, used by the quick validation here and by test.py)
  windows along the spine only (half overlap), each centred on the bone of its slab, plus extra windows for bone
  outside them; each window (and its left-right mirror, tta) is aligned to what is already predicted by the colour
  shift that agrees best on the overlapping bone, then Gaussian-weighted averaging. The bone voxels get the colour
  with the highest probability; connected pieces per colour (26-neighbourhood) are the vertebrae, pieces smaller than
  MIN_INST_ML go to the vertebra they touch most, and the vertebrae are numbered by centroid, top first.

Quick validation (every VAL_EVERY epochs, 1.5 mm, no tta): VerSe val only, ground-truth component input. Per
ground-truth vertebra: clean = one predicted vertebra holds >= 80 % of it and not >= 20 % of another; split = >= 2
predicted vertebrae hold >= 20 % of it; merged = its main predicted vertebra holds >= 20 % of another. Per scan:
all_clean, n_pred == n_gt, matched Dice (Hungarian). The full evaluation (0.7 mm, test sets) is test.py.
Best model: checkpoint_best.pth = the quick-validated epoch with the highest VerSe val share of clean vertebrae, ties
broken by the matched Dice (BEST_METRIC). VerSe val chose it, so its VerSe val scores are slightly optimistic; the test
sets play no part. A run resumed without a checkpoint_best.pth picks the best of the epochs validated after the resume.

Run (one GPU job at a time on the Spark: GPU memory is system RAM)
  ../../run_all.sh                          # components, this model, the level model, their tests, then inference/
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
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from wandb_logger import wandb_finish, wandb_init, wandb_log, wandb_summary

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_CSV = os.path.join(HERE, '..', 'split.csv')
RUN = 'four_colour_official'            # default --run-name (official VerSe split; training/: 'four_colour')

# ----------------------------------------------------------------------------------------------- paths
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
CLUSTER_DATA = '/vast/s222440401'       # edit to the cluster layout
PATHS = {
    'spark': dict(
        verse=dict(comp=f'{SPARK_DATA}/VerSe_components/segmentations_nii', gt=f'{SPARK_DATA}/Verse/segmentations_nii'),
        rsna=dict(comp=f'{SPARK_DATA}/RSNA2022_components/segmentations_nii',
                  gt=f'{SPARK_DATA}/segmentation/agg_data/segmentations_nii'),
        out=f'{SPARK_DATA}/segmentation/training_original/experiment2/four_colour'),
    'cluster': dict(
        verse=dict(comp=f'{CLUSTER_DATA}/VerSe_components/segmentations_nii',
                   gt=f'{CLUSTER_DATA}/Verse_validation/segmentations_nii'),
        rsna=dict(comp=f'{CLUSTER_DATA}/RSNA2022_components/segmentations_nii',
                  gt=f'{CLUSTER_DATA}/agg_data/segmentations_nii'),
        out=f'{CLUSTER_DATA}/segmentation/training_original/experiment2/four_colour'),
}

# ----------------------------------------------------------------------------------------------- data
SRC_SPACING = 0.7                       # mm, components.py output
SPACING = 1.5                           # mm, network grid
PATCH = (128, 112, 96)                  # S-I x A-P x L-R voxels at SPACING
N_COLOURS = 4
N_CLASSES = N_COLOURS + 1               # 0 background, 1..4 colours
IGNORE = 255
COMP_PARTS = (1, 2, 3)                  # body, arch, spinous (components.py)
COMP_IGNORE = 255
CROP_MARGIN = 6                         # 0.7 mm voxels around the bone in the cache crop
# anatomical order of the VerSe labels: 1-7 C, 8-19 T1-T12, 28 T13, 20-24 L1-L5, 25 L6 (26 S1 / 27 sacrum not in GT)
VERSE_ORDER = list(range(1, 20)) + [28] + list(range(20, 25)) + [25, 26, 27]
VERSE_OPTIONAL = (28, 25, 26, 27)       # only get a slot when the scan has them
WORKERS = 6                             # processes building the cache
MIN_INST_ML = 0.5                       # predicted pieces smaller than this join the vertebra they touch most

# ----------------------------------------------------------------------------------------------- training
EPOCHS = 100
ITERS_PER_EPOCH = 250
BATCH = 4
LR = 1e-2                               # SGD, Nesterov, poly decay (nnU-Net)
MOMENTUM = 0.99
WEIGHT_DECAY = 3e-5
GRAD_CLIP = 12.0
P_ROTATE, MAX_ROTATE_DEG = 0.3, 20.0
P_SCALE, SCALE_RANGE = 0.3, (0.7, 1.4)
P_MIRROR = 0.5                          # left-right
AXIAL_SHIFT = 12                        # voxels, window centre around the bone centroid (A-P and L-R)
P_BOUNDARY, BOUNDARY_AMP = 0.3, (0.1, 0.3)    # part boundaries moved by smooth noise
P_THICK, THICK_RANGE = 0.3, (0.2, 0.8)        # bone re-thresholded: thicker / thinner
P_HOLES, MAX_HOLES, HOLE_RADIUS = 0.2, 3, (2.0, 5.0)   # holes (voxels)
VAL_EVERY = 10                          # epochs
BEST_METRIC = ('val_verse_clean', 'val_verse_matched_dice')   # checkpoint_best: highest, compared in this order
MIN_FREE_GB = 12                        # stop (checkpoint saved) when less RAM than this is free
EXIT_LOW_RAM = 75                       # exit code of that stop: run_training.sh runs it again after a pause
SEED = 0

# ----------------------------------------------------------------------------------------------- prediction
MIN_OVERLAP_VOX = 200                   # overlapping bone voxels needed to align a window (else: its own colours)
LOW_AGREE = 0.6                         # a window aligned with less agreement than this is flagged
CLEAN_MAIN, CLEAN_OTHER = 0.8, 0.2      # clean / split / merged thresholds (share of a ground-truth vertebra)

# cyclic shifts: logits[:, PERMS[s]] scores target colour c as predicted channel (c - 1 + s) mod 4 + 1
PERMS = [[0] + [1 + (k + s) % N_COLOURS for k in range(N_COLOURS)] for s in range(N_COLOURS)]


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


def level_order(levels, dataset):
    """All ground-truth levels of a scan -> {level: slot}, slots in anatomical order (top = 0)."""
    levels = set(int(l) for l in levels)
    if dataset == 'verse':
        order = [l for l in VERSE_ORDER if l not in VERSE_OPTIONAL or l in levels]
        order += sorted(levels - set(order))
    else:                                   # RSNA agg_data: 1 = C1, consecutive
        order = list(range(1, max(levels) + 1))
    return {l: i for i, l in enumerate(order)}


def level_name(level, dataset):
    level = int(level)
    if dataset == 'verse':
        names = {28: 'T13', 25: 'L6', 26: 'S1', 27: 'sacrum'}
        if level in names:
            return names[level]
        return f'C{level}' if level <= 7 else f'T{level - 7}' if level <= 19 else f'L{level - 19}'
    return f'C{level}' if level <= 7 else f'T{level - 7}'


def region(name):
    return {'C': 'cervical', 'T': 'thoracic', 'L': 'lumbar'}.get(name[0], 'other')


def cache_path(cache, dataset, scan):
    return os.path.join(cache, f'{dataset}__{scan}.npz')


def save_npz(out, **arrays):
    tmp = f'{out[:-4]}.tmp.{os.getpid()}.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, out)


def load_pair(dataset, scan, paths):
    """(component image, component mask uint8, ground-truth levels int16) at 0.7 mm."""
    cp = find_volume(paths[dataset]['comp'], scan)
    gp = find_volume(paths[dataset]['gt'], scan)
    if cp is None or gp is None:
        raise FileNotFoundError(f'{dataset} {scan}: component mask {cp}, ground truth {gp}')
    img = nib.load(cp)
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    comp = np.asarray(img.dataobj).astype(np.uint8)
    gt = np.rint(np.asarray(nib.load(gp).dataobj)).astype(np.int16)
    if comp.shape != gt.shape:
        raise ValueError(f'{scan}: component mask {comp.shape} vs ground truth {gt.shape}')
    return img, comp, gt


def crop_box(comp):
    """Bounding box (lo, hi) at 0.7 mm of all labelled voxels (parts and ignore) + CROP_MARGIN."""
    idx = [np.nonzero(comp.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    lo = np.array([max(0, i[0] - CROP_MARGIN) for i in idx])
    hi = np.array([min(s, i[-1] + 1 + CROP_MARGIN) for i, s in zip(idx, comp.shape)])
    return lo, hi


def net_shape(crop_shape):
    return [max(1, int(round(s * SRC_SPACING / SPACING))) for s in crop_shape]


def cache_scan(job):
    """One scan -> <cache>/<dataset>__<scan>.npz (see the module docstring)."""
    dataset, scan, paths, cache = job
    out = cache_path(cache, dataset, scan)
    if os.path.exists(out):
        return scan, 'cached'
    torch.set_num_threads(2)
    _, comp, gt = load_pair(dataset, scan, paths)
    bone = np.isin(comp, COMP_PARTS)
    if not bone.any():
        return scan, 'no kept vertebra'
    full_shape = np.array(comp.shape)
    lo, hi = crop_box(comp > 0)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    comp, gt, bone = comp[sl], gt[sl], bone[sl]
    slot = level_order(np.unique(gt[gt > 0]), dataset)
    shape = net_shape(comp.shape)

    def area(m):
        t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
        return F.interpolate(t, size=shape, mode='area')[0, 0].numpy()

    x = np.stack([area(comp == p) for p in COMP_PARTS]).astype(np.float16)
    best = area(comp == 0)                                  # background share
    inst = np.zeros(shape, np.uint8)
    f = area((comp == COMP_IGNORE) | (bone & (gt == 0)))    # ignore (kept part voxels without a level: ignore too)
    inst[f > best] = IGNORE
    best = np.maximum(best, f)
    kept = [int(l) for l in np.unique(gt[bone]) if l > 0]
    vox = []
    for l in kept:
        m = bone & (gt == l)
        vox.append(int(m.sum()))
        f = area(m)
        upd = f > best
        inst[upd] = slot[l] + 1
        best = np.maximum(best, f)
    save_npz(out, x=x, inst=inst, lo=lo, hi=hi, full_shape=full_shape,
             levels=np.array(kept, np.int16), slots=np.array([slot[l] for l in kept], np.int16),
             voxels=np.array(vox, np.int64))
    return scan, 'built'


def build_cache(jobs, what):
    todo = [j for j in jobs if not os.path.exists(cache_path(j[3], j[0], j[1]))]
    if not todo:
        return
    print(f'building the 1.5 mm cache for {len(todo)} {what} scans ({WORKERS} processes)', flush=True)
    t0 = time.time()
    bad = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, (scan, status) in enumerate(ex.map(cache_scan, todo)):
            if status not in ('built', 'cached'):
                bad.append((scan, status))
            if (i + 1) % 50 == 0:
                print(f'  {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)', flush=True)
    if bad:
        print(f'  not cached: {bad}', flush=True)


class Scan:
    """One cached scan on the GPU."""

    def __init__(self, dataset, scan, cache, device):
        d = np.load(cache_path(cache, dataset, scan))
        self.dataset, self.name = dataset, scan
        self.x = torch.from_numpy(d['x']).to(device)                     # (3, D, H, W) float16
        self.inst = torch.from_numpy(d['inst']).to(device)               # (D, H, W) uint8
        self.lo, self.hi = d['lo'], d['hi']
        self.levels, self.slots, self.voxels = d['levels'], d['slots'], d['voxels']
        self.shape = tuple(self.inst.shape)
        kept = (self.inst > 0) & (self.inst != IGNORE)
        z = torch.nonzero(kept.any(2).any(1))[:, 0]
        self.z0, self.z1 = (float(z[0]), float(z[-1])) if len(z) else (0.0, self.shape[0] - 1.0)
        b = self.x.float().sum(0)                                         # bone share
        yy = torch.arange(self.shape[1], device=device, dtype=torch.float32)[None, :, None]
        xx = torch.arange(self.shape[2], device=device, dtype=torch.float32)[None, None, :]
        # cumulative per-slice sums -> bone centroid of any slab in O(1)
        self._cw = F.pad(torch.cumsum(b.sum((1, 2)), 0), (1, 0))
        self._cy = F.pad(torch.cumsum((b * yy).sum((1, 2)), 0), (1, 0))
        self._cx = F.pad(torch.cumsum((b * xx).sum((1, 2)), 0), (1, 0))

    def axial_centre(self, z_lo, z_hi):
        """Bone centroid (axis 1, axis 2) of slices z_lo .. z_hi - 1 (clipped); None without bone."""
        a, b = int(np.clip(z_lo, 0, self.shape[0])), int(np.clip(z_hi, 0, self.shape[0]))
        w = float(self._cw[b] - self._cw[a])
        if w <= 1e-3:
            return None
        return float(self._cy[b] - self._cy[a]) / w, float(self._cx[b] - self._cx[a]) / w


def colour_lut(device):
    lut = torch.zeros(256, dtype=torch.long, device=device)
    lut[1:IGNORE] = (torch.arange(1, IGNORE, device=device) - 1) % N_COLOURS + 1
    lut[IGNORE] = IGNORE
    return lut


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


_GRID = {}


def patch_grid(device):
    if device not in _GRID:
        u = [torch.arange(p, dtype=torch.float32, device=device) - (p - 1) / 2 for p in PATCH]
        _GRID[device] = torch.stack(torch.meshgrid(*u, indexing='ij')).reshape(3, -1)
    return _GRID[device]


def warp(st, centre, a, mirror):
    """PATCH window (x (3, *PATCH) float, inst (*PATCH) long) around `centre` (scan voxels), rotated / scaled by a;
    outside the scan: no bone, background."""
    dev = st.x.device
    shape = torch.tensor(st.shape, dtype=torch.float32, device=dev)
    src = torch.tensor(centre, dtype=torch.float32, device=dev)[:, None] + \
        torch.tensor(a, dtype=torch.float32, device=dev) @ patch_grid(dev)
    coords = (2 * src / (shape[:, None] - 1).clamp_min(1) - 1).flip(0).T.reshape(1, *PATCH, 3)
    x = F.grid_sample(st.x.float()[None], coords, mode='bilinear', padding_mode='zeros', align_corners=True)[0]
    inst = F.grid_sample(st.inst.float()[None, None], coords, mode='nearest', padding_mode='zeros',
                         align_corners=True)[0, 0].long()
    if mirror:
        x, inst = x.flip(3), inst.flip(2)
    return x, inst


def lowfreq_noise(channels, rng, device, n=4):
    g = torch.from_numpy(rng.standard_normal((1, channels, n, n, n))).float().to(device)
    return F.interpolate(g, size=PATCH, mode='trilinear', align_corners=False)[0]


def corrupt(x, rng):
    """Make the clean ground-truth component input look more like a predicted one."""
    bone = x.sum(0).clamp(max=1)
    parts = x.argmax(0)
    hard = False
    if rng.random() < P_BOUNDARY:                       # moved part boundaries
        frac = F.avg_pool3d(x[None], 3, 1, 1)[0] / F.avg_pool3d(bone[None, None], 3, 1, 1)[0].clamp_min(1e-3)
        parts = (frac + rng.uniform(*BOUNDARY_AMP) * lowfreq_noise(3, rng, x.device)).argmax(0)
        hard = True
    if rng.random() < P_THICK:                          # thicker / thinner bone
        bone = (bone > rng.uniform(*THICK_RANGE)).float()
        hard = True
    if hard:
        x = F.one_hot(parts, 3).permute(3, 0, 1, 2).float() * bone
    if rng.random() < P_HOLES:
        idx = torch.nonzero(x.sum(0) > 0.5)
        if len(idx):
            g = patch_grid(x.device).reshape(3, *PATCH) + torch.tensor([(p - 1) / 2 for p in PATCH],
                                                                        device=x.device)[:, None, None, None]
            for _ in range(int(rng.integers(1, MAX_HOLES + 1))):
                c = idx[int(rng.integers(len(idx)))].float()
                r = rng.uniform(*HOLE_RADIUS)
                hole = ((g - c[:, None, None, None]) ** 2).sum(0) <= r * r
                x = x.masked_fill(hole[None], 0)
    return x


def sample_item(st, rng, lut):
    """(input (3, *PATCH), colour target (*PATCH) long with IGNORE) of one random training window."""
    cz = rng.uniform(st.z0 - PATCH[0] / 4, st.z1 + PATCH[0] / 4)
    c = st.axial_centre(cz - PATCH[0] / 2, cz + PATCH[0] / 2) or ((st.shape[1] - 1) / 2, (st.shape[2] - 1) / 2)
    centre = [cz, c[0] + rng.uniform(-AXIAL_SHIFT, AXIAL_SHIFT), c[1] + rng.uniform(-AXIAL_SHIFT, AXIAL_SHIFT)]
    a, mirror = augmentation(rng)
    x, inst = warp(st, centre, a, mirror)
    x = corrupt(x, rng)
    y = lut[inst]
    y = y.masked_fill((y == 0) & (x.sum(0) > 0.5), IGNORE)   # bone in the (corrupted) input, none in the truth
    return x, y


# ----------------------------------------------------------------------------------------------- network
def build_unet(deep_supervision=True):
    """nnU-Net v2 3d_fullres PlainConvUNet, topology from nnU-Net v2's planner for PATCH at SPACING."""
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    from dynamic_network_architectures.initialization.weight_init import InitWeights_He
    from nnunetv2.experiment_planning.experiment_planners.network_topology import get_pool_and_conv_props
    _, strides, kernels, patch, _ = get_pool_and_conv_props([SPACING] * 3, list(PATCH), 4, 999999)
    if tuple(int(p) for p in patch) != PATCH:
        raise ValueError(f'nnU-Net would change the window to {patch}')
    n = len(strides)
    net = PlainConvUNet(
        input_channels=len(COMP_PARTS), n_stages=n, features_per_stage=[min(32 * 2 ** i, 320) for i in range(n)],
        conv_op=nn.Conv3d, kernel_sizes=[list(k) for k in kernels], strides=[list(s) for s in strides],
        n_conv_per_stage=[2] * n, num_classes=N_CLASSES, n_conv_per_stage_decoder=[2] * (n - 1), conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={'eps': 1e-5, 'affine': True}, nonlin=nn.LeakyReLU,
        nonlin_kwargs={'inplace': True}, deep_supervision=deep_supervision)
    net.apply(InitWeights_He(1e-2))
    return net


def ds_weights(n):
    w = np.array([1 / 2 ** i for i in range(n)])
    w[-1] = 0
    return w / w.sum()


# ----------------------------------------------------------------------------------------------- loss
def ce_dice(logp, target):
    """Per-window Dice + cross-entropy. logp (B, C, ...) log-probabilities, target (B, ...) with IGNORE -> (B,) loss,
    (B,) hard Dice of the colours present."""
    valid = target != IGNORE
    t = target.masked_fill(~valid, 0)
    dims = tuple(range(1, target.dim()))
    nv = valid.sum(dims).clamp_min(1)
    ce = (F.nll_loss(logp, t, reduction='none') * valid).sum(dims) / nv
    p = logp.exp() * valid[:, None]
    oh = F.one_hot(t, N_CLASSES).movedim(-1, 1).float() * valid[:, None]
    sd = tuple(range(2, logp.dim()))
    inter, sp, so = (p * oh).sum(sd)[:, 1:], p.sum(sd)[:, 1:], oh.sum(sd)[:, 1:]
    present = (so > 0).float()
    dice = (2 * inter + 1e-5) / (sp + so + 1e-5)
    loss_d = 1 - (dice * present).sum(1) / present.sum(1).clamp_min(1)
    with torch.no_grad():
        hard = F.one_hot(logp.argmax(1), N_CLASSES).movedim(-1, 1).float() * valid[:, None]
        hd = 2 * (hard * oh).sum(sd)[:, 1:] / (hard.sum(sd)[:, 1:] + so).clamp_min(1)
        hd = (hd * present).sum(1) / present.sum(1).clamp_min(1)
    return ce + loss_d, hd


def shifted_losses(logits, target):
    """(B, 4) loss of every cyclic colour shift, (B, 4) hard Dice."""
    logp = F.log_softmax(logits.float(), 1)
    out = [ce_dice(logp[:, perm], target) for perm in PERMS]
    return torch.stack([o[0] for o in out], 1), torch.stack([o[1] for o in out], 1)


def train_step(model, x, target):
    with torch.autocast('cuda', dtype=amp()):
        outs = model(x)
    w = ds_weights(len(outs))
    l0, hd0 = shifted_losses(outs[0], target)
    s = l0.detach().argmin(1, keepdim=True)              # the best shift of each window, full resolution
    loss = float(w[0]) * l0.gather(1, s).mean()
    for o, wk in zip(outs[1:], w[1:]):
        if wk == 0:
            continue
        t = F.interpolate(target[:, None].float(), size=o.shape[2:], mode='nearest')[:, 0].long()
        loss = loss + float(wk) * shifted_losses(o, t)[0].gather(1, s).mean()
    return loss, {'loss_full': l0.gather(1, s).mean().item(), 'dice': hd0.gather(1, s).mean().item()}


# ----------------------------------------------------------------------------------------------- prediction
_GAUSS = {}


def gaussian_weights(device):
    if device not in _GAUSS:
        g = np.zeros(PATCH)
        g[tuple(p // 2 for p in PATCH)] = 1
        g = ndimage.gaussian_filter(g, [p / 8 for p in PATCH], 0, mode='constant', cval=0)
        g = torch.from_numpy(g / g.max()).float().to(device)
        _GAUSS[device] = g.clamp_min(g[g > 0].min())
    return _GAUSS[device]


def window_starts(length, size):
    if length <= size:
        return [0]
    n = math.ceil((length - size) / (size / 2)) + 1
    return sorted({int(round(v)) for v in np.linspace(0, length - size, n)})


def best_shift(p_new, p_ref, mask):
    """Colour shift s that makes p_new[:, PERMS[s]] agree best with p_ref on mask -> (s, agreement, second best).
    Agreement = mean over the mask voxels of the shared colour probability (colour channels renormalised)."""
    a = p_new[1:, mask]
    b = p_ref[1:, mask]
    a = a / a.sum(0).clamp_min(1e-6)
    b = b / b.sum(0).clamp_min(1e-6)
    scores = [float((a[[k - 1 for k in PERMS[s][1:]]] * b).sum(0).mean()) for s in range(N_COLOURS)]
    order = np.argsort(scores)[::-1]
    return int(order[0]), scores[order[0]], scores[order[1]]


def net_probs(model, xw, tta):
    """Softmax of one window (3, *PATCH) -> (5, *PATCH); tta: + the left-right mirror, aligned first."""
    with torch.autocast('cuda', dtype=amp()):
        p = torch.softmax(model(xw[None])[0].float(), 0)
        if not tta:
            return p
        pm = torch.softmax(model(xw.flip(3)[None])[0].float(), 0).flip(3)
    bone = xw.sum(0) > 0.5
    if int(bone.sum()) >= MIN_OVERLAP_VOX:
        s, _, _ = best_shift(pm, p, bone)
        pm = pm[PERMS[s]]
    return (p + pm) / 2


@torch.no_grad()
def predict_colours(model, x, tta=True):
    """x (3, D, H, W) component fractions at SPACING (GPU) -> (probabilities (5, D, H, W), window log). Windows along
    the spine (half overlap) centred on the bone of their slab, then extra windows for bone outside; every window is
    aligned to the accumulated prediction by its best colour shift (see the module docstring)."""
    was_training = model.training
    model.eval()
    model.decoder.deep_supervision = False
    dev = x.device
    shape = x.shape[1:]
    pad = [max(0, p - s) for p, s in zip(PATCH, shape)]
    before = [q // 2 for q in pad]
    xp = F.pad(x.float(), [v for q, b in zip(pad[::-1], before[::-1]) for v in (b, q - b)])
    P = xp.shape[1:]
    bone = xp.sum(0)
    bone_mask = bone > 0.5
    cw = torch.cumsum(F.pad(bone.sum((1, 2)), (1, 0)), 0)
    cy = torch.cumsum(F.pad((bone * torch.arange(P[1], device=dev)[None, :, None]).sum((1, 2)), (1, 0)), 0)
    cx = torch.cumsum(F.pad((bone * torch.arange(P[2], device=dev)[None, None, :]).sum((1, 2)), (1, 0)), 0)

    def start(c, ax):
        return int(np.clip(round(c - (PATCH[ax] - 1) / 2), 0, P[ax] - PATCH[ax]))

    wins = []
    for z in window_starts(P[0], PATCH[0]):
        w = float(cw[z + PATCH[0]] - cw[z])
        if w > 1e-3:
            wins.append((z, start(float(cy[z + PATCH[0]] - cy[z]) / w, 1), start(float(cx[z + PATCH[0]] - cx[z]) / w, 2)))
    gauss = gaussian_weights(dev)
    acc = torch.zeros((N_CLASSES,) + tuple(P), device=dev)
    wsum = torch.zeros(P, device=dev)
    covered = torch.zeros(P, dtype=torch.bool, device=dev)
    log = []
    i = 0
    while True:
        if i == len(wins):                                       # bone outside every window: one more window
            left = torch.nonzero(bone_mask & ~covered)
            if len(left) == 0 or len(wins) >= 3 * len(window_starts(P[0], PATCH[0])) + 10:
                break
            c = left[len(left) // 2].tolist()
            wins.append(tuple(start(c[ax], ax) for ax in range(3)))
        z, y, xx = wins[i]
        sl = (slice(z, z + PATCH[0]), slice(y, y + PATCH[1]), slice(xx, xx + PATCH[2]))
        p = net_probs(model, xp[(slice(None),) + sl], tta)
        ov = (wsum[sl] > 0) & bone_mask[sl]
        n_ov = int(ov.sum())
        if n_ov >= MIN_OVERLAP_VOX:
            s, agree, second = best_shift(p, acc[(slice(None),) + sl] / wsum[sl].clamp_min(1e-6), ov)
            p = p[PERMS[s]]
        else:
            s, agree, second = 0, float('nan'), float('nan')
        log.append(dict(z=z, y=y, x=xx, shift=s, overlap=n_ov, agree=agree, second=second))
        acc[(slice(None),) + sl] += p * gauss
        wsum[sl] += gauss
        covered[sl] = True
        i += 1
    probs = acc / wsum.clamp_min(1e-6)
    probs[0][wsum == 0] = 1
    probs = probs[:, before[0]:before[0] + shape[0], before[1]:before[1] + shape[1], before[2]:before[2] + shape[2]]
    model.decoder.deep_supervision = True
    model.train(was_training)
    return probs, log


def colour_instances(colour, min_vox):
    """colour (D, H, W) int, 1..4 on bone, 0 elsewhere -> (instances numbered top first (axis 0), colour of each
    instance in that order). Connected pieces per colour (26-neighbourhood); pieces < min_vox join the large instance
    they touch most (none touching: kept as they are)."""
    s26 = np.ones((3, 3, 3), bool)
    lab = np.zeros(colour.shape, np.int32)
    n = 0
    for c in range(1, N_COLOURS + 1):
        cc, k = ndimage.label(colour == c, s26)
        lab[cc > 0] = cc[cc > 0] + n
        n += k
    if n == 0:
        return lab.astype(np.uint8), []
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    small = [i for i in range(1, n + 1) if sizes[i] < min_vox]
    large = sizes >= min_vox
    large[0] = False
    boxes = ndimage.find_objects(lab)
    for i in sorted(small, key=lambda i: sizes[i]):
        b = boxes[i - 1]
        b = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in b)
        m = lab[b] == i
        ring = ndimage.binary_dilation(m, s26) & ~m
        nb = lab[b][ring]
        nb = nb[large[nb]]
        if len(nb):
            lab[b][m] = np.bincount(nb).argmax()
    counts = np.stack([np.bincount(lab[z].ravel(), minlength=n + 1) for z in range(lab.shape[0])])
    total = counts.sum(0)
    ids = np.nonzero(total[1:])[0] + 1
    zc = (np.arange(lab.shape[0]) @ counts[:, ids]) / total[ids]
    order = ids[np.argsort(zc)]
    lut = np.zeros(n + 1, np.int64)
    lut[order] = np.arange(1, len(order) + 1)
    out = lut[lab].astype(np.uint8 if len(order) < 255 else np.uint16)
    cc = np.bincount(lut[lab].ravel() * (N_COLOURS + 1) + colour.ravel().astype(np.int64),
                     minlength=(len(order) + 1) * (N_COLOURS + 1)).reshape(-1, N_COLOURS + 1)
    cols = [int(cc[k, 1:].argmax()) + 1 for k in range(1, len(order) + 1)]
    return out, cols


def colour_steps(cols):
    """Number of consecutive instances whose colour does not step +1 (a missed / merged / extra vertebra, or a
    vertebra left out of the ground truth)."""
    return int(sum((b - a) % N_COLOURS != 1 for a, b in zip(cols, cols[1:])))


def score_instances(pred, gt, min_vox):
    """pred: instances 1..N (0 none); gt: vertebra ids (0 background, IGNORE ignored), ids ordered top first ->
    (scan dict, {gt id: vertebra dict}). Only ground-truth vertebra voxels are scored."""
    m = (gt > 0) & (gt != IGNORE)
    g = gt[m].astype(np.int64)
    p = pred[m].astype(np.int64)
    gids = np.unique(g)
    pids = np.array([i for i in np.unique(p) if i > 0])
    if len(gids) == 0:
        return dict(n_gt=0), {}
    np_ = int(p.max()) + 1
    conf = np.bincount(g * np_ + p, minlength=(int(g.max()) + 1) * np_).reshape(-1, np_)
    conf = conf[gids]                                            # (n_gt, pred id incl. 0)
    size_g = conf.sum(1)
    size_p = conf.sum(0)
    cover = conf / size_g[:, None]                               # share of each gt vertebra per predicted id
    verts = {}
    main = []
    for k, gid in enumerate(gids):
        row = cover[k].copy()
        row[0] = 0
        pm = int(row.argmax())
        others = np.delete(cover[:, pm], k)
        merged = bool(pm > 0 and (others >= CLEAN_OTHER).any())
        split = bool((row >= CLEAN_OTHER).sum() >= 2)
        clean = bool(row[pm] >= CLEAN_MAIN and not merged)
        verts[int(gid)] = dict(cover_main=float(row[pm]), clean=clean, split=split, merged=merged,
                               voxels=int(size_g[k]))
        main.append(pm)
    dice = np.zeros((len(gids), len(pids)))
    if len(pids):
        dice = 2 * conf[:, pids] / (size_g[:, None] + size_p[pids][None, :])
        r, c = linear_sum_assignment(-dice)
        for k in range(len(gids)):
            verts[int(gids[k])]['dice'] = 0.0
        for a, b in zip(r, c):
            verts[int(gids[a])]['dice'] = float(dice[a, b])
    else:
        for k in range(len(gids)):
            verts[int(gids[k])]['dice'] = 0.0
    n_pred = int(sum(size_p[i] >= min_vox for i in pids))
    order_ok = all(b > a > 0 for a, b in zip(main, main[1:])) and main[0] > 0
    v = list(verts.values())
    return dict(n_gt=len(gids), n_pred=n_pred, count_ok=n_pred == len(gids),
                clean=float(np.mean([x['clean'] for x in v])), all_clean=all(x['clean'] for x in v),
                split=int(sum(x['split'] for x in v)), merged=int(sum(x['merged'] for x in v)),
                matched_dice=float(np.mean([x['dice'] for x in v])), order_ok=bool(order_ok)), verts


def min_vox(spacing):
    return int(round(MIN_INST_ML * 1000 / spacing ** 3))


@torch.no_grad()
def quick_val(model, scans, tag):
    rows = []
    for st in scans:
        probs, log = predict_colours(model, st.x, tta=False)
        kept = ((st.inst > 0) & (st.inst != IGNORE))
        colour = torch.where(kept, probs[1:].argmax(0) + 1, 0).cpu().numpy().astype(np.uint8)
        inst, cols = colour_instances(colour, min_vox(SPACING))
        s, _ = score_instances(inst, st.inst.cpu().numpy(), min_vox(SPACING))
        if s['n_gt'] == 0:
            continue
        agrees = [w['agree'] for w in log if not math.isnan(w['agree'])]
        s.update(steps_bad=colour_steps(cols), min_agree=min(agrees) if agrees else float('nan'))
        rows.append(s)
    if not rows:
        return {}
    n_gt = sum(r['n_gt'] for r in rows)
    return {f'val_{tag}_clean': sum(r['clean'] * r['n_gt'] for r in rows) / n_gt,
            f'val_{tag}_scan_clean': float(np.mean([r['all_clean'] for r in rows])),
            f'val_{tag}_count_ok': float(np.mean([r['count_ok'] for r in rows])),
            f'val_{tag}_matched_dice': float(np.mean([r['matched_dice'] for r in rows])),
            f'val_{tag}_split': sum(r['split'] for r in rows) / n_gt,
            f'val_{tag}_merged': sum(r['merged'] for r in rows) / n_gt,
            f'val_{tag}_low_agree': float(np.mean([r['min_agree'] < LOW_AGREE for r in rows
                                                   if not math.isnan(r['min_agree'])] or [0]))}


VAL_KEYS = [f'val_{t}_{k}' for t in ('verse',)
            for k in ('clean', 'scan_clean', 'count_ok', 'matched_dice', 'split', 'merged', 'low_agree')]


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
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=LR, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=amp() == torch.float16)
    ck_path = os.path.join(run_dir, 'checkpoint_latest.pth')
    best_path = os.path.join(run_dir, 'checkpoint_best.pth')
    log_path = os.path.join(run_dir, 'log.csv')
    epoch = 0
    best, best_epoch = None, 0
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
                best, best_epoch = tuple(b['score']), b['epoch']
                print(f'best so far: epoch {best_epoch}, {BEST_METRIC} {best}', flush=True)
    else:                                   # a fresh run: nothing of an earlier run in this folder counts
        for path in (log_path, best_path):
            if os.path.exists(path):
                os.remove(path)
    rng = np.random.default_rng(SEED + epoch)
    torch.manual_seed(SEED + epoch)
    lut = colour_lut(device)
    model.train()
    print(f'parameters {sum(p.numel() for p in params) / 1e6:.1f} M, {epochs} epochs x {iters} iterations x {BATCH} '
          f'windows {PATCH} at {SPACING} mm', flush=True)
    while epoch < epochs:
        t0 = time.time()
        lr = LR * (1 - epoch / epochs) ** 0.9
        for g in opt.param_groups:
            g['lr'] = lr
        sums, counts = defaultdict(float), defaultdict(int)
        for it in range(iters):
            items = [sample_item(train_set[int(rng.integers(len(train_set)))], rng, lut) for _ in range(BATCH)]
            x = torch.stack([i[0] for i in items])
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
        row = {'epoch': epoch, 'lr': lr}
        row.update({k: sums[k] / counts[k] if counts[k] else np.nan for k in TRAIN_STATS})
        row.update(seconds=time.time() - t0, **{k: np.nan for k in VAL_KEYS})
        if epoch % VAL_EVERY == 0 or epoch == epochs:
            for tag, scans in val_sets.items():
                row.update(quick_val(model, scans, tag))
        append_log(log_path, row)
        msg = f'epoch {epoch}/{epochs}  loss {row["loss"]:.4f}  train colour Dice {row["dice"]:.3f}'
        for tag in val_sets:
            if not math.isnan(row.get(f'val_{tag}_clean', np.nan)):
                msg += (f'  | {tag}: clean vertebrae {row[f"val_{tag}_clean"]:.3f}, clean scans '
                        f'{row[f"val_{tag}_scan_clean"]:.3f}, count ok {row[f"val_{tag}_count_ok"]:.3f}, matched Dice '
                        f'{row[f"val_{tag}_matched_dice"]:.3f}')
        score = tuple(float(row.get(k, np.nan)) for k in BEST_METRIC)
        if not any(math.isnan(v) for v in score) and (best is None or score > best):
            best, best_epoch = score, epoch
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'score': list(score), 'metric': list(BEST_METRIC)},
                       best_path + '.tmp')
            os.replace(best_path + '.tmp', best_path)
            msg += f'  * new best ({BEST_METRIC[0]} {score[0]:.4f})'
        print(msg + f'  {row["seconds"]:.0f} s', flush=True)
        wandb_log({'epoch': epoch, 'lr': lr, 'seconds': row['seconds'],
                   **{f'train_{k}': row[k] for k in TRAIN_STATS}, **{k: row[k] for k in VAL_KEYS}})
        state = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch}
        torch.save(state, ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)
    final = os.path.join(run_dir, 'checkpoint_final.pth')
    torch.save({'model': model.state_dict(), 'epoch': epoch}, final)
    if best_epoch:
        print(f'best model: epoch {best_epoch} ({BEST_METRIC} {best}) -> {best_path}', flush=True)
    with open(log_path) as f:
        last = [r for r in csv.DictReader(f)][-1]
    out = {k: float(last[k]) for k in VAL_KEYS if last.get(k) not in (None, '', 'nan')}
    if best_epoch:
        out.update(best_epoch=best_epoch, best_score=best[0])
    return out


def run_config(args, n_train, n_val):
    keys = ['EPOCHS', 'ITERS_PER_EPOCH', 'BATCH', 'LR', 'MOMENTUM', 'WEIGHT_DECAY', 'GRAD_CLIP', 'P_ROTATE',
            'MAX_ROTATE_DEG', 'P_SCALE', 'SCALE_RANGE', 'P_MIRROR', 'AXIAL_SHIFT', 'P_BOUNDARY', 'BOUNDARY_AMP',
            'P_THICK', 'THICK_RANGE', 'P_HOLES', 'MAX_HOLES', 'HOLE_RADIUS', 'SPACING', 'PATCH', 'N_COLOURS',
            'MIN_INST_ML', 'SEED']
    g = globals()
    cfg = {k.lower(): g[k] for k in keys}
    cfg.update(epochs=args.epochs, iters_per_epoch=args.iters, input='component mask (body / arch / spinous)',
               labels='4 colours, slot mod 4, loss min over cyclic shifts', machine='spark' if args.spark else 'cluster',
               n_train=n_train, n_val=n_val)
    return cfg


def add_location_args(p):
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true', help=f'cluster paths ({CLUSTER_DATA}); also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'DGX Spark paths ({SPARK_DATA})')
    p.add_argument('--run-name', default=RUN, help=f'run folder <out>/<run-name> and wandb name (default {RUN})')
    p.add_argument('--out', default=None, help='output folder instead of the default of -s / -c (tests)')


def resolve_paths(p, args):
    if not args.run_name or os.sep in args.run_name or args.run_name.startswith('.'):
        p.error(f'--run-name must be a plain folder name, not {args.run_name!r}')
    args.paths = PATHS['spark' if args.spark else 'cluster']
    args.out = args.out or args.paths['out']
    for ds in ('verse', 'rsna'):
        for k in ('comp', 'gt'):
            if not os.path.isdir(args.paths[ds][k]):
                p.error(f'not found: {args.paths[ds][k]} (use -s for the Spark or -c for the cluster)')
    args.cache = os.path.join(args.out, 'cache_1.5mm')
    args.run_dir = os.path.join(args.out, args.run_name)
    return args


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_location_args(p)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--iters', type=int, default=ITERS_PER_EPOCH, help='iterations per epoch')
    p.add_argument('--limit', type=int, default=0, help='use only the first N scans of each set (tests)')
    args = p.parse_args()
    return resolve_paths(p, args)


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
    with open(os.path.join(args.run_dir, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=1, default=str)
    model = build_unet().to(device)
    final = os.path.join(args.run_dir, 'checkpoint_final.pth')
    if os.path.exists(final):
        print(f'training finished earlier ({final}); test.py evaluates it', flush=True)
        return
    fresh = not os.path.exists(os.path.join(args.run_dir, 'checkpoint_latest.pth'))
    wandb_init(cfg, args.run_name, args.run_dir, fresh=fresh)
    summary = train(model, train_set, val_sets, args.run_dir, device, args.epochs, args.iters)
    wandb_summary(summary)
    wandb_finish()


if __name__ == '__main__':
    main()
