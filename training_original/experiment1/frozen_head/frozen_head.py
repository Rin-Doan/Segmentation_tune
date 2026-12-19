"""Experiment 1: class-agnostic sequential vertebra segmentation, a small head on the FROZEN TotalSegmentator decoder.

Idea
  A variant of ../combine/combine.py. There, the vertebra decoder is a trained copy of TotalSegmentator's decoder; it
  learned vertebra surfaces slowly (train Dice 0.86 at epoch 100, still rising) and placed them worse than zero-shot
  TotalSegmentator. Here TotalSegmentator (vertebrae model, part 2 = Dataset292) stays completely frozen, decoder
  included, and a small trained head reads the frozen decoder's features: they already say what a vertebra and its
  surface look like, so the head only has to decide which voxels belong to the vertebra being segmented and where the
  next one is. The rest (chain, labels, training samples, evaluation) is combine.py's.

  Labels are class-agnostic: the most superior vertebra in the scan is 1 and every vertebra below it is one more; the
  ground truth is renumbered the same way. Nothing is called C1, C2, ...: the model has to find, separate and order the
  vertebrae, not recognise a level from its shape. (The head's target is one binary vertebra mask per window; the
  numbers come from the order of the chain.)

  Vertebra head (VertebraHead, ~1.4 M parameters) on a 128^3 window (1.5 mm) around the current centroid estimate C_i:
  a small decoder over the outputs of the frozen decoder's last HEAD_STAGES stages (1/8, 1/4, 1/2 and full
  resolution). Every head stage gets, at its resolution:
    - the frozen decoder features of that stage
    - the head's own features from the stage below (upsampled)
    - a Gaussian heatmap of C_i
    - the cosine similarity of each voxel's frozen features with the features at C_i
    - the mask of the previous (upper) vertebra
    - the distance from that mask (0 inside, 1 at >= MAX_DIST_MM)
    - at full resolution also TotalSegmentator's vertebra probability (1 - P(background))
  Two heads on its last features:
    - segmentation head: P(voxel is part of vertebra i)
    - position head: a heatmap of the NEXT vertebra's centroid; its soft-argmax gives C_{i+1}^pred (= C_i + dC_i)

  Inference, per scan (as combine.py, except that the chain runs on the volume padded with CHAIN_PAD air voxels on every
  side, so a window is never pushed inside the scan at its border: outside the scan is air, as in training; combine.py
  lost 62 % of its gap to zero-shot at the bottom of the scan because of that mismatch):
    0. TotalSegmentator -> 27-class probabilities; start C_1 = centroid of the most superior piece it found (any level,
       >= MIN_VERT_VOX voxels; the next pieces are tried if no vertebra is found there)
    for i = 1, 2, ...:
    1. window at C_i -> mask M_i (voxels with P >= 0.5) and C_{i+1}^pred
    2. stop if M_i is small (< MIN_VERT_VOX) or mostly a vertebra already segmented
    3. stop if C_{i+1}^pred is outside the scan; otherwise provisional pass at C_{i+1}^pred (previous mask = M_i)
       -> provisional mask; stop if it is empty; C_{i+1} = ALPHA * centroid(provisional) + (1 - ALPHA) * C_{i+1}^pred
  Outputs (class-agnostic: 1 = top vertebra, numbered by centroid from the top):
    zero_shot   TotalSegmentator alone: every level it found is one vertebra
    chain       the chain vertebrae only
    sequential  the chain + the TotalSegmentator vertebrae the chain missed (e.g. below where it stopped). Per level of
                TotalSegmentator: a connected piece the chain covers by more than COVER_FRAC is decided by the chain;
                untouched pieces join the chain vertebra that holds most of that level, or are a vertebra of their own
                when the chain holds (almost) none of it.

Training (teacher forcing, BATCH windows per iteration)
  Top cut (P_CUT of the windows): the scan is made to start lower, at a height drawn uniformly between the centroid of a
  random vertebra (C1 to the lowest one, each equally likely) and the centroid of the vertebra above it (for C1: its
  highest voxel). So every level can be the top, and the top can be a vertebra cut through, a cut near the disc or a
  remnant of the vertebra above. Above the cut: air (outside the scan), no labels. In P_CLAMP_CUT of these windows the
  window ends at the cut (as a window at the top of a scan does at inference); in P_CUT_TOP of them it is centred on the
  top visible vertebra (where a chain starts). Vertebrae with < MIN_VERT_VOX visible voxels do not count, the rest are
  renumbered from the top.
  A window around a random visible vertebra i: query = centroid of its visible part + noise (sd JITTER_MM, or
  BIG_JITTER_MM in P_BIG_JITTER of the cases, as for a provisional pass); the window is off-centre in P_OFFCENTRE of the
  cases (as at the scan border); previous mask = vertebra i-1 (its visible part), missing in P_NO_PREV of the cases
  (P_NO_PREV_CUT when the cut goes through it: the chain may start below a remnant TotalSegmentator did not find) and
  dilated / eroded by one voxel in P_DILATE / P_ERODE (own predictions at inference are not perfect). Targets: mask of
  vertebra i (BCE + Dice); centroid of vertebra i+1 when there is one (KL to a Gaussian + L1 of the soft-argmax).
  Augmentation: rotation, scaling, left-right mirroring, intensity. Encoder and decoder of TotalSegmentator get no
  gradient (only the head is trained).

Data: prepare.py of ../prepare (0.7 mm, layout I-P-L, HU clipped to [-200, 1800]), resampled here to 1.5 mm with
nnU-Net's resampling and normalised like TotalSegmentator (clip -96..1514 HU, mean 367.3, sd 320.9); cached in
<out>/cache_1.5mm (labels stored in TotalSegmentator's numbering, renumbered class-agnostic when loaded). Input = the
whole CT (no bone mask). Split = split.csv (69 train / 18 val; same studies as Dataset501/502).

Evaluation (val studies, 0.7 mm, after training): zero_shot, chain and sequential on the full scans and on the same
scans cut at CUT_EVAL (cut j: the volume ends halfway between the centroids of vertebra j and j+1, i.e. C1/C2 ... C7/T1).
Ground truth: the vertebrae with >= MIN_VERT_VOX visible voxels at 1.5 mm (~1 cm3, the rule of training), numbered
from the top; a top vertebra with < OPTIONAL_TOP of it visible (a sliver) may be counted or not. Per scan:
  dice_ordered   prediction k vs ground truth k, mean over the ground-truth vertebrae (the class-agnostic labels)
  dice_matched   each ground-truth vertebra vs its one-to-one best match (shape only, numbering ignored)
  n_fail         vertebrae with ordered Dice < FAIL_DICE; n_fail_shape: the same with the matched Dice
  n_shifted      vertebrae found (matched Dice > 0.5) but numbered wrongly; top_ok: vertebra 1 is the top vertebra
  dice_fg, dice_1 .. dice_10 (ordered Dice per position from the top)
-> <out>/<run>/eval/per_study.csv, <out>/<run>/summary.md; predictions (0 background, k = vertebra k from the top) of
the full scans in <out>/<run>/eval/<output>/<study>.nii.gz and of cut j in <out>/<run>/eval/<output>/cut<j>/<study>.nii.gz;
<out>/<run>/eval/cuts.csv: first 0.7 mm slice still in each scan version (for vis.py).

Run (one GPU job at a time on the Spark: GPU memory is system RAM)
  ./run_training.sh                        # Spark only (-s): tmux 'run', 64 GB cap, retries, wandb, email
  RUN_NAME=x ./run_training.sh             # = -s --run-name x
  systemd-run --user --scope -p MemoryMax=64G -p MemorySwapMax=0 uv run frozen_head.py -s     # by hand
  uv run frozen_head.py -c   # paths of the cluster (CLUSTER_* below); no flag = same as -c
Running the same command again resumes from <out>/<run>/checkpoint_latest.pth (and the same wandb run); once training
is finished it only redoes the evaluation. wandb: project 'segmentation', run name = --run-name (WANDB_MODE=offline /
disabled work as usual; a wandb problem never stops the run). Time on the GB10: ~1.0 s / iteration -> ~7.5 h with the
quick checks, peak 15 GB; final evaluation (18 scans x 8 versions) ~5 min.

Resolution ceiling (measured 2026-12-10): ground truth sent to 1.5 mm and back scores C1-T1 Dice 0.930-0.941 against
itself, so no 1.5 mm output can do better on mean Dice; zero-shot TotalSegmentator is at 0.91-0.93. Look at failing
vertebrae, n_shifted and top_ok.
"""
import argparse
import copy
import csv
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

TS_MODEL = ('Dataset292_TotalSegmentator_part2_vertebrae_1532subj/'
            'nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth')
# Paths on the DGX Spark, used with -s / --spark (out = the same folder as combine.py: the 1.5 mm cache is shared).
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
SPARK_AGG = os.path.join(SPARK_DATA, 'segmentation/agg_data')
SPARK_TS = os.path.join(SPARK_DATA, 'totalsegmentator_weights', TS_MODEL)
SPARK_OUT = os.path.join(SPARK_DATA, 'segmentation/experiment1')
# Paths on the cluster, used with -c / --cluster (edit to where the weights are copied there).
CLUSTER_DATA = '/vast/s222440401'
CLUSTER_AGG = os.path.join(CLUSTER_DATA, 'agg_data')
CLUSTER_TS = os.path.join(CLUSTER_DATA, 'totalsegmentator_weights', TS_MODEL)
CLUSTER_OUT = os.path.join(CLUSTER_DATA, 'segmentation/experiment1')
SPLIT_CSV = os.path.join(HERE, 'split.csv')
RUN = 'frozen_head'                     # default --run-name

# TotalSegmentator part 2 (plans.json of Dataset292)
SRC_SPACING = 0.7                       # mm, prepare.py output
TS_SPACING = 1.5                        # mm
PATCH = 128
N_CLASSES = 27                          # 0 background, 26 = C1 ... 20 = C7, 19 = T1 ... 8 = T12, 7 = L1 ... 1 = sacrum
CT_CLIP = (-96.0, 1514.0)
CT_MEAN, CT_STD = 367.32929817099546, 320.8587389393513
AIR = (CT_CLIP[0] - CT_MEAN) / CT_STD   # normalised value used outside the scan

# Training
EPOCHS = 200
ITERS_PER_EPOCH = 250
BATCH = 4                       # windows (one vertebra each) per iteration
LR = 1e-2                       # SGD, Nesterov, poly decay (nnU-Net)
MOMENTUM = 0.99
WEIGHT_DECAY = 3e-5
GRAD_CLIP = 12.0
POS_WEIGHT = 1.0
P_ROTATE, MAX_ROTATE_DEG = 0.3, 20.0
P_SCALE, SCALE_RANGE = 0.3, (0.8, 1.25)
P_MIRROR = 0.5                  # left-right
P_OFFCENTRE, MAX_OFFCENTRE = 0.5, 24     # voxels; windows are shifted at the scan border at inference
JITTER_MM, BIG_JITTER_MM, P_BIG_JITTER = 3.0, 8.0, 0.25
P_NO_PREV = 0.15
P_DILATE, P_ERODE = 0.25, 0.25
P_CUT = 0.5                     # windows from a scan made to start lower (top cut, see choose_cut)
P_CUT_TOP = 0.5                 # of those: centred on the top visible vertebra (where a chain starts)
P_CLAMP_CUT = 0.5               # of those: the window ends at the cut, as a window at the top of a scan at inference
P_NO_PREV_CUT = 0.5             # previous mask missing when the cut goes through the previous vertebra
HEAT_SIGMA_MM = 5.0
MAX_DIST_MM = 60.0
NEXT_SIGMA_MM = 3.0             # width of the position head's target
VAL_EVERY = 10                  # epochs; quick check at 1.5 mm, only logged (no checkpoint selection)
MIN_FREE_GB = 12                # stop (checkpoint saved) when less RAM than this is free
EXIT_LOW_RAM = 75               # exit code of that stop: run_training.sh runs it again after a pause
SEED = 0
WORKERS = 4                     # processes building the 1.5 mm cache

# Inference
MIN_VERT_VOX = 300              # 1.5 mm voxels (~1 cm3): smaller = no vertebra (predictions, training, ground truth)
MAX_VERTEBRAE = 30
START_TRIES = 3
ALPHA = 0.5                     # C_{i+1} = ALPHA * provisional-mask centroid + (1 - ALPHA) * predicted centroid
COVER_FRAC = 0.1                # a TotalSegmentator piece touched by the chain more than this is decided by the chain
CHAIN_PAD = PATCH // 2          # air voxels around the volume for the chain: windows stay centred on the query

# Vertebra head
HEAD_STAGES = 4                 # last stages of the frozen decoder the head reads: 1/8, 1/4, 1/2, full resolution
HEAD_WIDTHS = (64, 64, 32, 32)  # channels of the head's stages (coarse -> fine)
N_GUIDES = 3                    # heatmap of the query, previous mask, distance map

# Evaluation
FAIL_DICE = 0.90
OPTIONAL_TOP = 0.25             # a top vertebra of a cut scan with less than this fraction visible may be counted or
                                # not (whichever scores better): a sliver is not clearly "vertebra 1"
CUT_EVAL = range(1, 8)          # cut j: the scan ends halfway between vertebra j and j+1 (C1/C2 ... C7/T1)
N_POSITIONS = 10                # ordered Dice reported per position 1..N_POSITIONS
OUTPUTS = ['zero_shot', 'chain', 'sequential']
VAL_KEYS = [f'val_{o}_{s}{m}' for o in OUTPUTS for s in ('full', 'cut') for m in ('', '_matched')] + ['val_chain_length']


def amp():
    """Mixed precision: bfloat16 on GPUs that have it (Ampere and newer, the GB10), else float16 + loss scaling."""
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


# ----------------------------------------------------------------------------------------------- data
def find_volume(folder, study):
    for ext in ('.nii', '.nii.gz'):
        p = os.path.join(folder, study + ext)
        if os.path.exists(p):
            return p
    return None


def cache_study(job):
    """agg_data study -> <cache>/<study>.npz: normalised CT (float16) and TotalSegmentator labels (uint8) at 1.5 mm,
    axes flipped from prepare.py's I-P-L layout into the orientation TotalSegmentator was trained in
    (axis 0 inferior -> superior)."""
    study, agg, cache = job
    out = os.path.join(cache, study + '.npz')
    if os.path.exists(out):
        return study
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape
    img = nib.load(find_volume(os.path.join(agg, 'images_nii'), study))
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{study}: spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    ct = np.asanyarray(img.dataobj).astype(np.float32)
    seg = np.rint(np.asanyarray(nib.load(find_volume(os.path.join(agg, 'segmentations_nii'), study)).dataobj))
    shape = ct.shape
    new_shape = [int(round(s * SRC_SPACING / TS_SPACING)) for s in shape]
    ct = np.ascontiguousarray(np.flip(ct, (0, 1, 2)))
    seg = np.ascontiguousarray(np.flip(seg.astype(np.int16), (0, 1, 2)))
    spacing = dict(current_spacing=[SRC_SPACING] * 3, new_spacing=[TS_SPACING] * 3, order_z=0, force_separate_z=False)
    ct = resample_data_or_seg_to_shape(ct[None], new_shape, is_seg=False, order=3, **spacing)[0]
    seg = resample_data_or_seg_to_shape(seg[None], new_shape, is_seg=True, order=1, **spacing)[0]
    ct = (np.clip(ct, *CT_CLIP) - CT_MEAN) / CT_STD
    lab = np.where(seg > 0, N_CLASSES - seg, 0).astype(np.uint8)
    tmp = out[:-4] + '.tmp.npz'
    np.savez(tmp, ct=ct.astype(np.float16), lab=lab, shape=np.array(shape))
    os.replace(tmp, out)
    return study


def build_cache(studies, agg, cache):
    os.makedirs(cache, exist_ok=True)
    todo = [s for s in studies if not os.path.exists(os.path.join(cache, s + '.npz'))]
    if not todo:
        return
    print(f'building the 1.5 mm cache for {len(todo)} studies -> {cache}', flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, s in enumerate(ex.map(cache_study, [(s, agg, cache) for s in todo]), 1):
            print(f'  [{i}/{len(todo)}] {s}', flush=True)


def renumber(lab, min_vox):
    """Labels whose numbers run top -> bottom (RSNA levels, or class-agnostic numbers after a cut) -> class-agnostic
    (uint8): pieces with >= min_vox voxels, 1 = most superior, +1 per vertebra downwards; smaller ones -> 0."""
    lab = np.asarray(lab)
    counts = np.bincount(lab.ravel())
    keep = [v for v in range(1, len(counts)) if counts[v] >= min_vox]
    lut = np.zeros(len(counts), np.uint8)
    lut[keep] = np.arange(1, len(keep) + 1)
    return lut[lab]


class Study:
    def __init__(self, study, cache, device):
        d = np.load(os.path.join(cache, study + '.npz'))
        self.id = study
        self.ct = torch.from_numpy(d['ct']).to(device)                     # (D, H, W) float16, normalised
        ts = d['lab'].astype(np.int64)                                     # TotalSegmentator numbering: 26 = C1 (top)
        rsna = np.where(ts > 0, N_CLASSES - ts, 0)                         # RSNA numbering: 1 = C1 (top)
        counts = np.bincount(rsna.ravel())
        self.levels = [r for r in range(1, len(counts)) if counts[r] >= MIN_VERT_VOX]   # RSNA level of vertebra 1, 2..
        lab = renumber(rsna, MIN_VERT_VOX)
        self.lab = torch.from_numpy(lab).to(device)                        # class-agnostic: 1 = top, +1 downwards
        nz = np.nonzero(lab)
        pts, val = np.stack(nz, 1).astype(np.float32), lab[nz]
        self.vox = [pts[val == i] for i in range(1, int(lab.max()) + 1)]   # voxels of every vertebra, top first (CPU)
        self.native_shape = tuple(int(v) for v in d['shape'])              # shape of the 0.7 mm prepared volume


def read_split():
    with open(SPLIT_CSV) as f:
        rows = list(csv.DictReader(f))
    return [r['study_id'] for r in rows if r['split'] == 'train'], [r['study_id'] for r in rows if r['split'] == 'val']


# ----------------------------------------------------------------------------------------------- training samples
def visible(st, top=math.inf):
    """Vertebrae with >= MIN_VERT_VOX voxels at or below axis-0 position `top` (the scan top after a cut; axis 0 runs
    inferior -> superior), top first -> [(label in the study, centroid of the visible part, fraction visible)]."""
    out = []
    for i, v in enumerate(st.vox, 1):
        m = v[:, 0] <= top
        n = int(m.sum())
        if n >= MIN_VERT_VOX:
            out.append((i, v[m].mean(0), n / len(v)))
    return out


def choose_cut(st, rng):
    """Height of a top cut (axis 0, voxels): uniform between the centroid of a random vertebra (each equally likely,
    C1 to the lowest) and the centroid of the vertebra above it (above C1: its highest voxel), so the new top is cut
    through the upper vertebra, near the disc or through the lower one."""
    k = int(rng.integers(len(st.vox)))
    lo = float(st.vox[k][:, 0].mean())
    hi = float(st.vox[k - 1][:, 0].mean()) if k > 0 else float(st.vox[k][:, 0].max())
    return float(rng.uniform(lo, hi))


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


def warp(st, centre, a, mirror, top=math.inf):
    """128^3 window (CT, labels) around `centre` (study voxels), rotated / scaled by `a`, one grid_sample; everything
    above axis-0 position `top` is outside the scan (air, no labels). Also returns to_patch: study voxel coordinates ->
    window voxel coordinates."""
    dev = st.ct.device
    shape = torch.tensor(st.ct.shape, dtype=torch.float32, device=dev)
    a = torch.tensor(a, dtype=torch.float32, device=dev)
    u = torch.arange(PATCH, dtype=torch.float32, device=dev) - (PATCH - 1) / 2
    grid = torch.stack(torch.meshgrid(u, u, u, indexing='ij')).reshape(3, -1)
    src = centre[:, None] + a @ grid                                    # study voxel coordinates of the window voxels
    coords = 2 * src / (shape[:, None] - 1) - 1
    coords = coords.flip(0).T.reshape(1, PATCH, PATCH, PATCH, 3)         # grid_sample wants (x=w, y=h, z=d)
    ct = F.grid_sample((st.ct.float() - AIR)[None, None], coords, mode='bilinear', padding_mode='zeros',
                       align_corners=True)[0, 0] + AIR
    lab = F.grid_sample(st.lab.float()[None, None], coords, mode='nearest', padding_mode='zeros',
                        align_corners=True)[0, 0].long()
    if top < math.inf:
        above = (src[0] > top).reshape(PATCH, PATCH, PATCH)
        ct, lab = ct.masked_fill(above, AIR), lab.masked_fill(above, 0)
    if mirror:
        ct, lab = ct.flip(2), lab.flip(2)
    a_inv = torch.linalg.inv(a)

    def to_patch(x):
        p = a_inv @ (x - centre) + (PATCH - 1) / 2
        if mirror:
            p = torch.stack([p[0], p[1], (PATCH - 1) - p[2]])
        return p
    return ct, lab, to_patch


def corrupt(prev, rng):
    r = rng.random()
    if r < P_DILATE:
        return F.max_pool3d(prev[None, None], 3, 1, 1)[0, 0]
    if r < P_DILATE + P_ERODE:
        return -F.max_pool3d(-prev[None, None], 3, 1, 1)[0, 0]
    return prev


def sample_item(st, rng):
    """(CT, target mask, previous mask, query point, next centroid or None) for one vertebra of one study, the study
    cut at the top in P_CUT of the cases."""
    dev = st.ct.device
    top = choose_cut(st, rng) if rng.random() < P_CUT else math.inf
    vis = visible(st, top)
    if not vis:                                   # cannot happen (the lower half of the chosen vertebra stays): no cut
        top, vis = math.inf, visible(st)
    j = 0 if top < math.inf and rng.random() < P_CUT_TOP else int(rng.integers(len(vis)))
    c, cen, _ = vis[j]
    sd = (BIG_JITTER_MM if rng.random() < P_BIG_JITTER else JITTER_MM) / TS_SPACING
    point = torch.tensor(cen + rng.normal(0, sd, 3), dtype=torch.float32, device=dev)
    offset = rng.uniform(-MAX_OFFCENTRE, MAX_OFFCENTRE, 3) if rng.random() < P_OFFCENTRE else np.zeros(3)
    centre = point + torch.tensor(offset, dtype=torch.float32, device=dev)
    a, mirror = augmentation(rng)
    if top < math.inf and rng.random() < P_CLAMP_CUT:                  # the window ends at the scan top
        reach = (PATCH - 1) / 2 * float(np.linalg.norm(a[0]))
        centre[0] = min(float(centre[0]), top - reach)
    ct, lab, to_patch = warp(st, centre, a, mirror, top)
    target = (lab == c).float()
    prev = torch.zeros_like(target)
    if j > 0:                                                          # the vertebra above (visible part)
        p_drop = P_NO_PREV_CUT if vis[j - 1][2] < 1 else P_NO_PREV
        if rng.random() >= p_drop:
            prev = corrupt((lab == vis[j - 1][0]).float(), rng)
    nxt = None
    if j + 1 < len(vis):                                               # the vertebra below
        nxt = to_patch(torch.tensor(vis[j + 1][1], dtype=torch.float32, device=dev))
        if bool(((nxt < 0) | (nxt > PATCH - 1)).any()):
            nxt = None
    return intensity_aug(ct, rng), target, prev, to_patch(point), nxt


# ----------------------------------------------------------------------------------------------- network
def build_ts_unet():
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    return PlainConvUNet(
        input_channels=1, n_stages=6, features_per_stage=[32, 64, 128, 256, 320, 320], conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * 6, strides=[[1, 1, 1]] + [[2, 2, 2]] * 5, n_conv_per_stage=[2] * 6,
        num_classes=N_CLASSES, n_conv_per_stage_decoder=[2] * 5, conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True}, nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace': True},
        deep_supervision=False)


def query_similarity(feat, heat):
    """Cosine similarity of every voxel's (frozen) encoder features with the features around the query point
    (heatmap-weighted mean): "does this voxel look like the vertebra being segmented?" (Q, 1, d, h, w)."""
    with torch.no_grad():
        f, h = feat.float(), heat.float()
        v = (f * h).sum((2, 3, 4)) / h.sum((2, 3, 4)).clamp_min(1e-6)
        sim = torch.einsum('qcdhw,qc->qdhw', f, v) / (f.norm(dim=1) * v.norm(dim=1)[:, None, None, None]).clamp_min(1e-6)
    return sim[:, None].to(feat.dtype)


def heatmaps(points, shapes, full):
    """Gaussian at each point (full-resolution voxel coordinates, (Q, 3)) on every grid of `shapes` (coarse -> fine;
    `full` = full-resolution side). The width grows on the coarse grids so the peak never falls between voxels."""
    out = []
    for shp in shapes:
        f = full / shp[0]
        sig = max(HEAT_SIGMA_MM / TS_SPACING / f, 0.75)
        pc = (points + 0.5) / f - 0.5
        g = [torch.exp(-(torch.arange(n, device=points.device, dtype=torch.float32)[None] - pc[:, d:d + 1]) ** 2
                       / (2 * sig ** 2)) for d, n in enumerate(shp)]
        out.append((g[0][:, :, None, None] * g[1][:, None, :, None] * g[2][:, None, None, :])[:, None])
    return out


def distance_map(prev):
    """Distance (chessboard, voxels) from the previous-vertebra mask, / MAX_DIST: 0 inside, 1 at >= MAX_DIST_MM or
    when there is no previous vertebra. (Q, 1, D, H, W)."""
    steps = int(round(MAX_DIST_MM / TS_SPACING))
    with torch.no_grad():
        cur = prev > 0.5
        d = torch.where(cur, 0.0, float(steps))
        for k in range(1, steps + 1):
            cur = F.max_pool3d(cur.float(), 3, 1, 1) > 0
            d = torch.where(cur & (d > k), float(k), d)
    return d / steps


def guides(points, prev, shapes):
    """Per head stage (coarse -> fine, grids `shapes`): (Q, N_GUIDES, d, h, w) = [heatmap of the query, previous mask,
    distance map]."""
    full = prev.shape[2]
    dist = distance_map(prev)
    out = []
    for h in heatmaps(points, shapes, full):
        f = full // h.shape[2]
        pm, dm = (F.avg_pool3d(prev, f), F.avg_pool3d(dist, f)) if f > 1 else (prev, dist)
        out.append(torch.cat([h, pm, dm], 1))
    return out


class Decoder(nn.Module):
    """A copy of TotalSegmentator's decoder (without its link to the encoder): every stage's output and the 27-class
    logits."""

    def __init__(self, ts_decoder):
        super().__init__()
        self.transpconvs = copy.deepcopy(ts_decoder.transpconvs)
        self.stages = copy.deepcopy(ts_decoder.stages)
        self.head = copy.deepcopy(ts_decoder.seg_layers[-1])

    def stage_outputs(self, skips):
        x, outs = skips[-1], []
        for s, stage in enumerate(self.stages):
            x = stage(torch.cat([self.transpconvs[s](x), skips[-(s + 2)]], 1))
            outs.append(x)
        return outs

    def forward(self, skips):
        return self.head(self.stage_outputs(skips)[-1])


def conv_block(cin, cout):
    """Two 3x3x3 convolutions with InstanceNorm and LeakyReLU, as nnU-Net's stages."""
    layers = []
    for c in (cin, cout):
        layers += [nn.Conv3d(c, cout, 3, padding=1), nn.InstanceNorm3d(cout, eps=1e-5, affine=True),
                   nn.LeakyReLU(0.01, inplace=True)]
    return nn.Sequential(*layers)


class VertebraHead(nn.Module):
    """Small decoder on the frozen decoder's last stages (coarse -> fine), see the module doc. -> (segmentation logits,
    next-centroid logits), both (Q, D, H, W)."""

    def __init__(self, frozen_channels, widths):
        super().__init__()
        self.blocks, self.ups = nn.ModuleList(), nn.ModuleList()
        prev = 0
        for k, (cf, w) in enumerate(zip(frozen_channels, widths)):
            extra = N_GUIDES + 1 + (1 if k == len(widths) - 1 else 0)
            if k:
                self.ups.append(nn.ConvTranspose3d(prev, prev, 2, 2))
            self.blocks.append(conv_block(cf + prev + extra, w))
            prev = w
        self.mask = nn.Conv3d(prev, 1, 1)
        nn.init.constant_(self.mask.bias, -4.0)        # one vertebra is ~2 % of a window
        self.pos = nn.Sequential(nn.Conv3d(prev, 16, 3, padding=1), nn.LeakyReLU(0.01, inplace=True),
                                 nn.Conv3d(16, 1, 1))

    def forward(self, feats, p_vert, guide_maps):
        x = None
        for k, (f, g) in enumerate(zip(feats, guide_maps)):
            g = g.to(f.dtype)
            parts = [f, g, query_similarity(f, g[:, :1]).to(f.dtype)]
            if x is not None:
                parts.insert(1, self.ups[k - 1](x))
            if k == len(feats) - 1:
                parts.append(p_vert.to(f.dtype))
            x = self.blocks[k](torch.cat(parts, 1))
        return self.mask(x)[:, 0], self.pos(x)[:, 0]


class FrozenHeadNet(nn.Module):
    def __init__(self, ts_checkpoint):
        super().__init__()
        unet = build_ts_unet()
        unet.load_state_dict(torch.load(ts_checkpoint, map_location='cpu', weights_only=False)['network_weights'])
        self.encoder = unet.encoder
        self.ts_decoder = Decoder(unet.decoder)                       # TotalSegmentator's own decoder, frozen
        for p in list(self.encoder.parameters()) + list(self.ts_decoder.parameters()):
            p.requires_grad_(False)
        chans = [stage.output_channels for stage in self.ts_decoder.stages][-HEAD_STAGES:]
        self.head = VertebraHead(chans, HEAD_WIDTHS)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        self.ts_decoder.eval()
        return self

    def encode(self, x):
        with torch.no_grad():
            return self.encoder(x)

    @torch.no_grad()
    def frozen(self, x):
        """Frozen TotalSegmentator on windows x (Q, 1, D, H, W) -> (outputs of the decoder's last HEAD_STAGES stages,
        coarse -> fine; vertebra probability 1 - P(background), (Q, 1, D, H, W))."""
        outs = self.ts_decoder.stage_outputs(self.encoder(x))
        logits = self.ts_decoder.head(outs[-1])
        return outs[-HEAD_STAGES:], 1 - torch.softmax(logits.float(), 1)[:, :1]

    def vertebra(self, feats, p_vert, points, prev):
        """-> (segmentation logits, next-centroid logits), both (Q, D, H, W)."""
        return self.head(feats, p_vert, guides(points, prev, [f.shape[2:] for f in feats]))

    def trainable_state(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith('head.')}

    def load_trainable(self, state):
        """Checkpoints hold only the head (the frozen parts always come from the TotalSegmentator weights)."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad = [k for k in missing if k.startswith('head.')] + list(unexpected)
        if bad:
            raise RuntimeError(f'checkpoint does not match the network: {bad[:5]}')


def soft_argmax(logits):
    """(Q, D, H, W) logits -> (Q, 3) expected voxel position under the spatial softmax."""
    q, d, h, w = logits.shape
    p = torch.softmax(logits.reshape(q, -1).float(), 1).reshape(q, d, h, w)
    ar = [torch.arange(n, device=logits.device, dtype=torch.float32) for n in (d, h, w)]
    return torch.stack([(p.sum((2, 3)) * ar[0]).sum(1), (p.sum((1, 3)) * ar[1]).sum(1),
                        (p.sum((1, 2)) * ar[2]).sum(1)], 1)


# ----------------------------------------------------------------------------------------------- loss
def train_step(model, items):
    ct = torch.stack([it[0] for it in items])[:, None]
    target = torch.stack([it[1] for it in items])
    prev = torch.stack([it[2] for it in items])[:, None]
    pts = torch.stack([it[3] for it in items])
    with torch.autocast('cuda', dtype=amp()):
        feats, p_vert = model.frozen(ct)
        seg, pos = model.vertebra(feats, p_vert, pts, prev)
    seg, pos = seg.float(), pos.float()
    q = torch.sigmoid(seg)
    dims = (1, 2, 3)
    dice = (2 * (q * target).sum(dims) + 1) / (q.sum(dims) + target.sum(dims) + 1)
    loss_m = F.binary_cross_entropy_with_logits(seg, target) + (1 - dice).mean()
    hard = q > 0.5
    stats = {'mask': loss_m.item(), 'position': float('nan'), 'dice': float(
        ((2 * (hard & (target > 0)).sum(dims)) / (hard.sum(dims) + target.sum(dims)).clamp_min(1)).mean()),
        'next_err_mm': float('nan')}
    loss = loss_m
    has = [k for k, it in enumerate(items) if it[4] is not None]
    if has:
        nxt = torch.stack([items[k][4] for k in has])
        lg = pos[has]
        ar = torch.arange(PATCH, device=lg.device, dtype=torch.float32)
        sig = NEXT_SIGMA_MM / TS_SPACING
        g = [torch.exp(-(ar[None] - nxt[:, d:d + 1]) ** 2 / (2 * sig ** 2)) for d in range(3)]
        t = (g[0][:, :, None, None] * g[1][:, None, :, None] * g[2][:, None, None, :]).reshape(len(has), -1)
        t = t / t.sum(1, keepdim=True)
        logp = torch.log_softmax(lg.reshape(len(has), -1), 1)
        kl = (t * (torch.log(t.clamp_min(1e-12)) - logp)).sum(1).mean()
        err = soft_argmax(lg) - nxt
        loss_p = kl + err.abs().sum(1).mean() / 10
        loss = loss + POS_WEIGHT * loss_p
        stats.update(position=loss_p.item(), next_err_mm=err.detach().norm(dim=1).mean().item() * TS_SPACING)
    return loss, stats


# ----------------------------------------------------------------------------------------------- inference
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


def ts_probs(model, ctp):
    """Frozen TotalSegmentator, sliding window -> (27, D, H, W) probabilities."""
    pshape = ctp.shape
    gauss = gaussian_weights(ctp.device)
    acc = torch.zeros((N_CLASSES,) + tuple(pshape), device=ctp.device)
    wsum = torch.zeros(pshape, device=ctp.device)
    for z in window_starts(pshape[0]):
        for y in window_starts(pshape[1]):
            for x in window_starts(pshape[2]):
                sl = (slice(z, z + PATCH), slice(y, y + PATCH), slice(x, x + PATCH))
                with torch.autocast('cuda', dtype=amp()):
                    out = model.ts_decoder(model.encode(ctp[sl][None, None]))[0].float()
                acc[(slice(None),) + sl] += out * gauss
                wsum[sl] += gauss
    return torch.softmax(acc / wsum, 0)


def level_pieces(lab):
    """Per TotalSegmentator level present in the label map: (level, bounding box, connected pieces inside the box,
    number of pieces)."""
    for c, box in enumerate(ndimage.find_objects(lab), 1):
        if box is not None:
            comp, n = ndimage.label(lab[box] == c, structure=np.ones((3, 3, 3), bool))
            yield c, box, comp, n


def start_points(p_ts):
    """Centroids of all pieces (connected, per level, >= MIN_VERT_VOX voxels) TotalSegmentator found, most superior
    first. The level itself is not used."""
    lab = p_ts.argmax(0).to(torch.uint8).cpu().numpy()
    cands = []
    for c, box, comp, n in level_pieces(lab):
        sizes = np.bincount(comp.ravel(), minlength=n + 1)
        big = [k for k in range(1, n + 1) if sizes[k] >= MIN_VERT_VOX]
        if big:
            off = np.array([s.start for s in box], dtype=np.float64)
            cands += [np.array(p) + off for p in ndimage.center_of_mass(np.ones(comp.shape), comp, big)]
    return sorted(cands, key=lambda c: -c[0])                     # axis 0 runs inferior -> superior


def vertebra_pass(model, ctp, point, prev_full):
    """One window at `point` (volume voxels) -> (window slices, P(vertebra) in the window, next centroid estimate)."""
    pshape = ctp.shape
    start = [min(max(int(round(float(point[d]))) - PATCH // 2, 0), pshape[d] - PATCH) for d in range(3)]
    sl = tuple(slice(s, s + PATCH) for s in start)
    off = torch.tensor(start, dtype=torch.float32, device=ctp.device)
    with torch.autocast('cuda', dtype=amp()):
        feats, p_vert = model.frozen(ctp[sl][None, None])
        seg, pos = model.vertebra(feats, p_vert, (point - off)[None], prev_full[sl][None, None].float())
    return sl, torch.sigmoid(seg.float())[0], soft_argmax(pos.float())[0] + off


def follow(model, ctp, start, lo, hi):
    """The chain from `start` downwards in volume ctp (the scan padded with air); lo, hi: first and last voxel of the scan
    in it (a next centroid outside them ends the chain). -> (vertebrae [{sl, centroid}], owner map (-1 = none), P of the
    owner)."""
    pshape = ctp.shape
    dev = ctp.device
    owner = torch.full(pshape, -1, dtype=torch.int16, device=dev)
    best = torch.zeros(pshape, device=dev)
    prev = torch.zeros(pshape, dtype=torch.bool, device=dev)
    chain = []
    c = torch.tensor(start, dtype=torch.float32, device=dev)
    for i in range(MAX_VERTEBRAE):
        sl, q, nxt = vertebra_pass(model, ctp, c, prev)
        m = q >= 0.5
        n = int(m.sum())
        if n < MIN_VERT_VOX or int((m & (owner[sl] >= 0)).sum()) > 0.5 * n:
            break
        o, b = owner[sl], best[sl]                                 # views
        claim = m & (q > b)
        o[claim] = i
        b[claim] = q[claim]
        off = torch.tensor([s.start for s in sl], dtype=torch.float32, device=dev)
        chain.append({'sl': sl, 'centroid': torch.nonzero(m).float().mean(0) + off})
        prev = torch.zeros_like(prev)
        prev[sl] = m
        if bool(((nxt < lo) | (nxt > hi)).any()):
            break
        sl2, q2, _ = vertebra_pass(model, ctp, nxt, prev)          # provisional mask of the next vertebra
        m2 = (q2 >= 0.5) & ~prev[sl2]
        if int(m2.sum()) < MIN_VERT_VOX:
            break
        off2 = torch.tensor([s.start for s in sl2], dtype=torch.float32, device=dev)
        c = ALPHA * (torch.nonzero(m2).float().mean(0) + off2) + (1 - ALPHA) * nxt
    return chain, owner, best


def top_first(p):
    """(1 + N, D, H, W) probabilities (channel 0 background, the others one vertebra each) -> class-agnostic: the
    vertebra channels ordered by the centroid of the voxels where they win, most superior first; channels winning
    < MIN_VERT_VOX voxels are left out (their voxels go to the next best channel)."""
    lab = p.argmax(0)
    keys = []
    for k in range(1, p.shape[0]):
        idx = torch.nonzero(lab == k)
        if len(idx) >= MIN_VERT_VOX:
            keys.append((-float(idx[:, 0].float().mean()), k))        # axis 0 runs inferior -> superior
    return p[[0] + [k for _, k in sorted(keys)]]


def chain_instances(owner, best, n_chain):
    """chain: the chain vertebrae only (P of the owning vertebra, background elsewhere)."""
    out = torch.zeros((1 + n_chain,) + tuple(owner.shape), device=owner.device)
    out[0] = 1
    for k in range(n_chain):
        r = owner == k
        out[0][r] = 1 - best[r]
        out[1 + k][r] = best[r]
    return top_first(out)


def sequential_instances(p_ts, owner, best, n_chain):
    """sequential: the chain + what TotalSegmentator found outside it (see the module doc)."""
    lab = p_ts.argmax(0).to(torch.uint8).cpu().numpy()
    own = owner.cpu().numpy()
    owned = own >= 0
    covered = owned.copy()                       # voxels decided by the chain
    target, n_new = {}, 0                        # TotalSegmentator level -> output channel (0 = background)
    for c, box, comp, n in level_pieces(lab):
        o = owned[box]
        m = comp > 0
        tot = np.bincount(comp.ravel(), minlength=n + 1)
        cov = np.bincount(comp.ravel(), weights=o.ravel(), minlength=n + 1)
        touched = cov > COVER_FRAC * tot
        touched[0] = False
        covered[box] |= touched[comp]
        held = own[box][m & o]
        if len(held) > COVER_FRAC * m.sum():
            target[c] = 1 + int(np.bincount(held).argmax())
        elif int((m & ~touched[comp] & ~o).sum()) >= MIN_VERT_VOX:
            n_new += 1
            target[c] = n_chain + n_new
    decided = torch.from_numpy(covered).to(p_ts.device)
    out = torch.zeros((1 + n_chain + n_new,) + tuple(p_ts.shape[1:]), device=p_ts.device)
    out[0] = p_ts[0].masked_fill(decided, 1.0)
    for c in range(1, N_CLASSES):
        out[target.get(c, 0)] += p_ts[c].masked_fill(decided, 0.0)
    for k in range(n_chain):
        r = owner == k
        out[0][r] = 1 - best[r]
        out[1 + k][r] = best[r]
    return top_first(out)


@torch.no_grad()
def predict(model, ct):
    """ct (D, H, W) normalised at 1.5 mm in TotalSegmentator orientation -> ({output: (1 + N, D, H, W) probabilities,
    channel k = vertebra k from the top}, info). Outputs: zero_shot, chain, sequential."""
    shape = ct.shape
    pad = [max(PATCH - s, 0) for s in shape]
    lo = [p // 2 for p in pad]
    ctp = F.pad(ct.float(), (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]), value=AIR)
    p_ts = ts_probs(model, ctp)
    m = CHAIN_PAD                                                  # the chain sees air around the scan, as in training
    ctq = F.pad(ctp, (m,) * 6, value=AIR)
    first = torch.full((3,), float(m), device=ctp.device)          # the scan inside ctq: first .. last voxel
    last = first + torch.tensor(ctp.shape, dtype=torch.float32, device=ctp.device) - 1
    chain, owner, best = [], None, None
    for start in start_points(p_ts)[:START_TRIES]:
        chain, owner, best = follow(model, ctq, np.asarray(start) + m, first, last)
        if chain:
            break
    if chain:
        inner = tuple(slice(m, m + n) for n in ctp.shape)
        owner, best = owner[inner], best[inner]
    outs = {'zero_shot': top_first(p_ts)}
    if chain:
        outs['chain'] = chain_instances(owner, best, len(chain))
        outs['sequential'] = sequential_instances(p_ts, owner, best, len(chain))
    else:
        outs['chain'] = torch.ones((1,) + tuple(ctp.shape), device=ctp.device)
        outs['sequential'] = outs['zero_shot']
    crop = (slice(None),) + tuple(slice(lo[d], lo[d] + shape[d]) for d in range(3))
    return {k: v[crop] for k, v in outs.items()}, {'chain': len(chain)}


def to_native(p, native_shape, full_d=None):
    """(1 + N, d, h, w) class-agnostic probabilities at 1.5 mm in TotalSegmentator orientation -> labels (uint8,
    0 = background, k = vertebra k from the top) on the 0.7 mm grid of the prepared volume. A scan cut at the top is
    first padded back to full_d slices with background; then axes flipped back, every channel upsampled (trilinear),
    running argmax."""
    if full_d is not None and full_d > p.shape[1]:
        pad = torch.zeros((p.shape[0], full_d - p.shape[1]) + tuple(p.shape[2:]), device=p.device)
        pad[0] = 1
        p = torch.cat([p, pad], 1)                                 # axis 0 runs inferior -> superior: cut = the end
    p = p.flip((1, 2, 3))
    best = torch.full(native_shape, -1.0, device=p.device)
    arg = torch.zeros(native_shape, dtype=torch.uint8, device=p.device)
    for c in range(p.shape[0]):
        u = F.interpolate(p[c][None, None], size=native_shape, mode='trilinear', align_corners=False)[0, 0]
        m = u > best
        best[m] = u[m]
        arg[m] = c
    return arg.cpu().numpy()


# ----------------------------------------------------------------------------------------------- scoring
def score(pred, gt, optional_top=False):
    """Class-agnostic scores of one scan; pred, gt: 0 = background, k = vertebra k from the top. optional_top: the top
    ground-truth vertebra is a sliver (see OPTIONAL_TOP); it is also scored without it (and without the predicted
    vertebrae lying mostly on it), and the better ordered Dice is kept (top_dropped = 1)."""
    row, cm = _score(pred, gt)
    row.update(top_optional=int(optional_top), top_dropped=0)
    if optional_top and cm.shape[0] > 2:
        p = cm.sum(0)
        on_top = [k for k in range(1, cm.shape[1]) if cm[1, k] > 0.5 * p[k]]       # predicted vertebrae on the sliver
        lut = np.zeros(cm.shape[1], np.uint8)
        rest = [k for k in range(1, cm.shape[1]) if k not in on_top]
        lut[rest] = np.arange(1, len(rest) + 1)
        row2, _ = _score(lut[pred], np.where(gt > 1, gt - 1, 0).astype(np.uint8))
        if row2['dice_ordered'] > row['dice_ordered']:
            row = {**row2, 'top_optional': 1, 'top_dropped': 1}
    return row


def _score(pred, gt):
    kg, kp = int(gt.max()), int(pred.max())
    cm = np.bincount(gt.astype(np.int64).ravel() * (kp + 1) + pred.ravel(),
                     minlength=(kg + 1) * (kp + 1)).reshape(kg + 1, kp + 1)
    g, p = cm.sum(1), cm.sum(0)
    dice = 2 * cm[1:, 1:] / np.maximum(g[1:, None] + p[None, 1:], 1)          # (ground truth, prediction)
    ordered = np.array([dice[i, i] if i < kp else 0.0 for i in range(kg)])
    matched, shifted = np.zeros(kg), 0
    if kg and kp:
        r, c = linear_sum_assignment(-dice)
        matched[r] = dice[r, c]
        shifted = int(((dice[r, c] > 0.5) & (r != c)).sum())
    row = {'n_gt': kg, 'n_pred': kp,
           'dice_ordered': float(ordered.mean()) if kg else np.nan,
           'dice_matched': float(matched.mean()) if kg else np.nan,
           'dice_fg': 2 * cm[1:, 1:].sum() / max(g[1:].sum() + p[1:].sum(), 1),
           'n_fail': int((ordered < FAIL_DICE).sum()),
           'n_fail_shape': int((matched < FAIL_DICE).sum()),
           'n_shifted': shifted,
           'top_ok': int(kg > 0 and kp > 0 and dice[0, 0] > 0.5)}
    for i in range(N_POSITIONS):
        row[f'dice_{i + 1}'] = float(ordered[i]) if i < kg else np.nan
    return row, cm


def scan_versions(st):
    """[(cut j, index of the last 1.5 mm slice kept or None)]: the full scan (j = 0) and every evaluation cut j the scan
    allows: the volume ends halfway between the centroids of vertebra j and j + 1."""
    out = [(0, None)]
    for j in CUT_EVAL:
        if j < len(st.vox):
            out.append((j, int(math.floor((st.vox[j - 1][:, 0].mean() + st.vox[j][:, 0].mean()) / 2))))
    return out


def native_first_kept(top, d_ts, n0):
    """First 0.7 mm slice (prepared layout: axis 0 runs superior -> inferior) still in a scan that ends after 1.5 mm
    slice `top` (nnU-Net's resampling puts 1.5 mm slice o at flipped 0.7 mm position (o + 0.5) * n0 / d_ts - 0.5)."""
    return min(max(int(math.ceil(n0 - 0.5 - (top + 1) * n0 / d_ts)), 0), n0)


def kept_vertebrae(st, top):
    """Vertebrae (study numbers 1..) that count in a scan version: >= MIN_VERT_VOX visible voxels at 1.5 mm, the rule of
    training (deciding it at 0.7 mm would count a ~1 cm3 remnant differently and shift every number); and whether the
    top one is a sliver (< OPTIONAL_TOP of it visible)."""
    lab = st.lab if top is None else st.lab[:top + 1]
    counts = torch.bincount(lab.flatten().long(), minlength=len(st.vox) + 1).cpu().numpy()
    kept = [i for i in range(1, len(st.vox) + 1) if counts[i] >= MIN_VERT_VOX]
    return kept, bool(kept) and counts[kept[0]] < OPTIONAL_TOP * len(st.vox[kept[0] - 1])


def truth_15(st, top):
    """Ground truth at 1.5 mm for a scan version (numbered from the top) + optional-top flag."""
    kept, optional = kept_vertebrae(st, top)
    lut = np.zeros(len(st.vox) + 1, np.uint8)
    lut[kept] = np.arange(1, len(kept) + 1)
    return lut[(st.lab if top is None else st.lab[:top + 1]).cpu().numpy()], optional


def native_truth(st, levels, top):
    """Ground truth on the 0.7 mm grid for a scan version (vertebrae as kept_vertebrae, numbered from the top; voxels
    above the cut -> 0) + optional-top flag. levels: the RSNA label map (1 = C1)."""
    kept, optional = kept_vertebrae(st, top)
    lut = np.zeros(256, np.uint8)
    lut[[st.levels[i - 1] for i in kept]] = np.arange(1, len(kept) + 1)
    gt = lut[levels]
    if top is not None:
        gt[:native_first_kept(top, st.ct.shape[0], st.native_shape[0])] = 0
    return gt, optional


def quick_val(model, val):
    """Monitoring at 1.5 mm (ground truth = the cached labels): ordered and matched Dice per output on the full val
    scans and on every scan cut once (the cuts in turn), mean chain length."""
    model.eval()
    res, lens = defaultdict(list), []
    for n, st in enumerate(val):
        versions = scan_versions(st)
        pick = versions[:1] + ([versions[1 + n % (len(versions) - 1)]] if len(versions) > 1 else [])
        for j, top in pick:
            gt, optional = truth_15(st, top)
            outs, info = predict(model, st.ct if top is None else st.ct[:top + 1])
            lens.append(info['chain'])
            scan = 'full' if j == 0 else 'cut'
            for name, p in outs.items():
                r = score(p.argmax(0).to(torch.uint8).cpu().numpy(), gt, optional)
                res[f'val_{name}_{scan}'].append(r['dice_ordered'])
                res[f'val_{name}_{scan}_matched'].append(r['dice_matched'])
    model.train()
    out = {k: float(np.nanmean(v)) for k, v in res.items()}
    out['val_chain_length'] = float(np.mean(lens))
    return out


def prediction_path(out_dir, output, study, cut):
    """<out_dir>/<output>/<study>.nii.gz (full scan) or <out_dir>/<output>/cut<j>/<study>.nii.gz (cut j)."""
    folder = os.path.join(out_dir, output) if cut == 0 else os.path.join(out_dir, output, f'cut{cut}')
    return os.path.join(folder, study + '.nii.gz')


def evaluate(model, val, agg, out_dir):
    model.eval()
    rows, cuts = [], []
    for i, st in enumerate(val, 1):
        t0 = time.time()
        gt_nii = nib.load(find_volume(os.path.join(agg, 'segmentations_nii'), st.id))
        levels = np.rint(np.asanyarray(gt_nii.dataobj)).astype(np.uint8)          # RSNA numbering: 1 = C1 (top)
        assert levels.shape == st.native_shape, (st.id, levels.shape, st.native_shape)
        mine = []
        for j, top in scan_versions(st):
            outs, info = predict(model, st.ct if top is None else st.ct[:top + 1])
            first = 0 if top is None else native_first_kept(top, st.ct.shape[0], st.native_shape[0])
            gt, optional = native_truth(st, levels, top)
            for name in OUTPUTS:
                pred = to_native(outs[name], st.native_shape, st.ct.shape[0])
                pred[:first] = 0
                path = prediction_path(out_dir, name, st.id, j)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                nib.save(nib.Nifti1Image(pred, gt_nii.affine), path)
                mine.append({'study_id': st.id, 'cut': j, 'output': name, 'chain': info['chain'], **score(pred, gt, optional)})
            cuts.append({'study_id': st.id, 'cut': j, 'first_slice': first})
        rows += mine
        msg = []
        for name in OUTPUTS:
            full = [r for r in mine if r['output'] == name and r['cut'] == 0][0]
            cut = [r['dice_ordered'] for r in mine if r['output'] == name and r['cut'] > 0]
            msg.append(f'{name} {full["dice_ordered"]:.3f}/{full["n_fail"]} cut {np.mean(cut) if cut else np.nan:.3f}')
        print(f'  [{i}/{len(val)}] {st.id}  ordered Dice / failing vertebrae (full scan), mean ordered Dice of the cut '
              f'scans: ' + '  '.join(msg) + f'  chain {mine[0]["chain"]}  ({time.time() - t0:.0f} s)', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'per_study.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, 'cuts.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['study_id', 'cut', 'first_slice'])
        w.writeheader()
        w.writerows(cuts)


def write_summary(run_dir):
    """<run_dir>/summary.md: means per output on the full and on the cut scans, ordered Dice per cut, paired
    differences. Returns the main numbers (for wandb)."""
    import pandas as pd
    f = os.path.join(run_dir, 'eval', 'per_study.csv')
    if not os.path.exists(f):
        return {}
    df = pd.read_csv(f)
    df['scan'] = np.where(df['cut'] == 0, 'full', 'cut')
    df['wrong_count'] = (df['n_pred'] != df['n_gt']).astype(int)
    n = df['study_id'].nunique()
    n_cut = len(df[(df['scan'] == 'cut') & (df['output'] == OUTPUTS[0])])
    lines = ['# Experiment 1: class-agnostic sequential vertebra head on the frozen TotalSegmentator decoder', '',
             f'{n} val studies at 0.7 mm. Class-agnostic labels (1 = top vertebra). full = whole scans; cut = the same '
             f'scans ending halfway between vertebra j and j+1 (j = {CUT_EVAL[0]}..{CUT_EVAL[-1]}, C1/C2 .. C7/T1), '
             f'{n_cut} scans. Failing vertebra = Dice < {FAIL_DICE}; ordered = vertebra k vs vertebra k; '
             f'matched = best one-to-one match (shape only); shifted = found but numbered wrongly; '
             f'sliver_dropped = scans scored without a top vertebra that is < {OPTIONAL_TOP:.0%} visible.', '']
    metrics = {}
    for scan in ('full', 'cut'):
        d = df[df['scan'] == scan]
        if d.empty:
            continue
        t = d.groupby('output', sort=False).agg(
            scans=('study_id', 'size'), dice_ordered=('dice_ordered', 'mean'), dice_matched=('dice_matched', 'mean'),
            dice_fg=('dice_fg', 'mean'), top_ok=('top_ok', 'mean'), failing=('n_fail', 'sum'),
            failing_shape=('n_fail_shape', 'sum'), shifted=('n_shifted', 'sum'),
            wrong_count=('wrong_count', 'sum'), sliver_dropped=('top_dropped', 'sum')).reindex(OUTPUTS)
        lines += [f'## {scan} scans', '', '```', t.round(4).to_string(), '```', '']
        for o, row in t.iterrows():
            for k in ('dice_ordered', 'dice_matched', 'top_ok', 'failing', 'shifted'):
                metrics[f'eval_{scan}_{o}_{k}'] = float(row[k])
        tables = {o: g.set_index(['study_id', 'cut']) for o, g in d.groupby('output')}
        for a, b in (('sequential', 'zero_shot'), ('chain', 'zero_shot'), ('sequential', 'chain')):
            diff = (tables[a]['dice_ordered'] - tables[b]['dice_ordered'].reindex(tables[a].index)).dropna()
            lines.append(f'- {a} vs {b} ({scan}): ordered Dice {diff.mean():+.4f}, better in {(diff > 1e-4).sum()}, '
                         f'worse in {(diff < -1e-4).sum()} of {len(diff)} scans')
        lines.append('')
    per_cut = df.pivot_table(index='cut', columns='output', values='dice_ordered', aggfunc='mean')
    per_cut = per_cut.reindex(columns=[o for o in OUTPUTS if o in per_cut.columns])
    lines += ['## Ordered Dice per cut (0 = full scan)', '', '```', per_cut.round(4).to_string(), '```']
    with open(os.path.join(run_dir, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return metrics


# ----------------------------------------------------------------------------------------------- main
def free_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2 ** 20
    return float('inf')


def train(model, train_set, val_set, run_dir, device):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=LR, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=amp() == torch.float16)
    ck_path = os.path.join(run_dir, 'checkpoint_latest.pth')
    log_path = os.path.join(run_dir, 'log.csv')
    epoch = 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_trainable(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        epoch = ck['epoch']
        print(f'resumed from {ck_path} (epoch {epoch})', flush=True)
        if os.path.exists(log_path):                               # drop epochs logged after the checkpoint
            with open(log_path) as f:
                rows = list(csv.reader(f))
            with open(log_path, 'w', newline='') as f:
                csv.writer(f).writerows(rows[:1] + [r for r in rows[1:] if int(r[0]) <= epoch])
    elif os.path.exists(log_path):
        os.remove(log_path)
    rng = np.random.default_rng(SEED + epoch)
    torch.manual_seed(SEED + epoch)
    model.train()
    print(f'trainable parameters {sum(p.numel() for p in params) / 1e6:.2f} M (head; TotalSegmentator frozen), '
          f'{EPOCHS} epochs x {ITERS_PER_EPOCH} iterations, {BATCH} vertebra windows each, top cut in {P_CUT:.0%}',
          flush=True)
    while epoch < EPOCHS:
        t0 = time.time()
        lr = LR * (1 - epoch / EPOCHS) ** 0.9
        for g in opt.param_groups:
            g['lr'] = lr
        sums, counts = defaultdict(float), defaultdict(int)
        for it in range(ITERS_PER_EPOCH):
            items = [sample_item(train_set[int(rng.integers(len(train_set)))], rng) for _ in range(BATCH)]
            loss, stats = train_step(model, items)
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
        row.update({k: sums[k] / counts[k] if counts[k] else np.nan
                    for k in ('loss', 'mask', 'position', 'dice', 'next_err_mm')})
        row.update(seconds=time.time() - t0, **{k: np.nan for k in VAL_KEYS})
        if epoch % VAL_EVERY == 0 or epoch == EPOCHS:
            row.update(quick_val(model, val_set))
        new = not os.path.exists(log_path)
        with open(log_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        msg = (f'epoch {epoch}/{EPOCHS}  loss {row["loss"]:.4f} (mask {row["mask"]:.4f} position '
               f'{row["position"]:.4f})  train Dice {row["dice"]:.3f}  next-centroid error {row["next_err_mm"]:.1f} mm')
        if not math.isnan(row['val_chain_length']):
            msg += ('  | val ordered Dice (1.5 mm) ' + '  '.join(
                f'{s}: ' + ' '.join(f'{o} {row[f"val_{o}_{s}"]:.4f}' for o in OUTPUTS) for s in ('full', 'cut'))
                + f'  chain length {row["val_chain_length"]:.1f}')
        print(msg + f'  {row["seconds"]:.0f} s', flush=True)
        wandb_log({'epoch': epoch, 'lr': lr, 'seconds': row['seconds'],
                   **{f'train_{k}': row[k] for k in ('loss', 'mask', 'position', 'dice', 'next_err_mm')},
                   **{k: row[k] for k in VAL_KEYS}})
        state = {'model': model.trainable_state(), 'optimizer': opt.state_dict(), 'epoch': epoch}
        torch.save(state, ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)
    final = os.path.join(run_dir, 'checkpoint_final.pth')
    if not os.path.exists(final):
        torch.save({'model': model.trainable_state(), 'epoch': epoch}, final)


def run_config(args, n_train, n_val):
    keys = ['EPOCHS', 'ITERS_PER_EPOCH', 'BATCH', 'LR', 'MOMENTUM', 'WEIGHT_DECAY', 'GRAD_CLIP', 'POS_WEIGHT',
            'P_ROTATE', 'MAX_ROTATE_DEG', 'P_SCALE', 'SCALE_RANGE', 'P_MIRROR', 'P_OFFCENTRE', 'MAX_OFFCENTRE',
            'JITTER_MM', 'BIG_JITTER_MM', 'P_BIG_JITTER', 'P_NO_PREV', 'P_DILATE', 'P_ERODE', 'P_CUT', 'P_CUT_TOP',
            'P_CLAMP_CUT', 'P_NO_PREV_CUT', 'HEAT_SIGMA_MM', 'MAX_DIST_MM', 'NEXT_SIGMA_MM', 'MIN_VERT_VOX',
            'MAX_VERTEBRAE', 'START_TRIES', 'ALPHA', 'COVER_FRAC', 'CHAIN_PAD', 'HEAD_STAGES', 'HEAD_WIDTHS',
            'FAIL_DICE', 'TS_SPACING', 'PATCH', 'SEED']
    g = globals()
    return {**{k.lower(): g[k] for k in keys}, 'cut_eval': list(CUT_EVAL), 'labels': 'class-agnostic, 1 = top',
            'ts_model': TS_MODEL.split('/')[0], 'machine': 'spark' if args.spark else 'cluster',
            'n_train': n_train, 'n_val': n_val}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true',
                     help=f'use the cluster paths ({CLUSTER_DATA}); this is also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'use the DGX Spark paths ({SPARK_DATA})')
    p.add_argument('--run-name', default=RUN,
                   help=f'run folder <out>/<run-name> and wandb run name (default {RUN}); the same name resumes')
    args = p.parse_args()
    if not args.run_name or os.sep in args.run_name or args.run_name.startswith('.'):
        p.error(f'--run-name must be a plain folder name, not {args.run_name!r}')
    if args.spark:
        args.agg, args.ts, args.out, where = SPARK_AGG, SPARK_TS, SPARK_OUT, 'Spark'
    else:
        args.agg, args.ts, args.out, where = CLUSTER_AGG, CLUSTER_TS, CLUSTER_OUT, 'cluster'
    for path in (args.agg, args.ts):
        if not os.path.exists(path):
            p.error(f'not found: {path} (expected on the {where}; use -s for the Spark or -c for the cluster)')
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    run_dir = os.path.join(args.out, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    train_ids, val_ids = read_split()
    missing = [s for s in train_ids + val_ids if find_volume(os.path.join(args.agg, 'images_nii'), s) is None]
    if missing:
        sys.exit(f'{len(missing)} studies of split.csv are not in {args.agg}/images_nii, e.g. {missing[0]}')
    cache = os.path.join(args.out, 'cache_1.5mm')
    build_cache(train_ids + val_ids, args.agg, cache)
    train_set = [Study(s, cache, device) for s in train_ids]
    val_set = [Study(s, cache, device) for s in val_ids]
    print(f'{len(train_set)} train / {len(val_set)} val studies, out {run_dir}', flush=True)

    model = FrozenHeadNet(args.ts).to(device)
    final = os.path.join(run_dir, 'checkpoint_final.pth')
    fresh = not os.path.exists(final) and not os.path.exists(os.path.join(run_dir, 'checkpoint_latest.pth'))
    wandb_init(run_config(args, len(train_set), len(val_set)), args.run_name, run_dir, fresh=fresh,
               architecture='frozen TotalSegmentator (encoder + decoder) + sequential vertebra head (class-agnostic)')
    if os.path.exists(final):
        model.load_trainable(torch.load(final, map_location=device, weights_only=False)['model'])
        print(f'training finished earlier: evaluating {final}', flush=True)
    else:
        train(model, train_set, val_set, run_dir, device)
    print(f'evaluating on {len(val_set)} val studies (0.7 mm), full scans + cuts {CUT_EVAL[0]}..{CUT_EVAL[-1]}',
          flush=True)
    evaluate(model, val_set, args.agg, os.path.join(run_dir, 'eval'))
    wandb_summary(write_summary(run_dir))
    wandb_finish()


if __name__ == '__main__':
    main()
