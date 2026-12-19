"""Experiment 1, shape only: nnU-Net that segments the vertebrae from TotalSegmentator's BINARY vertebra mask (no CT),
trained with Dice + cross-entropy plus a size-consistency loss between neighbouring vertebrae.

Idea
  The CT-input models of experiment 1 can use density as well as shape. Here the network never sees the CT: its only
  input is the zero-shot TotalSegmentator vertebra mask, binarised (any vertebra = 1, generate_binary.py), so
  separating the vertebrae and numbering them has to come from shape alone. Everything else is ../nn_unet/nnunet.py
  (the CT-input arm): same network (nnU-Net 3d_fullres PlainConvUNet for 128^3 patches at 1.5 mm, randomly
  initialised, trained from scratch with deep supervision), class-agnostic labels (1 = most superior vertebra of the
  scan, +1 downwards, 27 channels), top-cut training, schedule, split and evaluation. The two runs differ only in the
  input and the size loss (--size-weight 0: input only).

Loss: L = Lmask + SIZE_WEIGHT * Lsize
  Lmask  Dice + cross-entropy at every deep-supervision output (as nnunet.py).
  Lsize  full-resolution output only. Pairs: ground-truth vertebrae k (upper) and k + 1 (lower) that both lie
         completely inside the training window (not on a window face, entirely below the top cut, not on the scan
         edge) and are both C3 or lower (C1 and C2 are left out). V = soft volume of a channel (sum of its predicted
         probabilities over the window); ground-truth vertebra k is channel k (class-agnostic numbering). Each pair
         gives a = V(neighbour) / V(current) in both directions (current = upper: a = V(k+1) / V(k); current = lower:
         a = V(k) / V(k+1)), and a outside SIZE_BAND = (0.75, 1.25) costs log(a / 1.25) above and log(0.75 / a)
         below: zero inside the band, growing with the distance from it (log, not linear: a channel that is still
         nearly empty would make a linear penalty explode). Lsize = mean over all ratio terms of the batch.
  --size-band per-pair (default): before the band test, a is divided by the typical ratio of that level pair (median
         over the complete ground-truth pairs of the TRAIN studies, written to <run>/size_prior.csv; pairs seen fewer
         than SIZE_MIN_PAIRS times: 1). Reason: neighbours are not equal in size everywhere. In the RSNA ground truth
         (87 studies, complete vertebrae, 1.5 mm) V(C7) / V(C6) has median 1.26 and is outside (0.75, 1.25) in 58 %
         of the studies, V(T1) / V(C7) 1.30 and outside in 68 %; C3 -> C6 and T1 -> T3 are 1.0-1.1 (0-6 % outside).
         A fixed band would push correct C7 and T1 masks smaller.
  --size-band fixed: the band as given, the same for every level pair.
  The band test in both directions makes the accepted range of V(lower) / V(upper) (0.8, 1.25) x typical ratio.

Input: generate_binary.py's mask (0.7 mm, 0 / 1) resampled to the 1.5 mm grid of the CT cache with the same nnU-Net
resampling (order 1, so voxels on the bone surface get fractions in (0, 1)); cached in <out>/binary_cache_1.5mm.
Outside the scan and above a top cut: 0 (no bone). Augmentation: rotation, scaling, left-right mirroring (as
nnunet.py); instead of the CT intensity augmentation, in P_THRESHOLD of the windows the mask is re-binarised at a
random threshold in THRESHOLD_RANGE (masks a little thicker or thinner).
The CT is only used by the frozen TotalSegmentator of the zero_shot reference output (val studies).

Outputs (class-agnostic: 1 = top vertebra)
  zero_shot     TotalSegmentator on the CT (reference, as in the other experiment 1 runs): every level it found is one
                vertebra, numbered by centroid from the top
  nnunet        this network (binary input), its vertebrae renumbered by centroid from the top
  nnunet_raw    this network's own numbering (channel k = vertebra k), as is

Evaluation (val studies, 0.7 mm, after training): as nnunet.py (full scans + cuts j = 1..7, ordered / matched Dice,
failing / shifted vertebrae, top_ok), plus the size rule on the ground-truth pairs of every scan version that are
complete and C3 or lower: size_pairs, size_out (pairs whose predicted ordered volumes break the band), size_out_gt
(the same for the ground truth itself). Known limit: the binary input of a cut scan is the full-scan mask cut at the
same height (TotalSegmentator is not run again on the cut CT as it is for zero_shot); this only differs at the cut.
-> <out>/<run>/eval/per_study.csv, <out>/<run>/summary.md, predictions in <out>/<run>/eval/<output>/[cut<j>/]<study>.nii.gz,
<out>/<run>/eval/cuts.csv.

Run (one GPU job at a time on the Spark: GPU memory is system RAM; generate_binary.py -s must have run)
  ./run_training.sh                        # Spark only (-s): tmux 'run', 64 GB cap, retries, wandb, email
  RUN_NAME=x ./run_training.sh             # = -s --run-name x
  uv run training.py -s --size-weight 0 --run-name binary_nosize        # input-only ablation
  uv run training.py -s --size-band fixed --run-name binary_fixed       # the fixed (0.75, 1.25) band
  uv run training.py -c        # paths of the cluster (CLUSTER_* below); no flag = same as -c
Running the same command again resumes from <out>/<run>/checkpoint_latest.pth (and the same wandb run); once training
is finished it only redoes the evaluation. A different setting needs a different --run-name. wandb: project
'segmentation', run name = --run-name.
"""
import argparse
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
# Paths on the DGX Spark, used with -s / --spark (out = the same folder as the other experiment 1 runs: the 1.5 mm
# CT / label cache is shared). The TotalSegmentator weights are only used for the zero_shot reference output.
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
SPARK_AGG = os.path.join(SPARK_DATA, 'segmentation/agg_data')
SPARK_BINARY = os.path.join(SPARK_DATA, 'binary')                    # generate_binary.py -s
SPARK_TS = os.path.join(SPARK_DATA, 'totalsegmentator_weights', TS_MODEL)
SPARK_OUT = os.path.join(SPARK_DATA, 'segmentation/experiment1')
# Paths on the cluster, used with -c / --cluster.
CLUSTER_DATA = '/vast/s222440401'
CLUSTER_AGG = os.path.join(CLUSTER_DATA, 'agg_data')
CLUSTER_BINARY = os.path.join(CLUSTER_DATA, 'binary')                # generate_binary.py -c
CLUSTER_TS = os.path.join(CLUSTER_DATA, 'totalsegmentator_weights', TS_MODEL)
CLUSTER_OUT = os.path.join(CLUSTER_DATA, 'segmentation/experiment1')
SPLIT_CSV = os.path.join(HERE, 'split.csv')
RUN = 'binary'                          # default --run-name

# TotalSegmentator part 2 (plans.json of Dataset292)
SRC_SPACING = 0.7                       # mm, prepare.py output
TS_SPACING = 1.5                        # mm
PATCH = 128
N_CLASSES = 27                          # 0 background, 26 = C1 ... 20 = C7, 19 = T1 ... 8 = T12, 7 = L1 ... 1 = sacrum
CT_CLIP = (-96.0, 1514.0)
CT_MEAN, CT_STD = 367.32929817099546, 320.8587389393513
AIR = (CT_CLIP[0] - CT_MEAN) / CT_STD   # normalised CT value used outside the scan (zero_shot reference only)

# Training (as nnunet.py)
EPOCHS = 100
ITERS_PER_EPOCH = 250
BATCH = 4                       # windows per iteration
LR = 1e-2                       # SGD, Nesterov, poly decay (nnU-Net)
MOMENTUM = 0.99
WEIGHT_DECAY = 3e-5
GRAD_CLIP = 12.0
P_ROTATE, MAX_ROTATE_DEG = 0.3, 20.0
P_SCALE, SCALE_RANGE = 0.3, (0.8, 1.25)
P_MIRROR = 0.5                  # left-right
P_THRESHOLD, THRESHOLD_RANGE = 0.3, (0.3, 0.7)    # re-binarise the window at a random threshold (mask thickness)
P_RANDOM_WINDOW = 0.33          # window anywhere in the (cut) scan; otherwise around a random visible vertebra
MAX_SHIFT = 32                  # voxels per axis, window centre around the vertebra centroid
P_CUT = 0.5                     # windows from a scan made to start lower (top cut, see choose_cut)
P_CUT_TOP = 0.5                 # of those: around the top visible vertebra
P_CLAMP_CUT = 0.5               # of those: the window ends at the cut, as the top window of the sliding window
VAL_EVERY = 10                  # epochs; quick check at 1.5 mm, only logged (no checkpoint selection)
MIN_FREE_GB = 12                # stop (checkpoint saved) when less RAM than this is free
EXIT_LOW_RAM = 75               # exit code of that stop: run_training.sh runs it again after a pause
SEED = 0
WORKERS = 4                     # processes building the 1.5 mm caches

# Size loss
SIZE_WEIGHT = 1.0               # L = Lmask + SIZE_WEIGHT * Lsize (--size-weight)
SIZE_BAND = (0.75, 1.25)        # accepted a = V(neighbour) / V(current), per-pair: relative to the typical ratio
SIZE_MODE = 'per-pair'          # --size-band: per-pair | fixed
SIZE_FIRST_LEVEL = 3            # RSNA level: C1 (1) and C2 (2) are left out
SIZE_MIN_PAIRS = 5              # train pairs needed for a per-pair typical ratio (fewer: 1)
SIZE_EPS = 1.0                  # voxels added to soft volumes (no log of 0)

MIN_VERT_VOX = 300              # 1.5 mm voxels (~1 cm3): smaller = no vertebra (predictions, training, ground truth)

# Evaluation
FAIL_DICE = 0.90
OPTIONAL_TOP = 0.25             # a top vertebra of a cut scan with less than this fraction visible may be counted or
                                # not (whichever scores better): a sliver is not clearly "vertebra 1"
CUT_EVAL = range(1, 8)          # cut j: the scan ends halfway between vertebra j and j+1 (C1/C2 ... C7/T1)
N_POSITIONS = 10                # ordered Dice reported per position 1..N_POSITIONS
OUTPUTS = ['zero_shot', 'nnunet', 'nnunet_raw']
DS_WEIGHTS = [1, 1 / 2, 1 / 4, 1 / 8, 0]     # deep supervision, full resolution first (nnU-Net), normalised below
VAL_KEYS = [f'val_{o}_{s}{m}' for o in OUTPUTS for s in ('full', 'cut') for m in ('', '_matched')]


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


def resampling():
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape
    return resample_data_or_seg_to_shape, dict(current_spacing=[SRC_SPACING] * 3, new_spacing=[TS_SPACING] * 3,
                                               order_z=0, force_separate_z=False)


def save_npz(out, **arrays):
    """Write under a private temporary name, then rename (other runs build the shared cache too)."""
    tmp = f'{out[:-4]}.tmp.{os.getpid()}.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, out)


def cache_study(job):
    """agg_data study -> <cache>/<study>.npz: normalised CT (float16) and TotalSegmentator labels (uint8) at 1.5 mm,
    axes flipped from prepare.py's I-P-L layout into the orientation TotalSegmentator was trained in
    (axis 0 inferior -> superior). The same cache as nnunet.py, combine.py and finetune.py (byte for byte)."""
    study, agg, cache = job
    out = os.path.join(cache, study + '.npz')
    if os.path.exists(out):
        return study
    resample, spacing = resampling()
    img = nib.load(find_volume(os.path.join(agg, 'images_nii'), study))
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{study}: spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    ct = np.asanyarray(img.dataobj).astype(np.float32)
    seg = np.rint(np.asanyarray(nib.load(find_volume(os.path.join(agg, 'segmentations_nii'), study)).dataobj))
    shape = ct.shape
    new_shape = [int(round(s * SRC_SPACING / TS_SPACING)) for s in shape]
    ct = np.ascontiguousarray(np.flip(ct, (0, 1, 2)))
    seg = np.ascontiguousarray(np.flip(seg.astype(np.int16), (0, 1, 2)))
    ct = resample(ct[None], new_shape, is_seg=False, order=3, **spacing)[0]
    seg = resample(seg[None], new_shape, is_seg=True, order=1, **spacing)[0]
    ct = (np.clip(ct, *CT_CLIP) - CT_MEAN) / CT_STD
    lab = np.where(seg > 0, N_CLASSES - seg, 0).astype(np.uint8)
    save_npz(out, ct=ct.astype(np.float16), lab=lab, shape=np.array(shape))
    return study


def cache_binary(job):
    """generate_binary.py mask (0.7 mm, prepared layout) -> <binary cache>/<study>.npz: 'binary' (float16, 0..1) on the
    1.5 mm grid of the CT cache (same flip, same nnU-Net resampling and new shape, order 1: fractions on the surface)."""
    study, binary_dir, cache = job
    out = os.path.join(cache, study + '.npz')
    if os.path.exists(out):
        return study
    resample, spacing = resampling()
    img = nib.load(find_volume(binary_dir, study))
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{study}: binary mask spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    b = np.asanyarray(img.dataobj).astype(np.float32)
    if b.min() < 0 or b.max() > 1:
        raise ValueError(f'{study}: binary mask values {b.min()}..{b.max()}, expected 0 / 1')
    new_shape = [int(round(s * SRC_SPACING / TS_SPACING)) for s in b.shape]
    b = np.ascontiguousarray(np.flip(b, (0, 1, 2)))
    b = np.clip(resample(b[None], new_shape, is_seg=False, order=1, **spacing)[0], 0, 1)
    save_npz(out, binary=b.astype(np.float16))
    return study


def build_cache(fn, studies, src, cache, what):
    os.makedirs(cache, exist_ok=True)
    todo = [s for s in studies if not os.path.exists(os.path.join(cache, s + '.npz'))]
    if not todo:
        return
    print(f'building the 1.5 mm {what} cache for {len(todo)} studies -> {cache}', flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, s in enumerate(ex.map(fn, [(s, src, cache) for s in todo]), 1):
            print(f'  [{i}/{len(todo)}] {s}', flush=True)


def renumber(lab, min_vox):
    """Labels whose numbers run top -> bottom (RSNA levels) -> class-agnostic (uint8): pieces with >= min_vox voxels,
    1 = most superior, +1 per vertebra downwards; smaller ones -> 0."""
    lab = np.asarray(lab)
    counts = np.bincount(lab.ravel())
    keep = [v for v in range(1, len(counts)) if counts[v] >= min_vox]
    lut = np.zeros(len(counts), np.uint8)
    lut[keep] = np.arange(1, len(keep) + 1)
    return lut[lab]


class Study:
    def __init__(self, study, cache, binary_cache, device, with_ct):
        d = np.load(os.path.join(cache, study + '.npz'))
        self.id = study
        self.binary = torch.from_numpy(np.load(os.path.join(binary_cache, study + '.npz'))['binary']).to(device)
        # CT: only for the zero_shot reference (val studies)
        self.ct = torch.from_numpy(d['ct']).to(device) if with_ct else None   # (D, H, W) float16, normalised
        ts = d['lab'].astype(np.int64)                                     # TotalSegmentator numbering: 26 = C1 (top)
        if tuple(self.binary.shape) != ts.shape:
            raise ValueError(f'{study}: binary {tuple(self.binary.shape)} vs labels {ts.shape} at 1.5 mm')
        rsna = np.where(ts > 0, N_CLASSES - ts, 0)                         # RSNA numbering: 1 = C1 (top)
        counts = np.bincount(rsna.ravel())
        self.levels = [r for r in range(1, len(counts)) if counts[r] >= MIN_VERT_VOX]   # RSNA level of vertebra 1, 2..
        lab = renumber(rsna, MIN_VERT_VOX)
        self.lab = torch.from_numpy(lab).to(device)                        # class-agnostic: 1 = top, +1 downwards
        nz = np.nonzero(lab)
        pts, val = np.stack(nz, 1).astype(np.float32), lab[nz]
        self.vox = [pts[val == i] for i in range(1, int(lab.max()) + 1)]   # voxels of every vertebra, top first (CPU)
        self.top0 = [float(v[:, 0].max()) for v in self.vox]               # highest axis-0 voxel (axis 0: inf -> sup)
        faces = np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])
        on_edge = set(np.unique(faces).tolist())
        self.complete = [i not in on_edge for i in range(1, len(self.vox) + 1)]   # not cut by the scan edge
        self.native_shape = tuple(int(v) for v in d['shape'])              # shape of the 0.7 mm prepared volume
        self.shape = tuple(lab.shape)


def read_split():
    with open(SPLIT_CSV) as f:
        rows = list(csv.DictReader(f))
    return [r['study_id'] for r in rows if r['split'] == 'train'], [r['study_id'] for r in rows if r['split'] == 'val']


# ----------------------------------------------------------------------------------------------- size prior
def size_prior(train_set, mode):
    """{RSNA level l: typical V(l + 1) / V(l)} for l >= SIZE_FIRST_LEVEL. per-pair: median over the complete ground-
    truth pairs of the train studies (1 when seen fewer than SIZE_MIN_PAIRS times); fixed: always 1.
    -> (prior, rows for size_prior.csv)."""
    ratios = defaultdict(list)
    for st in train_set:
        for i in range(len(st.vox) - 1):
            l0, l1 = st.levels[i], st.levels[i + 1]
            if l0 >= SIZE_FIRST_LEVEL and l1 == l0 + 1 and st.complete[i] and st.complete[i + 1]:
                ratios[l0].append(len(st.vox[i + 1]) / len(st.vox[i]))
    prior, rows = defaultdict(lambda: 1.0), []
    for l0 in sorted(ratios):
        r = np.array(ratios[l0])
        typical = float(np.median(r)) if mode == 'per-pair' and len(r) >= SIZE_MIN_PAIRS else 1.0
        prior[l0] = typical
        lo, hi = band_for_ratio()
        rows.append({'pair': f'{level_name(l0)}->{level_name(l0 + 1)}', 'level': l0, 'n_train': len(r),
                     'median': round(float(np.median(r)), 4), 'p05': round(float(np.quantile(r, 0.05)), 4),
                     'p95': round(float(np.quantile(r, 0.95)), 4), 'typical_used': round(typical, 4),
                     'train_outside_band': round(float(((r / typical <= lo) | (r / typical >= hi)).mean()), 4)})
    return prior, rows


def level_name(level):
    return f'C{level}' if level <= 7 else f'T{level - 7}' if level <= 19 else f'L{level - 19}'


def band_for_ratio():
    """Accepted range of r = V(lower) / V(upper) / typical: the band tested in both directions (a = r and a = 1 / r)."""
    lo, hi = SIZE_BAND
    return max(lo, 1 / hi), min(hi, 1 / lo)


def size_terms(v_upper, v_lower, typical):
    """Ratio terms of pairs (tensors): current = upper (a = V(lower) / V(upper)) and current = lower (a = V(upper) /
    V(lower)), both relative to the typical ratio -> penalty per term (0 inside SIZE_BAND)."""
    lo, hi = SIZE_BAND
    log_r = torch.log(v_lower + SIZE_EPS) - torch.log(v_upper + SIZE_EPS) - torch.log(typical)
    log_a = torch.cat([log_r, -log_r])
    return F.relu(log_a - math.log(hi)) + F.relu(math.log(lo) - log_a)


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


def binary_aug(x, rng):
    """Instead of CT intensity augmentation: sometimes re-binarise at a random threshold (thicker / thinner mask)."""
    if rng.random() < P_THRESHOLD:
        x = (x > rng.uniform(*THRESHOLD_RANGE)).float()
    return x


def warp(st, centre, a, mirror, top=math.inf):
    """128^3 window (binary mask, labels) around `centre` (study voxels), rotated / scaled by `a`, one grid_sample;
    everything above axis-0 position `top` is outside the scan (no bone, no labels)."""
    dev = st.binary.device
    shape = torch.tensor(st.shape, dtype=torch.float32, device=dev)
    a = torch.tensor(a, dtype=torch.float32, device=dev)
    u = torch.arange(PATCH, dtype=torch.float32, device=dev) - (PATCH - 1) / 2
    grid = torch.stack(torch.meshgrid(u, u, u, indexing='ij')).reshape(3, -1)
    src = centre[:, None] + a @ grid                                    # study voxel coordinates of the window voxels
    coords = 2 * src / (shape[:, None] - 1) - 1
    coords = coords.flip(0).T.reshape(1, PATCH, PATCH, PATCH, 3)         # grid_sample wants (x=w, y=h, z=d)
    x = F.grid_sample(st.binary.float()[None, None], coords, mode='bilinear', padding_mode='zeros',
                      align_corners=True)[0, 0]
    lab = F.grid_sample(st.lab.float()[None, None], coords, mode='nearest', padding_mode='zeros',
                        align_corners=True)[0, 0].long()
    if top < math.inf:
        above = (src[0] > top).reshape(PATCH, PATCH, PATCH)
        x, lab = x.masked_fill(above, 0), lab.masked_fill(above, 0)
    if mirror:
        x, lab = x.flip(2), lab.flip(2)
    return x, lab


def window_pairs(st, lab, vis, lut, top):
    """Size-loss pairs of one window: [(channel of the upper vertebra, channel of the lower one, RSNA level of the
    upper one)] for neighbouring ground-truth vertebrae that are both C3 or lower and complete in the window (not on a
    window face, entirely below the top cut, not on the scan edge). lab: window labels in study numbering."""
    faces = torch.cat([lab[0].flatten(), lab[-1].flatten(), lab[:, 0].flatten(), lab[:, -1].flatten(),
                       lab[:, :, 0].flatten(), lab[:, :, -1].flatten()])
    on_face = set(torch.unique(faces).tolist())
    present = set(torch.unique(lab).tolist())
    ok = {i for i, _, _ in vis
          if i in present and i not in on_face and st.complete[i - 1] and st.top0[i - 1] <= top
          and st.levels[i - 1] >= SIZE_FIRST_LEVEL}
    return [(int(lut[i]), int(lut[i + 1]), st.levels[i - 1]) for i in sorted(ok)
            if i + 1 in ok and st.levels[i] == st.levels[i - 1] + 1]


def sample_item(st, rng):
    """(binary mask, class-agnostic labels, size pairs) of one 128^3 window of one study, the study cut at the top in
    P_CUT of the cases."""
    dev = st.binary.device
    top = choose_cut(st, rng) if rng.random() < P_CUT else math.inf
    vis = visible(st, top)
    if not vis:                                   # cannot happen (the lower half of the chosen vertebra stays): no cut
        top, vis = math.inf, visible(st)
    if top < math.inf and rng.random() < P_CUT_TOP:
        centre = vis[0][1] + rng.uniform(-MAX_SHIFT, MAX_SHIFT, 3)
    elif rng.random() < P_RANDOM_WINDOW:
        hi = np.array(st.shape, dtype=np.float64) - 1
        hi[0] = min(hi[0], top)
        centre = rng.uniform(0, 1, 3) * hi
    else:
        centre = vis[int(rng.integers(len(vis)))][1] + rng.uniform(-MAX_SHIFT, MAX_SHIFT, 3)
    centre = torch.tensor(centre, dtype=torch.float32, device=dev)
    a, mirror = augmentation(rng)
    if top < math.inf and rng.random() < P_CLAMP_CUT:                  # the window ends at the scan top
        reach = (PATCH - 1) / 2 * float(np.linalg.norm(a[0]))
        centre[0] = min(float(centre[0]), top - reach)
    x, lab = warp(st, centre, a, mirror, top)
    lut = torch.zeros(len(st.vox) + 1, dtype=torch.long, device=dev)   # study number -> number from the (cut) top
    lut[[i for i, _, _ in vis]] = torch.arange(1, len(vis) + 1, device=dev)
    lut_cpu = lut.cpu().numpy()
    return binary_aug(x, rng), lut[lab], window_pairs(st, lab, vis, lut_cpu, top)


# ----------------------------------------------------------------------------------------------- network
def build_unet(deep_supervision, input_channels=1):
    """nnU-Net 3d_fullres PlainConvUNet for 128^3 patches at 1.5 mm (= TotalSegmentator's network)."""
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    return PlainConvUNet(
        input_channels=input_channels, n_stages=6, features_per_stage=[32, 64, 128, 256, 320, 320],
        conv_op=nn.Conv3d, kernel_sizes=[[3, 3, 3]] * 6, strides=[[1, 1, 1]] + [[2, 2, 2]] * 5,
        n_conv_per_stage=[2] * 6, num_classes=N_CLASSES, n_conv_per_stage_decoder=[2] * 5, conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={'eps': 1e-5, 'affine': True}, nonlin=nn.LeakyReLU,
        nonlin_kwargs={'inplace': True}, deep_supervision=deep_supervision)


class BinaryNnUNet(nn.Module):
    """net: the nnU-Net on the binary mask (1 input channel), randomly initialised (He, as nnU-Net), trained completely,
    with deep supervision (channel k = vertebra k from the top). ts: TotalSegmentator on the CT, frozen, only for the
    zero_shot reference output."""

    def __init__(self, ts_checkpoint):
        super().__init__()
        self.net = build_unet(deep_supervision=True)
        self.net.apply(self.net.initialize)
        self.ts = build_unet(deep_supervision=False)
        self.ts.load_state_dict(torch.load(ts_checkpoint, map_location='cpu', weights_only=False)['network_weights'])
        for p in self.ts.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.ts.eval()
        return self

    def forward(self, x):
        """binary mask (B, 1, D, H, W) -> logits of every deep-supervision output, full resolution first."""
        return self.net(x)

    def trainable_state(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith('net.')}

    def load_trainable(self, state):
        """Checkpoints hold only the nnU-Net (the frozen reference always comes from the TotalSegmentator weights)."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad = [k for k in missing if k.startswith('net.')] + list(unexpected)
        if bad:
            raise RuntimeError(f'checkpoint does not match the network: {bad[:5]}')


# ----------------------------------------------------------------------------------------------- loss
def dice_ce(logits, target, p=None):
    """Cross-entropy + soft Dice (per class over the batch, foreground classes present in the target) -> (loss, CE,
    Dice loss, hard Dice per present class). p: the softmax of logits if already computed."""
    logits = logits.float()
    ce = F.cross_entropy(logits, target)
    if p is None:
        p = torch.softmax(logits, 1)
    onehot = F.one_hot(target, N_CLASSES).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter, size_p, size_t = (p * onehot).sum(dims), p.sum(dims), onehot.sum(dims)
    present = size_t[1:] > 0
    dice = (2 * inter[1:] + 1) / (size_p[1:] + size_t[1:] + 1)
    loss_d = 1 - dice[present].mean() if bool(present.any()) else torch.zeros((), device=logits.device)
    with torch.no_grad():
        hard = F.one_hot(logits.argmax(1), N_CLASSES).permute(0, 4, 1, 2, 3).float()
        hd = 2 * (hard * onehot).sum(dims)[1:] / (hard.sum(dims)[1:] + size_t[1:]).clamp_min(1)
    return ce + loss_d, ce, loss_d, hd[present]


def size_loss(p, pairs, prior):
    """p: (B, C, D, H, W) probabilities at full resolution; pairs: [(item, upper channel, lower channel, RSNA level of
    the upper vertebra)] -> (Lsize = mean penalty over the ratio terms, share of terms outside the band)."""
    if not pairs:
        return torch.zeros((), device=p.device), float('nan')
    vol = p.sum((2, 3, 4))                                               # (B, C) soft volumes
    b, ku, kl, lev = (torch.tensor(c, device=p.device) for c in zip(*pairs))
    typical = torch.tensor([prior[int(l)] for l in lev], dtype=torch.float32, device=p.device)
    pen = size_terms(vol[b, ku], vol[b, kl], typical)
    return pen.mean(), float((pen > 0).float().mean())


def train_step(model, items, prior, size_weight):
    x = torch.stack([it[0] for it in items])[:, None]
    target = torch.stack([it[1] for it in items])                      # (B, D, H, W) long, 0 = background
    pairs = [(b, ku, kl, lev) for b, it in enumerate(items) for ku, kl, lev in it[2]]
    with torch.autocast('cuda', dtype=amp()):
        outs = model(x)
    w = np.array(DS_WEIGHTS[:len(outs)], dtype=np.float64)
    w = w / w.sum()
    loss, stats = 0.0, {}
    for k, (o, wk) in enumerate(zip(outs, w)):
        if wk == 0:
            continue
        if k == 0:
            p = torch.softmax(o.float(), 1)
            lk, ce, loss_d, hd = dice_ce(o, target, p)
            ls, out_share = size_loss(p, pairs, prior)
            if size_weight > 0:
                loss = loss + size_weight * ls
            stats = {'ce': ce.item(), 'dice_loss': loss_d.item(),
                     'dice': float(hd.mean()) if len(hd) else float('nan'),
                     'size': ls.item() if pairs else float('nan'), 'size_out': out_share,
                     'size_pairs': len(pairs) / len(items)}
        else:
            t = F.interpolate(target[:, None].float(), size=o.shape[2:], mode='nearest')[:, 0].long()
            lk = dice_ce(o, t)[0]
        loss = loss + float(wk) * lk
    stats['mask_loss'] = loss.detach().item() - (size_weight * stats['size'] if size_weight > 0 and pairs else 0.0)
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


def sliding_probs(model, ctp, bp):
    """Sliding window (nnU-Net: half-window steps, Gaussian weights) -> (TotalSegmentator's probabilities on the CT,
    the nnU-Net's probabilities on the binary mask (full-resolution output)), each (27, D, H, W)."""
    pshape = bp.shape
    gauss = gaussian_weights(bp.device)
    acc = [torch.zeros((N_CLASSES,) + tuple(pshape), device=bp.device) for _ in range(2)]
    wsum = torch.zeros(pshape, device=bp.device)
    for z in window_starts(pshape[0]):
        for y in window_starts(pshape[1]):
            for x in window_starts(pshape[2]):
                sl = (slice(z, z + PATCH), slice(y, y + PATCH), slice(x, x + PATCH))
                with torch.autocast('cuda', dtype=amp()):
                    outs = [model.ts(ctp[sl][None, None])[0].float(), model(bp[sl][None, None])[0][0].float()]
                for a, o in zip(acc, outs):
                    a[(slice(None),) + sl] += o * gauss
                wsum[sl] += gauss
    return [torch.softmax(a / wsum, 0) for a in acc]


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


@torch.no_grad()
def predict(model, binary, ct):
    """binary mask and normalised CT (D, H, W) at 1.5 mm in TotalSegmentator orientation -> {output: (1 + N, D, H, W)
    probabilities, channel k = vertebra k from the top}. Outputs: zero_shot (CT), nnunet, nnunet_raw (binary)."""
    shape = binary.shape
    pad = [max(PATCH - s, 0) for s in shape]
    lo = [p // 2 for p in pad]
    widths = (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0])
    ctp = F.pad(ct.float(), widths, value=AIR)
    bp = F.pad(binary.float(), widths, value=0.0)
    p_ts, p_nn = sliding_probs(model, ctp, bp)
    outs = {'zero_shot': top_first(p_ts), 'nnunet': top_first(p_nn), 'nnunet_raw': p_nn}
    crop = (slice(None),) + tuple(slice(lo[d], lo[d] + shape[d]) for d in range(3))
    return {k: v[crop] for k, v in outs.items()}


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
        arg.masked_fill_(u > best, c)
        torch.maximum(best, u, out=best)
    return arg.cpu().numpy()


# ----------------------------------------------------------------------------------------------- scoring
def score(pred, gt, optional_top=False, pairs=(), prior=None):
    """Class-agnostic scores of one scan; pred, gt: 0 = background, k = vertebra k from the top. optional_top: the top
    ground-truth vertebra is a sliver (see OPTIONAL_TOP); it is also scored without it (and without the predicted
    vertebrae lying mostly on it), and the better ordered Dice is kept (top_dropped = 1). pairs: [(k, RSNA level of
    k)] ground-truth vertebrae k and k + 1 checked with the size rule (see scan_pairs)."""
    row, cm = _score(pred, gt, pairs, prior)
    row.update(top_optional=int(optional_top), top_dropped=0)
    if optional_top and cm.shape[0] > 2:
        p = cm.sum(0)
        on_top = [k for k in range(1, cm.shape[1]) if cm[1, k] > 0.5 * p[k]]       # predicted vertebrae on the sliver
        lut = np.zeros(cm.shape[1], np.uint8)
        rest = [k for k in range(1, cm.shape[1]) if k not in on_top]
        lut[rest] = np.arange(1, len(rest) + 1)
        row2, _ = _score(lut[pred], np.where(gt > 1, gt - 1, 0).astype(np.uint8),
                         [(k - 1, lev) for k, lev in pairs if k > 1], prior)
        if row2['dice_ordered'] > row['dice_ordered']:
            row = {**row2, 'top_optional': 1, 'top_dropped': 1}
    return row


def confusion(gt, pred, kg, kp, step=1 << 25):
    """(kg + 1, kp + 1) voxel counts ground truth x prediction, in slabs of `step` voxels (VerSe scans have up to
    1.4 G voxels at 0.7 mm: no whole-volume int64 temporaries)."""
    g, p = gt.reshape(-1), pred.reshape(-1)
    cm = np.zeros((kg + 1) * (kp + 1), np.int64)
    for s in range(0, g.size, step):
        cm += np.bincount(g[s:s + step].astype(np.int64) * (kp + 1) + p[s:s + step], minlength=len(cm))
    return cm.reshape(kg + 1, kp + 1)


def _score(pred, gt, pairs=(), prior=None):
    kg, kp = int(gt.max()), int(pred.max())
    cm = confusion(gt, pred, kg, kp)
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
    lo, hi = band_for_ratio()
    vol = lambda v, k: float(v[k]) if k < len(v) else 0.0                   # noqa: E731

    def outside(v, k, lev):
        a, b = vol(v, k), vol(v, k + 1)
        return not (a > 0 and b > 0 and lo < b / a / prior[lev] < hi)
    row['size_pairs'] = len(pairs)
    row['size_out'] = sum(outside(p, k, lev) for k, lev in pairs)
    row['size_out_gt'] = sum(outside(g, k, lev) for k, lev in pairs)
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


def scan_pairs(st, top):
    """Size-rule pairs of a scan version: [(k, RSNA level)] for ground-truth vertebrae k and k + 1 (numbered from the
    scan version's top, as truth_15 / native_truth) that are both C3 or lower, consecutive levels, and complete (not
    on the scan edge, entirely below the cut)."""
    kept, _ = kept_vertebrae(st, top)
    t = math.inf if top is None else top
    whole = lambda i: st.complete[i - 1] and st.top0[i - 1] <= t           # noqa: E731
    return [(n, st.levels[i - 1]) for n, (i, j) in enumerate(zip(kept, kept[1:]), 1)
            if st.levels[i - 1] >= SIZE_FIRST_LEVEL and st.levels[j - 1] == st.levels[i - 1] + 1
            and whole(i) and whole(j)]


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
        gt[:native_first_kept(top, st.shape[0], st.native_shape[0])] = 0
    return gt, optional


def version(st, top):
    """(binary mask, CT) of a scan version (the scan ends after 1.5 mm slice `top`, None = whole scan)."""
    if top is None:
        return st.binary, st.ct
    return st.binary[:top + 1], st.ct[:top + 1]


def quick_val(model, val, prior):
    """Monitoring at 1.5 mm (ground truth = the cached labels): ordered and matched Dice per output on the full val
    scans and on every scan cut once (the cuts in turn)."""
    model.eval()
    res = defaultdict(list)
    for n, st in enumerate(val):
        versions = scan_versions(st)
        pick = versions[:1] + ([versions[1 + n % (len(versions) - 1)]] if len(versions) > 1 else [])
        for j, top in pick:
            gt, optional = truth_15(st, top)
            outs = predict(model, *version(st, top))
            scan = 'full' if j == 0 else 'cut'
            for name, p in outs.items():
                r = score(p.argmax(0).to(torch.uint8).cpu().numpy(), gt, optional, scan_pairs(st, top), prior)
                res[f'val_{name}_{scan}'].append(r['dice_ordered'])
                res[f'val_{name}_{scan}_matched'].append(r['dice_matched'])
    model.train()
    return {k: float(np.nanmean(v)) for k, v in res.items()}


def prediction_path(out_dir, output, study, cut):
    """<out_dir>/<output>/<study>.nii.gz (full scan) or <out_dir>/<output>/cut<j>/<study>.nii.gz (cut j)."""
    folder = os.path.join(out_dir, output) if cut == 0 else os.path.join(out_dir, output, f'cut{cut}')
    return os.path.join(folder, study + '.nii.gz')


def evaluate(model, val, agg, out_dir, prior):
    model.eval()
    rows, cuts = [], []
    for i, st in enumerate(val, 1):
        t0 = time.time()
        gt_nii = nib.load(find_volume(os.path.join(agg, 'segmentations_nii'), st.id))
        levels = np.rint(np.asanyarray(gt_nii.dataobj)).astype(np.uint8)          # RSNA numbering: 1 = C1 (top)
        assert levels.shape == st.native_shape, (st.id, levels.shape, st.native_shape)
        mine = []
        for j, top in scan_versions(st):
            outs = predict(model, *version(st, top))
            first = 0 if top is None else native_first_kept(top, st.shape[0], st.native_shape[0])
            gt, optional = native_truth(st, levels, top)
            pairs = scan_pairs(st, top)
            for name in OUTPUTS:
                pred = to_native(outs[name], st.native_shape, st.shape[0])
                pred[:first] = 0
                path = prediction_path(out_dir, name, st.id, j)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                nib.save(nib.Nifti1Image(pred, gt_nii.affine), path)
                mine.append({'study_id': st.id, 'cut': j, 'output': name, **score(pred, gt, optional, pairs, prior)})
            cuts.append({'study_id': st.id, 'cut': j, 'first_slice': first})
        rows += mine
        msg = []
        for name in OUTPUTS:
            full = [r for r in mine if r['output'] == name and r['cut'] == 0][0]
            cut = [r['dice_ordered'] for r in mine if r['output'] == name and r['cut'] > 0]
            msg.append(f'{name} {full["dice_ordered"]:.3f}/{full["n_fail"]} cut {np.mean(cut) if cut else np.nan:.3f}')
        print(f'  [{i}/{len(val)}] {st.id}  ordered Dice / failing vertebrae (full scan), mean ordered Dice of the cut '
              f'scans: ' + '  '.join(msg) + f'  ({time.time() - t0:.0f} s)', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'per_study.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, 'cuts.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['study_id', 'cut', 'first_slice'])
        w.writeheader()
        w.writerows(cuts)


def write_summary(run_dir, args):
    """<run_dir>/summary.md: means per output on the full and on the cut scans, ordered Dice per cut, paired
    differences, size rule. Returns the main numbers (for wandb)."""
    import pandas as pd
    f = os.path.join(run_dir, 'eval', 'per_study.csv')
    if not os.path.exists(f):
        return {}
    df = pd.read_csv(f)
    df['scan'] = np.where(df['cut'] == 0, 'full', 'cut')
    df['wrong_count'] = (df['n_pred'] != df['n_gt']).astype(int)
    n = df['study_id'].nunique()
    n_cut = len(df[(df['scan'] == 'cut') & (df['output'] == OUTPUTS[0])])
    lines = ['# Experiment 1: nnU-Net on the binary TotalSegmentator mask (shape only), class-agnostic labels', '',
             f'{n} val studies at 0.7 mm. Input of nnunet / nnunet_raw = zero-shot TotalSegmentator vertebra mask, '
             f'binarised (no CT); zero_shot = TotalSegmentator on the CT (reference). Size loss: weight '
             f'{args.size_weight}, band {SIZE_BAND}, {args.size_band}. Class-agnostic labels (1 = top vertebra). '
             f'full = whole scans; cut = the same scans ending halfway between vertebra j and j+1 '
             f'(j = {CUT_EVAL[0]}..{CUT_EVAL[-1]}, C1/C2 .. C7/T1), {n_cut} scans. nnunet = renumbered by centroid '
             f'from the top, nnunet_raw = the network\'s own numbering. Failing vertebra = Dice < {FAIL_DICE}; '
             f'ordered = vertebra k vs vertebra k; matched = best one-to-one match (shape only); shifted = found but '
             f'numbered wrongly; sliver_dropped = scans scored without a top vertebra that is < {OPTIONAL_TOP:.0%} '
             f'visible; size_out = complete neighbour pairs (C3 and lower) whose ordered volumes break the band '
             f'(size_out_gt: the ground truth itself), of size_pairs.', '']
    metrics = {}
    for scan in ('full', 'cut'):
        d = df[df['scan'] == scan]
        if d.empty:
            continue
        t = d.groupby('output', sort=False).agg(
            scans=('study_id', 'size'), dice_ordered=('dice_ordered', 'mean'), dice_matched=('dice_matched', 'mean'),
            dice_fg=('dice_fg', 'mean'), top_ok=('top_ok', 'mean'), failing=('n_fail', 'sum'),
            failing_shape=('n_fail_shape', 'sum'), shifted=('n_shifted', 'sum'),
            wrong_count=('wrong_count', 'sum'), sliver_dropped=('top_dropped', 'sum'),
            size_pairs=('size_pairs', 'sum'), size_out=('size_out', 'sum'),
            size_out_gt=('size_out_gt', 'sum')).reindex(OUTPUTS)
        lines += [f'## {scan} scans', '', '```', t.round(4).to_string(), '```', '']
        for o, row in t.iterrows():
            for k in ('dice_ordered', 'dice_matched', 'top_ok', 'failing', 'shifted', 'size_out'):
                metrics[f'eval_{scan}_{o}_{k}'] = float(row[k])
        tables = {o: g.set_index(['study_id', 'cut']) for o, g in d.groupby('output')}
        for a, b in (('nnunet', 'zero_shot'), ('nnunet_raw', 'zero_shot'), ('nnunet', 'nnunet_raw')):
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


TRAIN_STATS = ('loss', 'mask_loss', 'ce', 'dice_loss', 'dice', 'size', 'size_out', 'size_pairs')


def train(model, train_set, val_set, run_dir, device, prior, size_weight):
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
    print(f'trainable parameters {sum(p.numel() for p in params) / 1e6:.1f} M (whole nnU-Net, from scratch, binary '
          f'input), {EPOCHS} epochs x {ITERS_PER_EPOCH} iterations, {BATCH} windows each, top cut in {P_CUT:.0%}, '
          f'size loss weight {size_weight}', flush=True)
    while epoch < EPOCHS:
        t0 = time.time()
        lr = LR * (1 - epoch / EPOCHS) ** 0.9
        for g in opt.param_groups:
            g['lr'] = lr
        sums, counts = defaultdict(float), defaultdict(int)
        for it in range(ITERS_PER_EPOCH):
            items = [sample_item(train_set[int(rng.integers(len(train_set)))], rng) for _ in range(BATCH)]
            loss, stats = train_step(model, items, prior, size_weight)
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
        if epoch % VAL_EVERY == 0 or epoch == EPOCHS:
            row.update(quick_val(model, val_set, prior))
        new = not os.path.exists(log_path)
        with open(log_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        msg = (f'epoch {epoch}/{EPOCHS}  loss {row["loss"]:.4f} (ce {row["ce"]:.4f} dice {row["dice_loss"]:.4f} '
               f'size {row["size"]:.4f}, {row["size_out"]:.0%} of ratio terms outside, {row["size_pairs"]:.1f} pairs '
               f'per window)  train Dice {row["dice"]:.3f}')
        if not math.isnan(row[VAL_KEYS[0]]):
            msg += '  | val ordered Dice (1.5 mm) ' + '  '.join(
                f'{s}: ' + ' '.join(f'{o} {row[f"val_{o}_{s}"]:.4f}' for o in OUTPUTS) for s in ('full', 'cut'))
        print(msg + f'  {row["seconds"]:.0f} s', flush=True)
        wandb_log({'epoch': epoch, 'lr': lr, 'seconds': row['seconds'],
                   **{f'train_{k}': row[k] for k in TRAIN_STATS}, **{k: row[k] for k in VAL_KEYS}})
        state = {'model': model.trainable_state(), 'optimizer': opt.state_dict(), 'epoch': epoch}
        torch.save(state, ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)
    final = os.path.join(run_dir, 'checkpoint_final.pth')
    if not os.path.exists(final):
        torch.save({'model': model.trainable_state(), 'epoch': epoch}, final)


def run_config(args, n_train, n_val, prior_rows):
    keys = ['EPOCHS', 'ITERS_PER_EPOCH', 'BATCH', 'LR', 'MOMENTUM', 'WEIGHT_DECAY', 'GRAD_CLIP', 'P_ROTATE',
            'MAX_ROTATE_DEG', 'P_SCALE', 'SCALE_RANGE', 'P_MIRROR', 'P_THRESHOLD', 'THRESHOLD_RANGE',
            'P_RANDOM_WINDOW', 'MAX_SHIFT', 'P_CUT', 'P_CUT_TOP', 'P_CLAMP_CUT', 'MIN_VERT_VOX', 'FAIL_DICE',
            'TS_SPACING', 'PATCH', 'SEED', 'DS_WEIGHTS', 'SIZE_BAND', 'SIZE_FIRST_LEVEL', 'SIZE_MIN_PAIRS']
    g = globals()
    return {**{k.lower(): g[k] for k in keys}, 'cut_eval': list(CUT_EVAL), 'labels': 'class-agnostic, 1 = top',
            'input': 'binary zero-shot TotalSegmentator vertebra mask (no CT)', 'size_weight': args.size_weight,
            'size_mode': args.size_band, 'size_prior': {r['pair']: r['typical_used'] for r in prior_rows},
            'init': 'He (nnU-Net), from scratch', 'zero_shot_reference': TS_MODEL.split('/')[0],
            'machine': 'spark' if args.spark else 'cluster', 'n_train': n_train, 'n_val': n_val}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true',
                     help=f'use the cluster paths ({CLUSTER_DATA}); this is also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'use the DGX Spark paths ({SPARK_DATA})')
    p.add_argument('--run-name', default=RUN,
                   help=f'run folder <out>/<run-name> and wandb run name (default {RUN}); the same name resumes')
    p.add_argument('--size-weight', type=float, default=SIZE_WEIGHT,
                   help=f'weight of the size loss (default {SIZE_WEIGHT}; 0 = off, still logged)')
    p.add_argument('--size-band', choices=('per-pair', 'fixed'), default=SIZE_MODE,
                   help=f'per-pair: the band {SIZE_BAND} around the typical ratio of each level pair in the train '
                        f'ground truth; fixed: {SIZE_BAND} for every pair (default {SIZE_MODE})')
    args = p.parse_args()
    if not args.run_name or os.sep in args.run_name or args.run_name.startswith('.'):
        p.error(f'--run-name must be a plain folder name, not {args.run_name!r}')
    if args.size_weight < 0:
        p.error('--size-weight must be >= 0')
    if args.spark:
        args.agg, args.binary, args.ts, args.out, where = SPARK_AGG, SPARK_BINARY, SPARK_TS, SPARK_OUT, 'Spark'
    else:
        args.agg, args.binary, args.ts, args.out, where = CLUSTER_AGG, CLUSTER_BINARY, CLUSTER_TS, CLUSTER_OUT, 'cluster'
    for path in (args.agg, args.binary, args.ts):
        if not os.path.exists(path):
            p.error(f'not found: {path} (expected on the {where}; use -s for the Spark or -c for the cluster; the '
                    f'binary masks come from generate_binary.py)')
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
    for folder, what in ((os.path.join(args.agg, 'images_nii'), 'prepared CT'), (args.binary, 'binary mask')):
        missing = [s for s in train_ids + val_ids if find_volume(folder, s) is None]
        if missing:
            sys.exit(f'{len(missing)} studies of split.csv have no {what} in {folder}, e.g. {missing[0]}'
                     + (' (run generate_binary.py first)' if what == 'binary mask' else ''))
    cache = os.path.join(args.out, 'cache_1.5mm')
    binary_cache = os.path.join(args.out, 'binary_cache_1.5mm')
    build_cache(cache_study, train_ids + val_ids, args.agg, cache, 'CT / label')
    build_cache(cache_binary, train_ids + val_ids, args.binary, binary_cache, 'binary mask')
    train_set = [Study(s, cache, binary_cache, device, with_ct=False) for s in train_ids]
    val_set = [Study(s, cache, binary_cache, device, with_ct=True) for s in val_ids]
    print(f'{len(train_set)} train / {len(val_set)} val studies, out {run_dir}', flush=True)

    prior, prior_rows = size_prior(train_set, args.size_band)
    with open(os.path.join(run_dir, 'size_prior.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(prior_rows[0].keys()))
        w.writeheader()
        w.writerows(prior_rows)
    print(f'size loss: weight {args.size_weight}, band {SIZE_BAND} ({args.size_band}); typical V(lower) / V(upper) '
          f'used: ' + ', '.join(f'{r["pair"]} {r["typical_used"]:.2f}' for r in prior_rows), flush=True)

    model = BinaryNnUNet(args.ts).to(device)
    final = os.path.join(run_dir, 'checkpoint_final.pth')
    fresh = not os.path.exists(final) and not os.path.exists(os.path.join(run_dir, 'checkpoint_latest.pth'))
    wandb_init(run_config(args, len(train_set), len(val_set), prior_rows), args.run_name, run_dir, fresh=fresh,
               architecture='nnU-Net 3d_fullres from scratch on the binary TotalSegmentator mask (class-agnostic) '
                            '+ size loss')
    if os.path.exists(final):
        model.load_trainable(torch.load(final, map_location=device, weights_only=False)['model'])
        print(f'training finished earlier: evaluating {final}', flush=True)
    else:
        train(model, train_set, val_set, run_dir, device, prior, args.size_weight)
    print(f'evaluating on {len(val_set)} val studies (0.7 mm), full scans + cuts {CUT_EVAL[0]}..{CUT_EVAL[-1]}',
          flush=True)
    evaluate(model, val_set, args.agg, os.path.join(run_dir, 'eval'), prior)
    wandb_summary(write_summary(run_dir, args))
    wandb_finish()


if __name__ == '__main__':
    main()
