"""Experiment 3, vertebra levels: names every vertebra of a scan (C1 .. C7, T1 .. T12, L1 .. L5, plus VerSe's
transitional T13 and L6) from the vertebra masks and the CT. A shape encoder describes each vertebra, hand-computed
landmark features place it (ribs, hip bones, skull, sternum; no sacrum anchor since 2026-12-17), a transformer over the
whole visible column does the counting, and a constrained sequence decoder (CRF) makes the names follow the anatomy:
every level at most once, top to bottom in anatomical order.

The sacrum (S1 + sacrum) is NOT a vertebra of the input (2026-12-16, user's choice; the first run 'level' had it as an
S1 token, its code is in <out>/level/code_snapshot): the vertebrae are C1 .. L5 / L6 only. Its token (still in the
cache) is dropped when a scan is loaded (Scan) and its bone taken out of the vertebra masks; the CT still shows it.
gt mode: the token the S1 pseudo-label went to; stage 1 mode (no ground truth used): TotalSegmentator's S1 + sacrum
piece. Run 'level_c1_l5' still read its top as a landmark (sacrum_mm / sacrum_vert / sacrum_seen).

No sacrum anchor (2026-12-17, user's choice; run 'level_no_sacrum', here 'level_no_sacrum_official'): the model does
not read the landmark
features of TotalSegmentator's sacrum top (DROP_LANDMARKS, --drop-landmarks): TotalSegmentator's sacrum is not
reliable, and its top sits at the last lumbar vertebra whatever its number (L4 of a 4-lumbar spine as L5). The levels
are placed from the skull, the ribs (+ sternum), the hip bones (kept, user's choice) and the vertebra indicators
(first / last in view, cut, rib-bearing vertebrae above / below). The features are still computed (ALL_LANDMARKS);
each run stores the ones it reads in config.json and its checkpoints, so test.py rebuilds older runs (all 40).

Inputs (layout (I, P, L) at 0.7 mm: axis 0 runs superior -> inferior)
  vertebrae   training / validation / --mode gt: the class-agnostic ground truth (the instances four_colour learns,
              Data/Verse/segmentations_nii) for WHERE each vertebra is, the ground-truth component mask
              (Data/VerSe_components, prepare/components.py) for its body / arch / spinous voxels. The level of the
              ground truth is only the target. Vertebrae without parts there (255: C1, C2, vertebrae cut by the first /
              last slice, canal / spinous not found) and the sacrum get the mask of zero-shot TotalSegmentator
              (Dataset292, the saved predictions): its pieces not covered by a vertebra with parts, if they are mostly
              uncovered (>= FALLBACK_SHARE) and >= MIN_TOKEN_ML (largest connected piece). Its level numbers are never
              an input: they only say which piece is one vertebra, and S1 + sacrum are one piece (VerSe has no sacrum
              label: the S1 targets are TotalSegmentator pseudo-labels). Such a vertebra gets the ground-truth level it
              lies on (>= 50 % of its voxels), else S1 for TotalSegmentator's sacrum, else no label (bone the ground
              truth left out: in the sequence, not in the loss). test.py --mode stage1: the vertebrae of this tree's
              inference/stage1.py instead (CT -> components -> 4-colour; PATHS stage1, so stage 1 must have run),
              same TotalSegmentator fallback.
  CT          the prepared CT (HU, clipped to [-200, 1800] by prepare.py).
  landmarks   landmarks.py: frozen TotalSegmentator ribs (Dataset295) and muscles (Dataset294) models at 1.5 mm. All
              ribs are merged into one class; the TS rib number only keeps ribs apart (each connected piece of a label
              >= MIN_RIB_VOX is one rib). A rib touches a vertebra with >= MIN_CONTACT_VOX voxels within CONTACT_MM =
              8 mm (TotalSegmentator's ribs end 3-8 mm from the vertebra; C7 and L1 were >= 10 / 18 mm away in the
              checked scans). Hip bones, skull, sternum; the sacrum = the top of the sacrum vertebra above.
  split       split.csv (make_split.py): the official VerSe split, VerSe 2019 + 2020 combined (2026-12-18; the same
              scans as experiment 2's components and four_colour, plus each scan's anatomy). VerSe train (141 scans:
              2019 training 80 + 2020 training 61) trains, VerSe val (120: validation 40 + 80) validates and picks the
              checkpoint; VerSe test (113: test 40 + 73) and RSNA2022 (87) are test sets only (test.py). Transitional
              anatomy (L6 / T13 / 11T) is in all three: train 20 scans, val 22, test 21.

Levels (VerSe numbers: 1-7 C1-C7, 8-19 T1-T12, 20-24 L1-L5, 25 L6, 28 T13; 26 = S1 / sacrum: cache only, not named)
  level head     24 classes C1 .. C7, T1 .. T12, L1 .. L5; T13 and L6 are not own classes, see rules
  region head    C, T, L
  junction head  none, last cervical, first thoracic, last thoracic, first lumbar, last lumbar. "Last thoracic" is
                 the last rib-bearing one: T12, or T11 (11 thoracic) or T13; "last lumbar" is L5 or L6.

Rules (the anatomical order): a linear-chain CRF over the visible column, top to bottom. 29 states: one per level plus
T11* (last thoracic, 11 thoracic), T12* (followed by T13), L5* (followed by L6). Allowed steps: next level
(C7 -> T1, T12 -> L1), the transitional routes T10 -> T11* -> L1, T11 -> T12* -> T13 -> L1, L4 -> L5* -> L6 with fixed
priors P_11T / P_T13 / P_L6, and skipping one vertebra (a missed one) with prior P_SKIP. Nothing else:
no level twice, no step back. Any state may start / end (no field-of-view prior). Emission of state s for a vertebra =
level logit of its base level + w_r * log P(region) + w_j * log P(junction), so T13 = a T12-like vertebra that is the
last thoracic one below another T12-like one, L6 likewise from L5: the transitional names come from the junction head
and the counting, not from (few) own examples. Training loss = CRF negative log-likelihood (all valid labelings in the
partition; partial labels: unlabelled vertebrae and ambiguous junction states marginalised) per vertebra, plus
AUX_WEIGHT * (cross-entropy of the level, region and junction heads). Prediction = Viterbi path (always a valid
sequence); per-vertebra probabilities = CRF marginals (they spread over several levels when nothing in view fixes the
count). Decoding allows the skip only where the geometry shows a missing vertebra or two in one token (skip_gate,
SKIP_GAP; the training loss allows it anywhere): since 2026-12-17, because a skip anywhere joined two conflicting counts
in 24 of the 28 wrong VerSe test scans, none of them at a missing vertebra (a skip costs log P_SKIP = -3.9 nats, naming
one vertebra one level off a median 10.4).

Model
  shape encoder  3D CNN (residual, BatchNorm, trained from scratch: no TotalSegmentator inside, user's choice
                 2026-12-15 because its features carry its own level guess) on a CROP (48 x 80 x 80 at 1.5 mm = 72 x
                 120 x 120 mm) around the vertebra, 7 channels: CT, this vertebra's body / arch / spinous /
                 parts-unknown bone, the other vertebrae's bone, ribs. Attention pooling on the vertebra + mean pooling
                 -> 256.
  landmarks      LANDMARK_NAMES (37 of the 40 ALL_LANDMARKS, see landmark_vectors), computed for the visible view: rib
                 contact / length / cut / offset / distance per side, rib-bearing, rib-bearing vertebrae above / below
                 in view, distance along the spine to the skull, S-I distance to the top of the hip bones and of the
                 sternum (each with a "seen" flag), gaps to the neighbours, spine direction and bend, visible part
                 volumes and sizes, first / last in view, share cut off by the view, parts-unknown flag. Not read:
                 sacrum_* (distance along the spine to the top of the sacrum).
  token          Linear(256 + 37 -> 256) + LayerNorm (runs level / level_c1_l5: 256 + 40).
  transformer    4 pre-norm layers, 8 heads, no causal mask, learned relative-position bias per head (offsets +-32).
Training samples: random sub-columns of a scan (P_FULL whole columns), the view cut at a random height: inside the end
vertebra (P_CUT_THROUGH, 15-60 % of it cut off: CT = air beyond, masks empty) or between vertebrae; landmarks out of
view are unseen. Augmentation: small rotation / scale, left-right mirror (rib sides swapped), mask erosion / dilation
and moved part boundaries, intensity; a vertebra dropped from the sequence (P_DROP, its bone gone too) or two merged
(P_MERGE, label unknown). Scans with transitional anatomy are drawn TRANS_WEIGHT times as often.
Optimiser AdamW, warm-up + cosine; EPOCHS x ITERS_PER_EPOCH x ~TOKENS_PER_BATCH vertebrae.

Quick validation (every VAL_EVERY epochs, VerSe val): whole columns and VAL_SUBCOLUMNS fixed random sub-columns per scan
(deterministic cuts). Per labelled vertebra: Viterbi name right; per scan: all right; transitional scans apart.
checkpoint_best.pth = highest BEST_METRIC (val_score = mean of whole-column and sub-column vertebra accuracy, ties by
whole-scan accuracy). VerSe val chose it: its val scores are optimistic; the test sets play no part.

Cache (<out>/cache_1.5mm/<mode>/<dataset>__<scan>.npz, built on first use, CPU processes): the scan on the 1.5 mm grid
of landmarks.py (whole scan: round(N * 0.7 / 1.5) per axis), cropped to the vertebrae + CACHE_MARGIN: CT (area
average, float16 HU), part fractions body / arch / spinous / unknown (uint8 x 255), vertebra index (largest share,
>= INST_MIN_SHARE), ribs (0 / 1); per vertebra: centre, extent, per-slice part volumes, rib contacts, label; per rib
(piece): length (geodesic from its end nearest a vertebra), cut flag, per-slice size; landmark points; per
ground-truth vertebra: the vertebra mask holding most of it and TotalSegmentator's label (test.py scores with it).
The 0.7 mm label volumes are read in slabs as uint8 and cropped to the labelled region first (VerSe reaches 1.4 G
voxels at 0.7 mm).

Run (one GPU job at a time on the Spark: GPU memory is system RAM)
  ../../run_all.sh                          # components, four_colour, this model, their tests, then inference/
  ./run_training.sh                         # Spark (-s): tmux 'run', 64 GB cap, retries, wandb, then test.py --mode gt
  uv run training.py -s --run-name x        # another run folder <out>/x
  uv run training.py -s --check-data        # build the caches, check the CRF accepts every sequence, no training
  uv run training.py -s --run-name x --drop-landmarks          # all 40 landmark features (as level_c1_l5)
  uv run training.py -s --run-name x --stop-epoch 50
      # stop after epoch 50 of the EPOCHS-epoch schedule (the same learning rates as a full run up to there; no
      # checkpoint_final)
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

from wandb_logger import wandb_finish, wandb_init, wandb_log, wandb_summary

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_CSV = os.path.join(HERE, 'split.csv')
RUN = 'level_no_sacrum_official'        # default --run-name: run level_no_sacrum's design on the official VerSe split
                                        # (training/: 'level' with the sacrum token, 'level_c1_l5' without it but with
                                        # the sacrum landmark features, 'level_no_sacrum')

# ----------------------------------------------------------------------------------------------- paths
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
CLUSTER_DATA = '/vast/s222440401'       # edit to the cluster layout
PATHS = {
    'spark': dict(
        verse=dict(image=f'{SPARK_DATA}/Verse/images_nii', gt=f'{SPARK_DATA}/Verse/segmentations_nii',
                   comp=f'{SPARK_DATA}/VerSe_components/segmentations_nii',
                   ts=f'{SPARK_DATA}/segmentation/validation/zero_shot/predictions'),
        rsna=dict(image=f'{SPARK_DATA}/segmentation/agg_data/images_nii',
                  gt=f'{SPARK_DATA}/segmentation/agg_data/segmentations_nii',
                  comp=f'{SPARK_DATA}/RSNA2022_components/segmentations_nii', ts=f'{SPARK_DATA}/binary/ts_labels'),
        landmarks=f'{SPARK_DATA}/segmentation/experiment3/landmarks',      # landmarks.py: every scan, any split
        stage1=f'{SPARK_DATA}/segmentation/training_original/inference/pipeline/stage1',   # ../../inference/stage1.py
        out=f'{SPARK_DATA}/segmentation/training_original/experiment3/level'),
    'cluster': dict(
        verse=dict(image=f'{CLUSTER_DATA}/Verse_validation/images_nii',
                   gt=f'{CLUSTER_DATA}/Verse_validation/segmentations_nii',
                   comp=f'{CLUSTER_DATA}/VerSe_components/segmentations_nii',
                   ts=f'{CLUSTER_DATA}/segmentation/validation/zero_shot/predictions'),
        rsna=dict(image=f'{CLUSTER_DATA}/agg_data/images_nii', gt=f'{CLUSTER_DATA}/agg_data/segmentations_nii',
                  comp=f'{CLUSTER_DATA}/RSNA2022_components/segmentations_nii', ts=f'{CLUSTER_DATA}/binary/ts_labels'),
        landmarks=f'{CLUSTER_DATA}/segmentation/experiment3/landmarks',
        stage1=f'{CLUSTER_DATA}/segmentation/training_original/inference/pipeline/stage1',
        out=f'{CLUSTER_DATA}/segmentation/training_original/experiment3/level'),
}

# ----------------------------------------------------------------------------------------------- levels and rules
LEVELS = [f'C{k}' for k in range(1, 8)] + [f'T{k}' for k in range(1, 13)] + [f'L{k}' for k in range(1, 6)]
REGIONS = ('C', 'T', 'L')
JUNCTIONS = ('none', 'last_cervical', 'first_thoracic', 'last_thoracic', 'first_lumbar', 'last_lumbar')
SACRUM = 26                             # VerSe number of the sacrum vertebra in the cache (TotalSegmentator's S1 +
                                        # sacrum): dropped when a scan is loaded, never named
VERSE_NAME = {**{k: f'C{k}' for k in range(1, 8)}, **{k: f'T{k - 7}' for k in range(8, 20)},
              **{k: f'L{k - 19}' for k in range(20, 25)}, 25: 'L6', 26: 'S1', 27: 'sacrum', 28: 'T13'}
# CRF states: (name, VerSe number, base level index, region index, junction index)
STATES = ([(f'C{k}', k, k - 1, 0, 1 if k == 7 else 0) for k in range(1, 8)]
          + [(f'T{k}', 7 + k, 6 + k, 1, 2 if k == 1 else 0) for k in range(1, 11)]
          + [('T11', 18, 17, 1, 0), ('T11*', 18, 17, 1, 3),         # T11* = last thoracic (11 thoracic vertebrae)
             ('T12', 19, 18, 1, 3), ('T12*', 19, 18, 1, 0),         # T12* = followed by T13
             ('T13', 28, 18, 1, 3)]
          + [(f'L{k}', 19 + k, 18 + k, 2, 4 if k == 1 else 0) for k in range(1, 5)]
          + [('L5', 24, 23, 2, 5), ('L5*', 24, 23, 2, 0), ('L6', 25, 23, 2, 5)])  # L5* = followed by L6
STATE_INDEX = {s[0]: i for i, s in enumerate(STATES)}
OUT_LABELS = [s[1] for s in STATES if not s[0].endswith('*')]           # 26 VerSe numbers, top to bottom
STATE_OUT = [OUT_LABELS.index(s[1]) for s in STATES]
P_11T, P_T13, P_L6 = 0.03, 0.03, 0.10   # priors of the transitional routes
P_SKIP = 0.02                           # prior of skipping one vertebra (missed / not a token)
SKIP_GAP = 1.3                          # decoding: a skip only where the geometry shows a missing vertebra or two in
                                        # one token (skip_gate); None = anywhere (the decoder before 2026-12-17)
SKIP_NEAR = 3                           # skip_gate compares with up to this many neighbours on each side
NEG = -1e4                              # "impossible" score inside the CRF (finite: no NaN in logsumexp)

# ----------------------------------------------------------------------------------------------- data
SRC_SPACING = 0.7                       # mm, prepared grid
SPACING = 1.5                           # mm, cache grid (= landmarks.py)
CROP = (48, 80, 80)                     # shape-encoder crop, voxels at SPACING (S-I x A-P x L-R)
CACHE_MARGIN = (30, 44, 44)             # voxels around the vertebrae in the cache crop (>= CROP / 2 + jitter)
MIN_TOKEN_ML = 0.5                      # smaller vertebra pieces are not vertebrae
FALLBACK_SHARE = 0.5                    # a TotalSegmentator vertebra is used when this share of it is uncovered
INST_MIN_SHARE = 0.2                    # a 1.5 mm voxel belongs to the vertebra with the largest share if >= this
TS_ONLY = (1, 2, 26, 27)                # C1, C2, S1, sacrum: always TotalSegmentator vertebrae (stage 1 mode too)
AIR_HU = -200.0                         # value outside the scan / beyond a cut of the view (prepare.py clips at -200)
CT_CENTRE, CT_SCALE = 300.0, 500.0      # network input = (HU - CT_CENTRE) / CT_SCALE
CONTACT_MM = 8.0                        # rib voxels this close to a vertebra touch it (TotalSegmentator's ribs end
                                        # 3-8 mm from the vertebra; C7 / L1 >= 12 mm, checked on sub-verse547)
MIN_CONTACT_VOX = 3
RIB_SEARCH_MM = 30.0                    # distance to the nearest rib: searched this far
MIN_RIB_VOX = 30                        # rib pieces smaller than this (~0.1 ml) are ignored (a 13th rib can be tiny)
RIB_MIN_MM = 15.0                       # a vertebra is rib-bearing with a visible touching rib this long
SKULL_RADIUS_MM = 40.0                  # skull point = most inferior skull voxel within this of the top vertebra's axis
LANDMARK_MIN_ML = {'skull': 5.0, 'sternum': 1.0, 'hip': 10.0, 'sacrum': 5.0}
WORKERS = 4                             # processes building the cache (up to ~6 GB each for the largest scans)
SLAB_BYTES = 2 ** 28                    # label volumes are read in slabs of this size

ALL_LANDMARKS = [                       # every feature landmark_vectors computes (see there)
    'rib_n_left', 'rib_n_right', 'rib_len_left', 'rib_len_right', 'rib_cut_left', 'rib_cut_right',
    'rib_dz_left', 'rib_dz_right', 'rib_gap_left', 'rib_gap_right', 'rib_bearing', 'ribbed_above', 'ribbed_below',
    'sacrum_mm', 'sacrum_vert', 'sacrum_seen', 'skull_mm', 'skull_vert', 'skull_seen', 'hip_mm', 'hip_seen',
    'sternum_mm', 'sternum_seen', 'gap_up', 'gap_down', 'tilt_ap', 'tilt_lr', 'bend',
    'body_ml', 'arch_ml', 'spinous_ml', 'whole_ml', 'height', 'body_depth', 'body_width',
    'first', 'last', 'cut_top', 'cut_bottom', 'no_parts']
LM_ALL = {k: i for i, k in enumerate(ALL_LANDMARKS)}
# Features the model does NOT read (--drop-landmarks default, 2026-12-17, user's choice): the sacrum anchor, the top of
# TotalSegmentator's S1 + sacrum. TotalSegmentator's sacrum is not reliable (it takes the last lumbar vertebra in some
# scans), and its top (S1's facet tips) sits at the centre of the last lumbar vertebra whatever its number: the L4 of
# VerSe test's 4-lumbar spines exactly as the L5 of train (median -2.5 mm both). The hip bones stay (user's choice).
# Runs 'level' and 'level_c1_l5' read all 40.
DROP_LANDMARKS = ('sacrum_mm', 'sacrum_vert', 'sacrum_seen')


def set_landmarks(names):
    """Choose the landmark features the model reads (a run keeps its own: config.json / checkpoint 'landmarks').
    Sets LANDMARK_NAMES, LM (name -> column of landmark_vectors' output), N_LANDMARK; call before LevelModel()."""
    global LANDMARK_NAMES, LM, LM_USE, N_LANDMARK
    unknown = [k for k in names if k not in LM_ALL]
    if unknown or not names:
        raise ValueError(f'unknown landmark features {unknown} (known: {ALL_LANDMARKS})')
    LANDMARK_NAMES = [k for k in ALL_LANDMARKS if k in set(names)]
    LM = {k: i for i, k in enumerate(LANDMARK_NAMES)}
    LM_USE = np.array([LM_ALL[k] for k in LANDMARK_NAMES], np.int64)
    N_LANDMARK = len(LANDMARK_NAMES)


set_landmarks([k for k in ALL_LANDMARKS if k not in DROP_LANDMARKS])
N_IN = 7                                # CT, body, arch, spinous, unknown, other bone, ribs

# ----------------------------------------------------------------------------------------------- model
ENC_STEM = 24
ENC_WIDTHS = (32, 64, 128, 256)         # residual stages, each stride 2: 48x80x80 -> 3x5x5
EMB = 256
D_MODEL, N_HEADS, N_LAYERS, FF_MULT, DROPOUT = 256, 8, 4, 4, 0.1
MAX_REL = 32

# ----------------------------------------------------------------------------------------------- training
EPOCHS = 100
ITERS_PER_EPOCH = 250
TOKENS_PER_BATCH = 48                   # sub-columns are added until this many vertebrae
LR = 3e-4
WEIGHT_DECAY = 1e-2
WARMUP_EPOCHS = 2
GRAD_CLIP = 1.0
AUX_WEIGHT = 0.5                        # cross-entropy of the three heads next to the CRF loss
TRANS_WEIGHT = 2.0                      # scans with transitional anatomy drawn this many times as often
P_FULL = 0.25                           # whole column (else a random sub-column)
MIN_SUB = 2                             # shortest sub-column
P_CUT_THROUGH = 0.5                     # the view cuts through the end vertebra (else between two)
CUT_RANGE = (0.15, 0.6)                 # share of that vertebra cut off
P_DROP, P_MERGE = 0.1, 0.05             # one vertebra dropped / two neighbours merged (sub-columns >= 4)
JITTER = 2.0                            # voxels, crop centre
P_ROTATE, MAX_ROTATE_DEG = 0.5, 10.0
P_SCALE, SCALE_RANGE = 0.3, (0.9, 1.1)
P_MIRROR = 0.5
P_THICK, THICK_RANGE = 0.3, (0.25, 0.75)    # mask erosion / dilation
P_BOUNDARY, BOUNDARY_AMP = 0.3, (0.1, 0.3)  # part boundaries moved
VAL_EVERY = 5
VAL_SUBCOLUMNS = 3
VAL_SEED = 1234
BEST_METRIC = ('val_score', 'val_scan_acc')
MIN_FREE_GB = 12
EXIT_LOW_RAM = 75
SEED = 0


def amp():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


# ----------------------------------------------------------------------------------------------- grammar
def grammar(skip=True):
    """(S, S) log prior of a step from state a to state b (NEG = not allowed): one level down, the transitional
    routes, or (skip) two levels down (a skipped vertebra, P_SKIP times the two steps)."""
    step = {}

    def add(a, b, p=1.0):
        step[(STATE_INDEX[a], STATE_INDEX[b])] = math.log(p)

    for k in range(1, 7):
        add(f'C{k}', f'C{k + 1}')
    add('C7', 'T1')
    for k in range(1, 10):
        add(f'T{k}', f'T{k + 1}')
    add('T10', 'T11', 1 - P_11T)
    add('T10', 'T11*', P_11T)
    add('T11', 'T12', 1 - P_T13)
    add('T11', 'T12*', P_T13)
    add('T11*', 'L1')
    add('T12', 'L1')
    add('T12*', 'T13')
    add('T13', 'L1')
    for k in range(1, 4):
        add(f'L{k}', f'L{k + 1}')
    add('L4', 'L5', 1 - P_L6)
    add('L4', 'L5*', P_L6)
    add('L5*', 'L6')
    n = len(STATES)
    one = np.full((n, n), -np.inf)
    for (a, b), v in step.items():
        one[a, b] = v
    two = np.full((n, n), -np.inf)
    for (a, b), v1 in step.items():
        for (b2, c), v2 in step.items():
            if b2 == b:
                two[a, c] = np.logaddexp(two[a, c], v1 + v2)
    trans = np.logaddexp(one, math.log(P_SKIP) + two) if skip else one
    return np.where(np.isfinite(trans), trans, NEG).astype(np.float32)


def allowed_states(label, levels, has_sacrum):
    """Bool (S,) of the CRF states a vertebra with this VerSe label can be in (all for 0 = unknown), given the
    scan's ground-truth levels (set of VerSe numbers) and whether the sacrum is in it."""
    a = np.zeros(len(STATES), bool)
    if label == 0:
        a[:] = True
        return a
    names = []
    if label == 18:                                         # T11: followed by T12, or the last thoracic (-> L1)
        names = ['T11'] if 19 in levels else ['T11*'] if 20 in levels else ['T11', 'T11*']
    elif label == 19:                                       # T12: last thoracic, or followed by T13
        names = ['T12*'] if 28 in levels else ['T12'] if 20 in levels else ['T12', 'T12*']
    elif label == 24:                                       # L5: last lumbar, or followed by L6
        names = ['L5*'] if 25 in levels else ['L5'] if has_sacrum else ['L5', 'L5*']
    else:
        names = [s[0] for s in STATES if s[1] == label and not s[0].endswith('*')]
    if not names:                                           # no state (the sacrum, dropped on loading): unknown
        a[:] = True
        return a
    for n in names:
        a[STATE_INDEX[n]] = True
    return a


def head_targets(allowed):
    """Bool (S,) of states -> (base level, region, junction) targets, -100 where the states disagree."""
    out = []
    for k in (2, 3, 4):
        vals = {STATES[s][k] for s in np.nonzero(allowed)[0]}
        out.append(vals.pop() if len(vals) == 1 else -100)
    return out


def skip_gate(st, verts):
    """Bool (L,): may the decoder skip a vertebra between tokens t-1 and t (t >= 1)? Only where the geometry shows one
    missing or two in one token: the two centres are more than SKIP_GAP x the median of up to SKIP_NEAR spacings on
    each side apart, or token t-1 or t is more than SKIP_GAP x as tall as the median of up to SKIP_NEAR neighbours on
    each side (cache extents, not cut by the view). All True when SKIP_GAP is None. VerSe gt (2026-12-17): real
    neighbours <= 1.29 in 99 %; across a dropped vertebra ~2.0, a merged token ~1.5 (spacing and height); VerSe val the
    same for 1.2 .. 1.35. Misses stage 1's partial merges that are not taller (2 RSNA scans)."""
    L = len(verts)
    if SKIP_GAP is None:
        return np.ones(L, bool)
    gate = np.zeros(L, bool)
    if L < 2:
        return gate
    cz = np.array([np.mean([st.centre[k][0] for k in ids]) for ids in verts], np.float64)
    h = np.array([max(st.zhi[k] for k in ids) - min(st.zlo[k] for k in ids) + 1 for ids in verts], np.float64)

    def ratio(x, i):
        near = np.r_[x[max(0, i - SKIP_NEAR):i], x[i + 1:i + 1 + SKIP_NEAR]]
        m = np.median(near) if len(near) else np.nan
        return x[i] / m if m > 0 else 0.0                     # nan / no neighbours: no evidence

    gap = [ratio(np.diff(cz), i) for i in range(L - 1)]        # gap[t - 1]: tokens t-1 and t
    tall = [ratio(h, j) for j in range(L)]
    for t in range(1, L):
        gate[t] = gap[t - 1] > SKIP_GAP or tall[t - 1] > SKIP_GAP or tall[t] > SKIP_GAP
    return gate


# ----------------------------------------------------------------------------------------------- small helpers
def find_volume(folder, scan):
    for ext in ('.nii.gz', '.nii'):
        p = os.path.join(folder, scan + ext)
        if os.path.exists(p):
            return p
    return None


def list_scans(folder):
    return sorted(f[:-7] if f.endswith('.nii.gz') else f[:-4] for f in os.listdir(folder)
                  if (f.endswith('.nii.gz') or f.endswith('.nii')) and '.tmp' not in f)


def read_split(column='split'):
    """split.csv -> ({train / val / test: [scan]} by `column`, {scan: row}). column 'exp2_split' = experiment 2's split,
    the same as 'split' since both are the official VerSe split (make_split.py)."""
    with open(SPLIT_CSV) as f:
        rows = list(csv.DictReader(f))
    return {s: [r['scan'] for r in rows if r[column] == s] for s in ('train', 'val', 'test')}, \
        {r['scan']: r for r in rows}


def save_npz(out, compress=False, **arrays):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f'{out[:-4]}.tmp.{os.getpid()}.npz'
    (np.savez_compressed if compress else np.savez)(tmp, **arrays)
    os.replace(tmp, out)


def free_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2 ** 20
    return float('inf')


def net_shape(shape):
    return [max(1, int(round(s * SRC_SPACING / SPACING))) for s in shape]


def load_labels(path):
    """Label volume -> uint8, read in slabs along the last axis (contiguous on disk): VerSe's ground truth is int32
    and reaches 1.4 G voxels."""
    img = nib.load(path, keep_file_open=True)
    shape = img.shape[:3]
    out = np.empty(shape, np.uint8)
    step = max(1, int(SLAB_BYTES // (shape[0] * shape[1] * max(img.get_data_dtype().itemsize, 4))))
    for a in range(0, shape[2], step):
        c = np.asarray(img.dataobj[:, :, a:a + step])
        out[:, :, a:a + step] = np.rint(c) if c.dtype.kind == 'f' else c
    return out


def scan_volumes(dataset, scan, mode, paths, test_set=None):
    """The 0.7 mm volumes of one scan, cropped to the region the cache needs: every voxel labelled by the ground
    truth, TotalSegmentator or stage 1, + CACHE_MARGIN on the 1.5 mm grid -> dict (None: nothing labelled)."""
    p = paths[dataset]
    img = nib.load(find_volume(p['image'], scan))
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    N = np.array(img.shape[:3])
    n = np.array(net_shape(N))
    vols = {'gt': load_labels(find_volume(p['gt'], scan)), 'ts': load_labels(find_volume(p['ts'], scan))}
    if mode == 'gt':
        vols['comp'] = load_labels(find_volume(p['comp'], scan))
    else:
        s1 = os.path.join(paths['stage1'], test_set)
        vols['comp'] = load_labels(find_volume(os.path.join(s1, 'components'), scan))
        vols['inst'] = load_labels(find_volume(os.path.join(s1, 'instances'), scan))
    for k, v in vols.items():
        if tuple(v.shape) != tuple(N):
            raise ValueError(f'{scan}: {k} {v.shape} vs CT {tuple(N)}')
    m = vols['gt'] > 0
    m |= vols['ts'] > 0
    if 'inst' in vols:
        m |= vols['inst'] > 0
    lo, hi = np.zeros(3, int), np.zeros(3, int)
    for ax in range(3):
        nz = np.nonzero(m.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        if not len(nz):
            return None
        a, b = out_range(nz[0], nz[-1] + 1, N[ax], n[ax])
        lo[ax], hi[ax] = max(0, a - CACHE_MARGIN[ax]), min(n[ax], b + CACHE_MARGIN[ax])
    del m
    rows = [area_rows(N[ax], n[ax], lo[ax], hi[ax]) for ax in range(3)]
    roi = tuple(slice(*input_range(r)) for r in rows)
    out = {k: v[roi].copy() for k, v in vols.items()}
    del vols
    out.update(img=img, N=N, n=n, lo=lo, hi=hi, rows=rows, roi=roi, start=[s.start for s in roi],
               inst=out.get('inst'))
    return out


# ----------------------------------------------------------------------------------------------- area resampling
def area_rows(n_in, n_out, lo, hi):
    """Rows lo .. hi-1 of the (n_out, n_in) area-averaging matrix: output voxel j = mean of input [j r, (j+1) r),
    r = n_in / n_out, with fractional overlaps -> [(first input index, weights)]."""
    r = n_in / n_out
    rows = []
    for j in range(lo, hi):
        a, b = j * r, (j + 1) * r
        i0, i1 = int(math.floor(a)), min(int(math.ceil(b)), n_in)
        w = np.array([min(b, i + 1) - max(a, i) for i in range(i0, i1)], np.float32) / r
        rows.append((i0, w))
    return rows


def area_resample(x, rows3, start3):
    """x (input box, float32) whose index 0 is input index start3[ax] per axis -> the output rows (area averages)."""
    for ax in range(3):
        rows = rows3[ax]
        xm = np.moveaxis(x, ax, 0)
        out = np.empty((len(rows),) + xm.shape[1:], np.float32)
        for j, (i0, w) in enumerate(rows):
            a = i0 - start3[ax]
            out[j] = np.tensordot(w, xm[a:a + len(w)], axes=(0, 0))
        x = np.moveaxis(out, 0, ax)
    return x


def input_range(rows):
    return rows[0][0], rows[-1][0] + len(rows[-1][1])


def out_range(a, b, n_in, n_out):
    """Output voxels whose input interval meets input [a, b)."""
    r = n_in / n_out
    return int(math.floor(a / r)), min(n_out, int(math.ceil(b / r)))


# ----------------------------------------------------------------------------------------------- vertebra tokens
def largest_piece(m):
    """The largest 26-connected piece of a mask (stray TotalSegmentator / stage 1 voxels would distort the vertebra's
    centre, size and crop)."""
    cc, k = ndimage.label(m, structure=np.ones((3, 3, 3), bool))
    if k <= 1:
        return m
    return cc == np.bincount(cc.ravel())[1:].argmax() + 1


def make_tokens(mode, comp, gt, ts, inst=None):
    """Vertebrae of one scan at 0.7 mm (uint8 volumes) -> (token map uint8 1..n top first, part map uint8 1 body
    2 arch 3 spinous 4 unknown, list of dicts with source / label / ts / voxels). See the module docstring."""
    shape = comp.shape
    tok = np.zeros(shape, np.uint8)
    part = np.zeros(shape, np.uint8)
    toks = []
    parts_ok = np.isin(comp, (1, 2, 3))
    ts = ts.copy()
    ts[ts == 27] = SACRUM                                       # S1 + sacrum = one piece
    if mode == 'gt':
        src_lab, src_mask = gt, parts_ok & (gt > 0)
    else:
        src_lab, src_mask = inst, parts_ok & (inst > 0)
    objs = ndimage.find_objects(np.where(src_mask, src_lab, 0))
    for lab, bb in enumerate(objs, 1):
        if bb is None:
            continue
        m = (src_lab[bb] == lab) & src_mask[bb]
        if mode != 'gt':
            m = largest_piece(m)
        n = int(m.sum())
        if n * SRC_SPACING ** 3 / 1000 < MIN_TOKEN_ML:
            continue
        if mode != 'gt':                                        # stage 1 piece mostly on C1 / C2 / sacrum: TS's
            if np.isin(ts[bb][m], TS_ONLY).mean() >= 0.5:
                continue
        toks.append(dict(bb=bb, m=m, source='parts', ts=0))
    covered = np.zeros(shape, bool)
    for t in toks:
        covered[t['bb']] |= t['m']
    if mode == 'gt':
        # ground-truth vertebrae without parts (C1, C2, cut, canal / spinous failures): TotalSegmentator's bone inside
        # the ground-truth vertebra (the ground truth says which vertebra it is: a TotalSegmentator label can span two
        # vertebrae where it names them wrongly, and its leftover after the neighbour would be lost); the
        # ground-truth vertebra itself where TotalSegmentator found less than half of it
        for lab, bb in enumerate(ndimage.find_objects(gt), 1):
            if bb is None:
                continue
            g = (gt[bb] == lab) & ~covered[bb]
            if (g & parts_ok[bb]).any() or g.sum() * SRC_SPACING ** 3 / 1000 < MIN_TOKEN_ML:
                continue
            m = g & (ts[bb] > 0)
            m = largest_piece(m if m.sum() >= 0.5 * g.sum() else g)
            if m.sum() * SRC_SPACING ** 3 / 1000 < MIN_TOKEN_ML:
                continue
            on = ts[bb][m]
            toks.append(dict(bb=bb, m=m, source='ts', ts=int(np.bincount(on).argmax()) if on.any() else 0))
            covered[bb] |= m
    objs = ndimage.find_objects(ts)
    for lab, bb in enumerate(objs, 1):
        if bb is None:
            continue
        whole = ts[bb] == lab
        m = largest_piece(whole & ~covered[bb])
        n = int(m.sum())
        if n * SRC_SPACING ** 3 / 1000 < MIN_TOKEN_ML or n < FALLBACK_SHARE * whole.sum():
            continue
        toks.append(dict(bb=bb, m=m, source='ts', ts=lab))
    # labels: the ground-truth vertebra holding >= 50 % of the piece; TotalSegmentator's sacrum -> S1
    for t in toks:
        g = gt[t['bb']][t['m']]
        g = g[g > 0]
        t['label'] = 0
        if len(g):
            c = np.bincount(g)
            if c.max() >= 0.5 * t['m'].sum():
                t['label'] = int(c.argmax())
        if t['label'] == 0 and t['source'] == 'ts' and t['ts'] == SACRUM:
            t['label'] = SACRUM
    # one piece per labelled vertebra: pieces with the same label are merged (TS split a vertebra, or a stage 1
    # piece and a TS piece of the same vertebra)
    merged = []
    by_label = {}
    for t in toks:
        if t['label'] and t['label'] in by_label:
            by_label[t['label']].append(t)
        else:
            merged.append(t)
            if t['label']:
                by_label[t['label']] = [t]
    final = []
    for t in merged:
        group = by_label.get(t['label'], [t]) if t['label'] else [t]
        if len(group) > 1:
            bb = tuple(slice(min(g['bb'][ax].start for g in group), max(g['bb'][ax].stop for g in group))
                       for ax in range(3))
            m = np.zeros(tuple(s.stop - s.start for s in bb), bool)
            src = np.zeros(m.shape, np.uint8)                   # 1 parts, 2 ts
            for g in group:
                sl = tuple(slice(g['bb'][ax].start - bb[ax].start, g['bb'][ax].stop - bb[ax].start) for ax in range(3))
                m[sl] |= g['m']
                src[sl][g['m']] = 1 if g['source'] == 'parts' else 2
            t = dict(bb=bb, m=m, src=src, source='parts' if (src == 1).any() else 'ts', ts=group[0]['ts'],
                     label=t['label'])
        final.append(t)
    # order top first (centroid along axis 0)
    for t in final:
        z = np.nonzero(t['m'].any((1, 2)))[0]
        w = t['m'].sum((1, 2))[z]
        t['zc'] = t['bb'][0].start + float((z * w).sum() / w.sum())
    final.sort(key=lambda t: t['zc'])
    if len(final) > 255:
        raise ValueError(f'{len(final)} vertebra pieces (uint8 map)')
    for k, t in enumerate(final, 1):
        bb, m = t['bb'], t['m']
        tok[bb][m] = k
        if 'src' in t:
            p = np.where(t['src'] == 1, comp[bb], 4).astype(np.uint8)
        elif t['source'] == 'parts':
            p = comp[bb].astype(np.uint8)
        else:
            p = np.full(m.shape, 4, np.uint8)
        part[bb][m] = p[m]
        t['voxels'] = int(m.sum())
        del t['m']
        t.pop('src', None)
    return tok, part, final


# ----------------------------------------------------------------------------------------------- ribs, landmarks
def rib_length(mask, start, spacing):
    """Geodesic length (mm) of a rib mask from its voxel `start` (26-neighbourhood, Euclidean steps)."""
    from skimage.graph import MCP_Geometric
    cost = np.where(mask, 1.0, np.inf)
    cum, _ = MCP_Geometric(cost, fully_connected=True, sampling=tuple(spacing)).find_costs([tuple(start)])
    cum = cum[np.isfinite(cum)]
    return float(cum.max()) if len(cum) else 0.0


def rib_table(ribs_full, centres_full, spacing, lo, n_full):
    """TotalSegmentator rib labels 1..24 (whole scan, 1.5 mm) -> list of ribs (each connected piece >= MIN_RIB_VOX of
    a label: side 0 left / 1 right, length mm, cut, per-slice voxel counts in cache coordinates) and the rib-id
    volume (index + 1). The rib number is only used to keep ribs apart."""
    ribs = []
    ids = np.zeros(ribs_full.shape, np.int16)
    pieces = []                                     # connected pieces of each label (a label can hold several)
    for lab, bb in enumerate(ndimage.find_objects(np.where((ribs_full >= 1) & (ribs_full <= 24), ribs_full, 0)), 1):
        if bb is None:
            continue
        cc, n_cc = ndimage.label(ribs_full[bb] == lab, structure=np.ones((3, 3, 3), bool))
        for c, cbb in enumerate(ndimage.find_objects(cc), 1):
            m = cc[cbb] == c
            if m.sum() >= MIN_RIB_VOX:
                pieces.append((lab, tuple(slice(o.start + i.start, o.start + i.stop) for o, i in zip(bb, cbb)), m))
    for lab, bb, m in pieces:
        pts = np.argwhere(m)
        world = (pts + [s.start for s in bb]) * spacing
        if len(centres_full):
            d = np.min(np.linalg.norm(world[:, None] - centres_full[None] * spacing, axis=2), 1)
            start = pts[int(d.argmin())]
        else:
            start = pts[0]
        length = rib_length(np.pad(m, 1), start + 1, spacing)
        cut = any(s.start == 0 or s.stop == n for s, n in zip(bb, n_full))
        zc = m.sum((1, 2))
        ribs.append(dict(side=0 if lab <= 12 else 1, length=length, cut=bool(cut), z0=bb[0].start - lo[0],
                         zhist=zc.astype(np.int32)))
        ids[bb][m] = len(ribs)
    return ribs, ids


def contacts(inst_full, rib_ids, ribs, centres, spacing, lo):
    """Per vertebra and side: (number of ribs touching it: >= MIN_CONTACT_VOX rib voxels within CONTACT_MM, index of
    the main one (most such voxels) or -1, S-I offset of its touching voxels from the vertebra centre in mm, distance
    to the nearest rib voxel of that side in mm (at most RIB_SEARCH_MM), z of that voxel (cache coordinates))."""
    n_tok = len(centres)
    out = np.zeros((n_tok, 2, 5), np.float32)
    out[:, :, 1] = -1
    out[:, :, 3] = RIB_SEARCH_MM
    out[:, :, 4] = np.nan
    if not ribs:
        return out
    side_of = np.array([-1] + [r['side'] for r in ribs], np.int8)          # rib id (index + 1) -> side
    pad = int(math.ceil(RIB_SEARCH_MM / min(spacing))) + 1
    for k, bb in enumerate(ndimage.find_objects(inst_full, max_label=n_tok)):
        if bb is None:
            continue
        box = tuple(slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(bb, inst_full.shape))
        rid = rib_ids[box]
        if not rid.any():
            continue
        d = ndimage.distance_transform_edt(inst_full[box] != k + 1, sampling=spacing)
        sides = side_of[rid]
        for side in (0, 1):
            ms = sides == side
            if not ms.any():
                continue
            i = int(np.argmin(np.where(ms, d, np.inf)))
            dmin = float(d.flat[i])
            if dmin <= RIB_SEARCH_MM:
                out[k, side, 3] = dmin
                out[k, side, 4] = np.unravel_index(i, d.shape)[0] + box[0].start - lo[0]
            near = ms & (d <= CONTACT_MM)
            if not near.any():
                continue
            r_near = rid[near]
            cnt = np.bincount(r_near, minlength=len(ribs) + 1)
            cand = np.nonzero(cnt >= MIN_CONTACT_VOX)[0]
            cand = cand[cand > 0]
            if not len(cand):
                continue
            main = int(cand[cnt[cand].argmax()])
            z = np.nonzero(near)[0][r_near == main] + box[0].start - lo[0]
            out[k, side, :3] = (len(cand), main - 1, (z.mean() - centres[k][0]) * spacing[0])
    return out


def sacrum_point(sac07, start, N, n, lo):
    """Top of TotalSegmentator's S1 + sacrum (0.7 mm mask whose index 0 is voxel `start` of the scan) -> cache
    coordinates (z y x) on the 1.5 mm grid, NaN when not in the scan (or too small)."""
    if sac07.sum() * SRC_SPACING ** 3 / 1000 < LANDMARK_MIN_ML['sacrum']:
        return np.full(3, np.nan, np.float32)
    z = np.nonzero(sac07.any((1, 2)))[0]
    z0 = z[0]
    slab = sac07[z0:z0 + int(round(3 * SPACING / SRC_SPACING))]
    yx = np.argwhere(slab)[:, 1:].mean(0)
    p07 = np.array([z0 - 0.5, yx[0], yx[1]]) + start  # the top edge of the first slice
    return ((p07 + 0.5) * np.array(n) / np.array(N) - 0.5 - lo).astype(np.float32)


def landmark_points(mus_full, ribs_full, top_centre, spacing, lo):
    """Points (cache coordinates, z y x) of the skull (most inferior skull voxel near the top vertebra's axis), the
    top of the sternum and of the hip bones; NaN when not in the scan (or too small)."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    out = {}

    def top_point(m):
        z = np.nonzero(m.any((1, 2)))[0]
        if not len(z):
            return np.full(3, np.nan)
        z0 = z[0]
        slab = m[z0:z0 + 3]
        yx = np.argwhere(slab)[:, 1:].mean(0)
        return np.array([z0, yx[0], yx[1]], np.float32) - lo

    skull = mus_full == 23
    p = np.full(3, np.nan, np.float32)
    if skull.sum() * vox_ml >= LANDMARK_MIN_ML['skull'] and top_centre is not None:
        pts = np.argwhere(skull)
        c = np.asarray(top_centre) + lo
        r = np.sqrt((((pts[:, 1:] - c[1:]) * spacing[1:]) ** 2).sum(1))
        near = pts[r <= SKULL_RADIUS_MM]
        if len(near):
            p = near[near[:, 0].argmax()].astype(np.float32) - lo
    out['skull'] = p
    for name, m in (('sternum', ribs_full == 25), ('hip', np.isin(mus_full, (9, 10)))):
        out[name] = top_point(m) if m.sum() * vox_ml >= LANDMARK_MIN_ML[name] else np.full(3, np.nan, np.float32)
    return out


# ----------------------------------------------------------------------------------------------- cache
def cache_path(cache, mode, dataset, scan):
    return os.path.join(cache, mode, f'{dataset}__{scan}.npz')


def tokens_path(cache, mode, dataset, scan):
    return os.path.join(cache, mode, f'{dataset}__{scan}.tokens.npz')


def cached(job):
    """The cache of a job is there: the scan's .npz and, when the job keeps tokens, its .tokens.npz. A scan cached for
    training has no tokens file, so one that is a test scan now (another split) is built again, with it."""
    dataset, scan, mode, _, cache, _, keep_tokens = job
    return os.path.exists(cache_path(cache, mode, dataset, scan)) and (
        not keep_tokens or os.path.exists(tokens_path(cache, mode, dataset, scan)))


def cache_scan(job):
    """One scan -> <cache>/<mode>/<dataset>__<scan>.npz (see the module docstring); keep_tokens: also the 0.7 mm
    vertebra map (<scan>.tokens.npz, for test.py's level maps). job = (dataset, scan, mode, paths, cache, test set of
    stage 1 or None, keep_tokens)."""
    dataset, scan, mode, paths, cache, test_set, keep_tokens = job
    out = cache_path(cache, mode, dataset, scan)
    if cached(job):
        return scan, 'cached'
    torch.set_num_threads(2)
    v = scan_volumes(dataset, scan, mode, paths, test_set)
    if v is None:
        return scan, 'no vertebra'
    tok07, part07, toks = make_tokens(mode, v['comp'], v['gt'], v['ts'], v['inst'])
    if not toks:
        return scan, 'no vertebra'
    gt, ts, img, N, n, lo1, hi1, start1 = (v[k] for k in ('gt', 'ts', 'img', 'N', 'n', 'lo', 'hi', 'start'))
    del v
    levels = set(int(x) for x in np.nonzero(np.bincount(gt.ravel()))[0] if x > 0)
    spacing = SRC_SPACING * N / n
    # ground-truth vertebrae (scored by test.py): label, voxels, the vertebra (token) holding most of it (cache id,
    # -1 none) and its share, TotalSegmentator's label on most of it (0 = none), that label's share, TotalSegmentator's
    # coverage (any label)
    gt_tab = []
    for g, bb in enumerate(ndimage.find_objects(gt), 1):
        if bb is None:
            continue
        m = gt[bb] == g
        cnt = int(m.sum())
        tk = np.bincount(tok07[bb][m], minlength=len(toks) + 1)
        main = int(tk[1:].argmax()) + 1 if tk[1:].any() else 0
        tl = np.bincount(ts[bb][m])
        cover = 1 - tl[0] / cnt
        tl[0] = 0
        gt_tab.append((g, cnt, main - 1, tk[main] / cnt if main else 0.0, int(tl.argmax()), tl.max() / cnt, cover))
    gt_tab = np.array(gt_tab, np.float64).reshape(-1, 7)
    if keep_tokens:
        save_npz(tokens_path(cache, mode, dataset, scan), compress=True, tokens=tok07, start=np.array(start1),
                 shape=N)
    # the cache box: every vertebra + CACHE_MARGIN on the 1.5 mm grid (inside the loaded region lo1 .. hi1)
    lo, hi = np.zeros(3, int), np.zeros(3, int)
    for ax in range(3):
        nz = np.nonzero(tok07.any(axis=tuple(a for a in range(3) if a != ax)))[0] + start1[ax]
        a, b = out_range(nz[0], nz[-1] + 1, N[ax], n[ax])
        lo[ax], hi[ax] = max(lo1[ax], a - CACHE_MARGIN[ax]), min(hi1[ax], b + CACHE_MARGIN[ax])
    rows = [area_rows(N[ax], n[ax], lo[ax], hi[ax]) for ax in range(3)]
    ins = [input_range(r) for r in rows]
    start = [a for a, _ in ins]
    sub = tuple(slice(a - s0, b - s0) for (a, b), s0 in zip(ins, start1))
    tok07, part07, ts = tok07[sub], part07[sub], ts[sub]
    roi = tuple(slice(a, b) for a, b in ins)

    # the cache box on the 1.5 mm grid (lo .. hi; the 0.7 mm arrays hold its input region, index 0 = start)
    ct15 = area_resample(np.asarray(img.dataobj[roi], dtype=np.float32), rows, start).astype(np.float16)
    parts15 = np.stack([area_resample((part07 == c).astype(np.float32), rows, start) for c in (1, 2, 3, 4)])
    parts15 = np.clip(np.rint(parts15 * 255), 0, 255).astype(np.uint8)
    shape15 = tuple(hi - lo)
    best = np.zeros(shape15, np.float32)
    inst15 = np.zeros(shape15, np.uint8)
    for k, bb in enumerate(ndimage.find_objects(tok07), 1):
        if bb is None:
            continue
        # output voxels of this vertebra, their input box
        o = [out_range(bb[ax].start + start[ax], bb[ax].stop + start[ax], N[ax], n[ax]) for ax in range(3)]
        o = [(max(a, lo[ax]), min(b, hi[ax])) for ax, (a, b) in enumerate(o)]
        rk = [area_rows(N[ax], n[ax], o[ax][0], o[ax][1]) for ax in range(3)]
        ik = [input_range(r) for r in rk]
        sub = tok07[tuple(slice(a - s0, b - s0) for (a, b), s0 in zip(ik, start))] == k
        frac = area_resample(sub.astype(np.float32), rk, [a for a, _ in ik])
        osl = tuple(slice(a - l, b - l) for (a, b), l in zip(o, lo))
        upd = frac > best[osl]
        inst15[osl][upd] = k
        best[osl] = np.maximum(best[osl], frac)
    inst15[best < INST_MIN_SHARE] = 0
    del best, tok07, part07, gt

    # per vertebra on the 1.5 mm grid (cache coordinates)
    n_tok = len(toks)
    fr = parts15.astype(np.float32) / 255.0
    centre = np.full((n_tok, 3), np.nan, np.float32)
    zlo, zhi = np.zeros(n_tok, np.int32), np.zeros(n_tok, np.int32)
    hist_off, hists = [0], []
    size = np.zeros((n_tok, 3), np.float32)           # height, body depth, body width (mm)
    objs = ndimage.find_objects(inst15, max_label=n_tok)
    for k, bb in enumerate(objs):
        if bb is None:                                  # too thin to own a 1.5 mm voxel: no token
            hists.append(np.zeros((0, 4), np.float32))
            hist_off.append(hist_off[-1])
            continue
        mk = inst15[bb] == k + 1
        f = fr[(slice(None),) + bb] * mk                # (4, ...)
        w = f.sum(0)
        g = np.argwhere(w > 0)
        centre[k] = (g * w[w > 0][:, None]).sum(0) / w.sum() + [s.start for s in bb]
        zlo[k], zhi[k] = bb[0].start, bb[0].stop - 1
        h = f.sum((2, 3)).T                             # (slices, 4)
        hists.append(h.astype(np.float32))
        hist_off.append(hist_off[-1] + len(h))
        body = f[0] > 0.5 if toks[k]['source'] == 'parts' and (f[0] > 0.5).any() else w > 0.5
        size[k, 0] = (bb[0].stop - bb[0].start) * spacing[0]
        if body.any():
            idx = np.argwhere(body)
            size[k, 1] = (idx[:, 1].max() - idx[:, 1].min() + 1) * spacing[1]
            size[k, 2] = (idx[:, 2].max() - idx[:, 2].min() + 1) * spacing[2]
    keep = ~np.isnan(centre[:, 0])

    # landmarks (whole scan on the 1.5 mm grid of landmarks.py)
    lm_dir = os.path.join(paths['landmarks'], dataset)
    ribs_full = np.asarray(nib.load(os.path.join(lm_dir, 'ribs', f'{scan}.nii.gz')).dataobj).astype(np.uint8)
    mus_full = np.asarray(nib.load(os.path.join(lm_dir, 'muscles', f'{scan}.nii.gz')).dataobj).astype(np.uint8)
    if tuple(ribs_full.shape) != tuple(n) or tuple(mus_full.shape) != tuple(n):
        raise ValueError(f'{scan}: landmark grid {ribs_full.shape} vs {tuple(n)}')
    inst_full = np.zeros(tuple(n), np.uint8)
    inst_full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = inst15
    centres_full = centre[keep] + lo
    ribs, rib_ids = rib_table(ribs_full, centres_full, spacing, lo, n)
    con = contacts(inst_full, rib_ids, ribs, np.nan_to_num(centre), spacing, lo)
    top = centre[keep][0] if keep.any() else None
    points = landmark_points(mus_full, ribs_full, top, spacing, lo)
    # sacrum: the top of the sacrum vertebra (TotalSegmentator's S1 + sacrum minus the vertebrae with parts: its raw
    # mask can reach into an L6), else of TotalSegmentator's raw mask
    sac = [k for k, t in enumerate(toks) if t['source'] == 'ts' and t['ts'] == SACRUM and keep[k]]
    if sac:
        m = inst15 == max(sac, key=lambda k: toks[k]['voxels']) + 1
        z0 = int(np.nonzero(m.any((1, 2)))[0][0])
        yx = np.argwhere(m[z0:z0 + 3])[:, 1:].mean(0)
        points['sacrum'] = np.array([z0 - 0.5, yx[0], yx[1]], np.float32)
    else:
        points['sacrum'] = sacrum_point(np.isin(ts, (26, 27)), start, N, n, lo)
    ribs15 = ((ribs_full >= 1) & (ribs_full <= 24))[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.uint8)
    del ribs_full, mus_full, inst_full, rib_ids

    labels = np.array([t['label'] for t in toks], np.int16)
    has_sacrum = bool(SACRUM in labels[keep]) or not np.isnan(points['sacrum'][0])
    allowed = np.stack([allowed_states(int(l), levels, has_sacrum) for l in labels])
    targets = np.array([head_targets(a) for a in allowed], np.int16)
    meta = dict(scan=scan, dataset=dataset, mode=mode, levels=sorted(levels), native_shape=N.tolist(),
                full_shape=n.tolist(), spacing=spacing.tolist())
    rib_off = np.cumsum([0] + [len(r['zhist']) for r in ribs])
    save_npz(out, ct=ct15, parts=parts15, inst=inst15, ribs=ribs15, lo=lo, hi=hi, keep=keep,
             centre=centre, zlo=zlo, zhi=zhi, size=size, hist=np.concatenate(hists) if hists else np.zeros((0, 4)),
             hist_off=np.array(hist_off), source=np.array([t['source'] == 'ts' for t in toks]),
             ts_label=np.array([t['ts'] for t in toks], np.int16), labels=labels, voxels07=np.array(
                 [t['voxels'] for t in toks], np.int64), allowed=allowed, targets=targets, contacts=con,
             rib_side=np.array([r['side'] for r in ribs], np.int8), rib_len=np.array([r['length'] for r in ribs],
                                                                                      np.float32),
             rib_cut=np.array([r['cut'] for r in ribs], bool), rib_z0=np.array([r['z0'] for r in ribs], np.int32),
             rib_hist=np.concatenate([r['zhist'] for r in ribs]) if ribs else np.zeros(0, np.int32),
             rib_off=rib_off, gt_tab=gt_tab, **{f'pt_{k}': v for k, v in points.items()}, meta=json.dumps(meta))
    return scan, 'built'


def build_cache(jobs, what):
    todo = [j for j in jobs if not cached(j)]
    if not todo:
        return []
    os.makedirs(os.path.dirname(cache_path(todo[0][4], todo[0][2], 'x', 'x')), exist_ok=True)
    print(f'building the level cache for {len(todo)} {what} scans ({WORKERS} processes)', flush=True)
    t0 = time.time()
    bad = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(cache_scan, j): j for j in todo}
        for i, f in enumerate(futs):
            try:
                scan, status = f.result()
            except Exception as e:  # noqa: BLE001 -- one bad scan must not stop the others
                scan, status = futs[f][1], f'{type(e).__name__}: {e}'
            if status not in ('built', 'cached'):
                bad.append((scan, status))
            if (i + 1) % 25 == 0:
                print(f'  {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)', flush=True)
    if bad:
        print(f'  not cached: {bad}', flush=True)
    return bad


# ----------------------------------------------------------------------------------------------- scans in memory
class Scan:
    """One cached scan: volumes on the GPU, vertebra / rib tables in numpy."""

    def __init__(self, path, device, split_row=None):
        d = np.load(path)
        self.meta = json.loads(str(d['meta']))
        self.name, self.dataset = self.meta['scan'], self.meta['dataset']
        self.levels = set(self.meta['levels'])
        self.ct = torch.from_numpy(d['ct']).to(device)[None, None]            # (1, 1, D, H, W) float16 HU
        self.parts = torch.from_numpy(d['parts']).to(device)[None]            # (1, 4, D, H, W) uint8
        self.inst = torch.from_numpy(d['inst']).to(device)[None, None]        # (1, 1, D, H, W) uint8
        self.ribs = torch.from_numpy(d['ribs']).to(device)[None, None]        # (1, 1, D, H, W) uint8
        self.shape = tuple(self.ct.shape[2:])
        self.spacing = np.array(self.meta['spacing'], np.float32)
        lo = d['lo']
        full = np.array(self.meta['full_shape'])
        self.fov = (float(-lo[0]) - 0.5, float(full[0] - lo[0]) - 0.5)       # the scan's own top / bottom (z)
        keep = d['keep']
        for k in ('centre', 'zlo', 'zhi', 'size', 'source', 'ts_label', 'labels', 'contacts', 'voxels07'):
            setattr(self, k, d[k])
        self.hist, self.hist_off = d['hist'], d['hist_off']
        self.rib_side, self.rib_len, self.rib_cut = d['rib_side'], d['rib_len'], d['rib_cut']
        self.rib_z0, self.rib_hist, self.rib_off = d['rib_z0'], d['rib_hist'], d['rib_off']
        self.points = {k: d[f'pt_{k}'] for k in ('skull', 'sternum', 'hip', 'sacrum')}
        # the sacrum is not an input vertebra (module docstring): its token leaves the sequence, its bone the masks
        if self.meta['mode'] == 'gt':
            sac = keep & (self.labels == SACRUM)
        else:                                                                 # stage 1: no ground truth used
            sac = keep & self.source & (self.ts_label == SACRUM)
        has_sacrum = bool(SACRUM in self.labels[keep]) or not np.isnan(self.points['sacrum'][0])   # as the cache
        keep = keep & ~sac
        self.dropped = np.nonzero(sac)[0]
        for k in self.dropped:
            self.inst[self.inst == k + 1] = 0
        self.idx = np.nonzero(keep)[0]                                        # cache ids of the vertebrae, top first
        # CRF targets for the current states (the cache's were made with the S1 state)
        self.allowed = np.stack([allowed_states(int(l), self.levels, has_sacrum) for l in self.labels]) \
            if len(self.labels) else np.zeros((0, len(STATES)), bool)
        self.targets = np.array([head_targets(a) for a in self.allowed], np.int16).reshape(-1, 3)
        self.gt_tab = d['gt_tab'] if 'gt_tab' in d else np.zeros((0, 7))
        self.n = len(self.idx)
        self.anatomy = (split_row or {}).get('anatomy', '')
        self.transitional = self.anatomy not in ('', 'normal')

    def zhist(self, k):
        return self.hist[self.hist_off[k]:self.hist_off[k + 1]]

    def rib_visible(self, r, z_top, z_bot):
        """Share of rib r's voxels inside the view."""
        h = self.rib_hist[self.rib_off[r]:self.rib_off[r + 1]].astype(np.float32)
        z = self.rib_z0[r] + np.arange(len(h))
        tot = h.sum()
        return float(h[(z >= z_top) & (z <= z_bot)].sum() / tot) if tot > 0 else 0.0


def load_scans(names, dataset, mode, cache, device, rows):
    out = []
    for s in names:
        p = cache_path(cache, mode, dataset, s)
        if os.path.exists(p):
            st = Scan(p, device, rows.get(s))
            if st.n:
                out.append(st)
    return out


# ----------------------------------------------------------------------------------------------- samples
def sample_view(st, rng, full=False, damage=True):
    """A sub-column of the scan -> (vertebrae: list of tuples of cache ids, (z_top, z_bot) view, hidden cache ids
    (bone removed from the masks)). damage: a vertebra may be dropped (P_DROP) or two merged (P_MERGE)."""
    n = st.n
    if full or n == 1 or rng.random() < P_FULL:
        i0, i1 = 0, n
    else:
        length = int(rng.integers(min(MIN_SUB, n), n + 1))
        i0 = int(rng.integers(0, n - length + 1))
        i1 = i0 + length
    z_top, z_bot = st.fov
    ids = list(st.idx[i0:i1])
    if i0 > 0:
        k, prev = st.idx[i0], st.idx[i0 - 1]
        if rng.random() < P_CUT_THROUGH:
            z_top = st.zlo[k] + rng.uniform(*CUT_RANGE) * (st.zhi[k] - st.zlo[k] + 1) - 0.5
        else:
            a, b = min(st.zhi[prev] + 0.5, st.zlo[k] - 0.5), st.zlo[k] - 0.5
            z_top = rng.uniform(a, b) if b > a else b
    if i1 < n:
        k, nxt = st.idx[i1 - 1], st.idx[i1]
        if rng.random() < P_CUT_THROUGH:
            z_bot = st.zhi[k] - rng.uniform(*CUT_RANGE) * (st.zhi[k] - st.zlo[k] + 1) + 0.5
        else:
            a, b = st.zhi[k] + 0.5, max(st.zlo[nxt] - 0.5, st.zhi[k] + 0.5)
            z_bot = rng.uniform(a, b) if b > a else a
    if z_bot - z_top < 4:
        z_top, z_bot = st.fov
        ids = list(st.idx)
    verts = [(int(k),) for k in ids]
    hidden = []
    if full or not damage or len(verts) < 4:
        return verts, (z_top, z_bot), hidden
    if rng.random() < P_DROP:
        j = int(rng.integers(1, len(verts) - 1))
        hidden.extend(verts.pop(j))
    if rng.random() < P_MERGE and len(verts) >= 4:
        j = int(rng.integers(1, len(verts) - 2))
        verts[j:j + 2] = [verts[j] + verts[j + 1]]
    return verts, (z_top, z_bot), hidden


def val_views(st):
    """The whole column and VAL_SUBCOLUMNS fixed sub-columns (deterministic per scan)."""
    rng = np.random.default_rng(VAL_SEED + sum(map(ord, st.name)))
    views = [sample_view(st, rng, full=True)]
    for _ in range(VAL_SUBCOLUMNS if st.n > 2 else 0):
        v = sample_view(st, rng, damage=False)
        while len(v[0]) == st.n:                                 # a real sub-column, not the whole one again
            v = sample_view(st, rng, damage=False)
        views.append(v)
    return views


def landmark_vectors(st, verts, view, mirror):
    """(len(verts), N_LANDMARK) float32: the LANDMARK_NAMES columns (set_landmarks) of the ALL_LANDMARKS table, from
    what the view (z_top .. z_bot) shows:
      rib_*_left / _right  touching ribs (0 / 0.5 / 1 for 0 / 1 / 2+), visible length of the main one / 100 mm, it
                           is cut (scan edge or view), S-I offset of its contact from the centre / 20 mm, distance to
                           the nearest rib / 20 mm (RIB_SEARCH_MM when none or out of view). Mirror swaps the sides.
      rib_bearing          a touching rib with >= RIB_MIN_MM visible; ribbed_above / _below: rib-bearing vertebrae
                           above / below in the view / 12
      sacrum_mm / _vert    distance along the spine (centre to centre, then to the point) to the top of the sacrum
                           / 300 mm and in median vertebra gaps / 25 (negative below it); skull_*: the same from the
                           skull's lowest point near the top vertebra; *_seen: the point is in the view (else 0)
      hip_mm, sternum_mm   S-I distance from the centre to the top of the hip bones / sternum / 300 mm (+ = below)
                           (sacrum_*: not read by default, DROP_LANDMARKS)
      gap_up / _down       distance to the neighbour centres / 40 mm (0 at the ends of the view)
      tilt_ap / _lr, bend  spine direction at the vertebra (unit vector parts), sagittal bend (rad / 0.5)
      *_ml, height, body_* visible body / arch / spinous / whole volume / 50 ml, height and body depth / width / 50 mm
      first, last, cut_*   first / last of the view, share cut off at the top / bottom, no_parts (TS mask)"""
    z_top, z_bot = view
    sp = st.spacing
    L = len(verts)
    out = np.zeros((L, len(ALL_LANDMARKS)), np.float32)
    cz = np.zeros(L, np.float32)
    cyx = np.zeros((L, 2), np.float32)
    vol = np.zeros((L, 4), np.float32)
    height = np.zeros(L, np.float32)
    cut = np.zeros((L, 2), np.float32)
    ribs = np.zeros((L, 2, 4), np.float32)          # per side: n, visible length, cut, dz
    gap = np.full((L, 2), RIB_SEARCH_MM, np.float32)
    vox_ml = float(np.prod(sp)) / 1000.0
    for j, ids in enumerate(verts):
        zs, ws = [], []
        for k in ids:
            h = st.zhist(k)
            z = st.zlo[k] + np.arange(len(h))
            vis = (z >= z_top) & (z <= z_bot)
            vol[j] += h[vis].sum(0) * vox_ml
            zs.append(z[vis])
            ws.append(h[vis].sum(1))
            span = max(st.zhi[k] - st.zlo[k] + 1, 1)
            cut[j, 0] = max(cut[j, 0], np.clip((z_top - st.zlo[k] + 0.5) / span, 0, 1))
            cut[j, 1] = max(cut[j, 1], np.clip((st.zhi[k] + 0.5 - z_bot) / span, 0, 1))
            for side in (0, 1):
                n_c, r, dz, dmin, zmin = st.contacts[k, side]
                if not np.isnan(zmin) and z_top <= zmin <= z_bot:
                    gap[j, side] = min(gap[j, side], dmin)
                if r < 0 or n_c <= 0:
                    continue
                zc = st.centre[k][0] + dz / sp[0]
                if not (z_top <= zc <= z_bot):
                    continue
                vis_share = st.rib_visible(int(r), z_top, z_bot)
                ln = st.rib_len[int(r)] * vis_share
                if ln >= ribs[j, side, 1]:
                    ribs[j, side] = (n_c, ln, float(st.rib_cut[int(r)] or vis_share < 0.98), dz)
        zz, ww = np.concatenate(zs), np.concatenate(ws)
        cz[j] = (zz * ww).sum() / ww.sum() if ww.sum() > 0 else st.centre[ids[0]][0]
        height[j] = (zz.max() - zz.min() + 1) * sp[0] if len(zz) else 0.0
        tot = sum(st.zhist(k).sum() for k in ids)
        cyx[j] = sum(st.centre[k][1:] * st.zhist(k).sum() for k in ids) / max(tot, 1e-6)
    c_mm = np.concatenate([cz[:, None], cyx], 1) * sp                  # (L, 3) centres in mm
    gaps = np.linalg.norm(np.diff(c_mm, axis=0), axis=1) if L > 1 else np.zeros(0)
    arc = np.concatenate([[0.0], np.cumsum(gaps)])
    unit = max(float(np.median(gaps)) if len(gaps) else float(height.mean()), 5.0)
    bearing = (np.maximum(ribs[:, 0, 1], ribs[:, 1, 1]) >= RIB_MIN_MM).astype(np.float32)
    cum = np.cumsum(bearing)
    points = {}
    for name, p in st.points.items():               # landmark points in the view, in mm
        if not np.isnan(p[0]) and z_top <= p[0] <= z_bot:
            points[name] = p * sp
    for j in range(L):
        o = out[j]
        for side in (0, 1):
            s = 1 - side if mirror else side
            n_c, ln, ct_, dz = ribs[j, side]
            o[LM_ALL['rib_n_left'] + s] = min(n_c, 2) / 2
            o[LM_ALL['rib_len_left'] + s] = ln / 100
            o[LM_ALL['rib_cut_left'] + s] = ct_
            o[LM_ALL['rib_dz_left'] + s] = dz / 20
            o[LM_ALL['rib_gap_left'] + s] = gap[j, side] / 20
        o[LM_ALL['rib_bearing']] = bearing[j]
        o[LM_ALL['ribbed_above']] = (cum[j] - bearing[j]) / 12
        o[LM_ALL['ribbed_below']] = (cum[-1] - cum[j]) / 12
        if 'sacrum' in points:
            pm = points['sacrum']
            above = [i for i in range(L) if c_mm[i, 0] < pm[0]]
            if j in above:
                a = above[-1]
                d = arc[a] - arc[j] + np.linalg.norm(c_mm[a] - pm)
            else:
                d = -np.linalg.norm(c_mm[j] - pm)
            o[LM_ALL['sacrum_mm']], o[LM_ALL['sacrum_vert']], o[LM_ALL['sacrum_seen']] = d / 300, d / unit / 25, 1.0
        if 'skull' in points:
            d = arc[j] - arc[0] + np.linalg.norm(c_mm[0] - points['skull'])
            o[LM_ALL['skull_mm']], o[LM_ALL['skull_vert']], o[LM_ALL['skull_seen']] = d / 300, d / unit / 25, 1.0
        for name in ('hip', 'sternum'):
            if name in points:
                o[LM_ALL[f'{name}_mm']], o[LM_ALL[f'{name}_seen']] = (points[name][0] - c_mm[j, 0]) / 300, 1.0
        o[LM_ALL['gap_up']] = gaps[j - 1] / 40 if j > 0 else 0.0
        o[LM_ALL['gap_down']] = gaps[j] / 40 if j < L - 1 else 0.0
        t = c_mm[min(j + 1, L - 1)] - c_mm[max(j - 1, 0)]
        if np.linalg.norm(t) > 1e-3:
            t = t / np.linalg.norm(t)
            o[LM_ALL['tilt_ap']] = t[1]
            o[LM_ALL['tilt_lr']] = -t[2] if mirror else t[2]
        if 0 < j < L - 1:
            u, v = c_mm[j] - c_mm[j - 1], c_mm[j + 1] - c_mm[j]
            o[LM_ALL['bend']] = math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1]) / 0.5
        o[LM_ALL['body_ml']:LM_ALL['spinous_ml'] + 1] = vol[j, :3] / 50     # 0 for a vertebra without parts
        o[LM_ALL['whole_ml']] = vol[j].sum() / 50
        o[LM_ALL['height']] = height[j] / 50
        sz = st.size[list(verts[j])].max(0)
        o[LM_ALL['body_depth']], o[LM_ALL['body_width']] = sz[1] / 50, sz[2] / 50
        o[LM_ALL['first']], o[LM_ALL['last']] = float(j == 0), float(j == L - 1)
        o[LM_ALL['cut_top']], o[LM_ALL['cut_bottom']] = cut[j]
        o[LM_ALL['no_parts']] = float(any(st.source[k] for k in verts[j]))
    return out[:, LM_USE]


# ----------------------------------------------------------------------------------------------- crops
_GRID = {}


def crop_grid(device):
    if device not in _GRID:
        u = [torch.arange(p, dtype=torch.float32, device=device) - (p - 1) / 2 for p in CROP]
        _GRID[device] = torch.stack(torch.meshgrid(*u, indexing='ij')).reshape(3, -1)
    return _GRID[device]


def rotation(rng):
    a = np.eye(3)
    if rng is None:
        return a
    if rng.random() < P_ROTATE:
        x, y, z = np.deg2rad(rng.uniform(-MAX_ROTATE_DEG, MAX_ROTATE_DEG, 3))
        rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
        a = rx @ ry @ rz
    if rng.random() < P_SCALE:
        a = a * rng.uniform(*SCALE_RANGE)
    return a


def lowfreq_noise(channels, rng, device, n=4):
    g = torch.from_numpy(rng.standard_normal((1, channels, n, n, n))).float().to(device)
    return F.interpolate(g, size=CROP, mode='trilinear', align_corners=False)[0]


def corrupt_parts(p, rng):
    """p (4, *CROP) this vertebra's part fractions -> eroded / dilated, part boundaries moved (as four_colour)."""
    bone = p.sum(0).clamp(max=1)
    if float(bone.sum()) < 1:
        return p
    hard = False
    lab = p.argmax(0)
    if rng.random() < P_BOUNDARY:
        frac = F.avg_pool3d(p[None], 3, 1, 1)[0] / F.avg_pool3d(bone[None, None], 3, 1, 1)[0].clamp_min(1e-3)
        lab = (frac + rng.uniform(*BOUNDARY_AMP) * lowfreq_noise(4, rng, p.device)).argmax(0)
        hard = True
    if rng.random() < P_THICK:
        smooth = F.avg_pool3d(bone[None, None], 3, 1, 1)[0, 0]
        bone = (smooth > rng.uniform(*THICK_RANGE)).float()
        hard = True
    if hard:
        if float(p[:3].sum()) < 1e-3:                   # parts unknown: stays unknown
            lab = torch.full_like(lab, 3)
        p = F.one_hot(lab, 4).permute(3, 0, 1, 2).float() * bone
    return p


def intensity_aug(x, rng):
    if rng.random() < 0.15:
        x = x * rng.uniform(0.9, 1.1)
    if rng.random() < 0.15:
        x = x + rng.uniform(-0.1, 0.1)
    if rng.random() < 0.1:
        x = x + torch.randn_like(x) * rng.uniform(0, 0.05)
    return x


def make_crops(st, verts, view, hidden, mirror, rng):
    """-> x (L, N_IN, *CROP) float, own (L, 1, *CROP) float: crops around every vertebra of the view (see the module
    docstring). rng None: no augmentation."""
    dev = st.ct.device
    L = len(verts)
    z_top, z_bot = view
    g = crop_grid(dev)
    centres, mats = [], []
    for ids in verts:
        c = np.mean([st.centre[k] for k in ids], 0)
        zc = (min(st.zlo[k] for k in ids) + max(st.zhi[k] for k in ids)) / 2
        c = np.array([zc, c[1], c[2]], np.float64)
        if rng is not None:
            c = c + rng.uniform(-JITTER, JITTER, 3)
        centres.append(c)
        mats.append(rotation(rng))
    src = (torch.tensor(np.array(centres), dtype=torch.float32, device=dev)[:, :, None]
           + torch.tensor(np.array(mats), dtype=torch.float32, device=dev) @ g[None])      # (L, 3, P)
    zmin = max(0, int(math.floor(float(src[:, 0].min()))) - 1)
    zmax = min(st.shape[0], int(math.ceil(float(src[:, 0].max()))) + 2)
    if zmax - zmin < 2:
        zmin, zmax = max(0, min(zmin, st.shape[0] - 2)), min(st.shape[0], max(zmin, 0) + 2)
    block = (slice(None), slice(None), slice(zmin, zmax))
    bshape = torch.tensor([zmax - zmin, st.shape[1], st.shape[2]], dtype=torch.float32, device=dev)
    rel = src - torch.tensor([zmin, 0, 0], dtype=torch.float32, device=dev)[None, :, None]
    coords = (2 * rel / (bshape[None, :, None] - 1).clamp_min(1) - 1).flip(1)            # x y z order
    coords = coords.permute(0, 2, 1).reshape(1, L * CROP[0], CROP[1], CROP[2], 3)
    vol = torch.cat([st.ct[block].float() - AIR_HU, st.parts[block].float() / 255.0,
                     st.ribs[block].float()], 1)
    s = F.grid_sample(vol, coords, mode='bilinear', padding_mode='zeros', align_corners=True)[0]
    inst = F.grid_sample(st.inst[block].float(), coords, mode='nearest', padding_mode='zeros',
                         align_corners=True)[0, 0]
    s = s.view(6, L, *CROP).transpose(0, 1)                                                 # (L, 6, *CROP)
    inst = inst.view(L, *CROP).round().long()
    ct = (s[:, 0] + AIR_HU - CT_CENTRE) / CT_SCALE
    parts = s[:, 1:5]
    ribs = (s[:, 5] > 0.5).float()
    zsrc = src[:, 0].view(L, *CROP)
    out_view = (zsrc < z_top) | (zsrc > z_bot)
    air = (AIR_HU - CT_CENTRE) / CT_SCALE
    ct = ct.masked_fill(out_view, air)
    vert_id = torch.zeros(256, dtype=torch.long, device=dev)                  # cache id + 1 -> position + 1
    for j, ids in enumerate(verts):
        for k in ids:
            vert_id[k + 1] = j + 1
    hidden_mask = torch.zeros(256, dtype=torch.bool, device=dev)
    for k in hidden:
        hidden_mask[k + 1] = True
    who = vert_id[inst]                                                       # position + 1 of the owner, 0 none
    gone = hidden_mask[inst] | out_view
    bone = parts.sum(1) * (inst > 0) * (~gone)
    x = torch.empty((L, N_IN) + CROP, device=dev)
    own = torch.empty((L, 1) + CROP, device=dev)
    for j in range(L):
        mine = (who[j] == j + 1) & ~gone[j]
        p = parts[j] * mine
        if rng is not None:
            p = corrupt_parts(p, rng)
        c = ct[j]
        if rng is not None:
            c = intensity_aug(c, rng).masked_fill(out_view[j], air)
        x[j, 0] = c
        x[j, 1:5] = p
        x[j, 5] = bone[j] * ~mine
        x[j, 6] = ribs[j] * ~out_view[j]
        own[j, 0] = p.sum(0).clamp(max=1)
    if mirror:
        x, own = x.flip(4), own.flip(4)
    return x, own


# ----------------------------------------------------------------------------------------------- network
class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.BatchNorm3d(cout)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.BatchNorm3d(cout)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv3d(cin, cout, 1, stride, bias=False), nn.BatchNorm3d(cout))
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        y = self.act(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return self.act(y + (x if self.skip is None else self.skip(x)))


class ShapeEncoder(nn.Module):
    """Crop (L, N_IN, *CROP) + this vertebra's mask (L, 1, *CROP) -> (L, EMB)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(N_IN, ENC_STEM, 3, 1, 1, bias=False), nn.BatchNorm3d(ENC_STEM),
                                  nn.LeakyReLU(0.01, inplace=True))
        blocks, c = [], ENC_STEM
        for w in ENC_WIDTHS:
            blocks.append(ResBlock(c, w, 2))
            c = w
        self.blocks = nn.Sequential(*blocks)
        self.attn = nn.Conv3d(c, 1, 1)
        self.out = nn.Sequential(nn.Linear(2 * c, EMB), nn.LayerNorm(EMB))

    def forward(self, x, own):
        f = self.blocks(self.stem(x))
        m = F.adaptive_avg_pool3d(own.float(), f.shape[2:])
        a = self.attn(f).float() + torch.log(m + 1e-3)
        a = torch.softmax(a.flatten(1), 1).view_as(m)
        f = f.float()
        return self.out(torch.cat([(f * a).sum((2, 3, 4)), f.mean((2, 3, 4))], 1))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)
        self.ff = nn.Sequential(nn.Linear(D_MODEL, FF_MULT * D_MODEL), nn.GELU(), nn.Dropout(DROPOUT),
                                nn.Linear(FF_MULT * D_MODEL, D_MODEL))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, bias):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, N_HEADS, D // N_HEADS).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                           dropout_p=DROPOUT if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.ff(self.n2(x)))


class LevelModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ShapeEncoder()
        self.token = nn.Sequential(nn.Linear(EMB + N_LANDMARK, D_MODEL), nn.LayerNorm(D_MODEL))
        self.layers = nn.ModuleList([Layer() for _ in range(N_LAYERS)])
        self.rel = nn.Parameter(torch.zeros(N_HEADS, 2 * MAX_REL + 1))
        self.norm = nn.LayerNorm(D_MODEL)
        self.level = nn.Linear(D_MODEL, len(LEVELS))
        self.region = nn.Linear(D_MODEL, len(REGIONS))
        self.junction = nn.Linear(D_MODEL, len(JUNCTIONS))
        self.w_raw = nn.Parameter(torch.full((2,), math.log(math.e - 1)))       # softplus -> 1.0
        self.register_buffer('trans', torch.from_numpy(grammar()), persistent=False)
        self.register_buffer('trans_step', torch.from_numpy(grammar(skip=False)), persistent=False)   # no skip
        st = np.array([[s[2], s[3], s[4]] for s in STATES])
        self.register_buffer('s_base', torch.from_numpy(st[:, 0]).long(), persistent=False)
        self.register_buffer('s_region', torch.from_numpy(st[:, 1]).long(), persistent=False)
        self.register_buffer('s_junction', torch.from_numpy(st[:, 2]).long(), persistent=False)

    def forward(self, crops, own, lm, pos, B, L):
        """crops / own / lm of all vertebrae of the batch (N, ...), pos (N, 2) = (sequence, place) -> heads
        (B, L, *) and the key mask (B, L)."""
        with torch.autocast('cuda', dtype=amp()):
            emb = self.encoder(crops, own)
        tok = self.token(torch.cat([emb.float(), lm], 1))
        x = tok.new_zeros(B, L, D_MODEL)
        x[pos[:, 0], pos[:, 1]] = tok
        mask = torch.zeros(B, L, dtype=torch.bool, device=tok.device)
        mask[pos[:, 0], pos[:, 1]] = True
        ar = torch.arange(L, device=tok.device)
        off = (ar[None, :] - ar[:, None]).clamp(-MAX_REL, MAX_REL) + MAX_REL
        bias = self.rel[:, off][None] + torch.where(mask, 0.0, float('-inf'))[:, None, None, :]
        for layer in self.layers:
            x = layer(x, bias)
        h = self.norm(x)
        return self.level(h), self.region(h), self.junction(h), mask

    def emissions(self, level, region, junction):
        w = F.softplus(self.w_raw)
        lr = F.log_softmax(region.float(), -1)
        lj = F.log_softmax(junction.float(), -1)
        return (level.float()[..., self.s_base] + w[0] * lr[..., self.s_region]
                + w[1] * lj[..., self.s_junction])


# ----------------------------------------------------------------------------------------------- CRF
def crf_logz(em, mask, trans):
    """em (B, L, S), mask (B, L) left-aligned -> log partition (B,)."""
    alpha = em[:, 0]
    for t in range(1, em.shape[1]):
        nxt = torch.logsumexp(alpha[:, :, None] + trans[None], 1) + em[:, t]
        alpha = torch.where(mask[:, t, None], nxt, alpha)
    return torch.logsumexp(alpha, 1)


def crf_nll(em, mask, allowed, trans):
    """Negative log-likelihood of the labelled states (partial labels marginalised) -> (B,) nll, (B,) valid
    (False: the labels admit no path of the grammar)."""
    log_z = crf_logz(em, mask, trans)
    log_c = crf_logz(em.masked_fill(~allowed, NEG), mask, trans)
    return log_z - log_c, log_c > NEG / 2


@torch.no_grad()
def crf_decode(em, mask, trans, gate=None, trans_step=None):
    """-> Viterbi states (B, L), marginals (B, L, S). gate (B, L) bool (skip_gate): the step into position t may skip a
    vertebra (trans) only where gate[:, t], elsewhere trans_step (no skip); gate None = trans everywhere."""
    B, L, S = em.shape

    def step(t):                                                # (B or 1, S, S) log prior of the step into t
        return trans[None] if gate is None else torch.where(gate[:, t, None, None], trans[None], trans_step[None])

    eye = torch.arange(S, device=em.device)[None].expand(B, S)
    score, back = em[:, 0], []
    alphas = [em[:, 0]]
    for t in range(1, L):
        tr_t = step(t)
        cand = score[:, :, None] + tr_t
        best, arg = cand.max(1)
        score = torch.where(mask[:, t, None], best + em[:, t], score)
        back.append(torch.where(mask[:, t, None], arg, eye))
        nxt = torch.logsumexp(alphas[-1][:, :, None] + tr_t, 1) + em[:, t]
        alphas.append(torch.where(mask[:, t, None], nxt, alphas[-1]))
    last = score.argmax(1)
    path = [last]
    for bp in reversed(back):
        last = bp.gather(1, last[:, None])[:, 0]
        path.append(last)
    path = torch.stack(path[::-1], 1)
    log_z = torch.logsumexp(alphas[-1], 1)
    betas = [None] * L
    betas[L - 1] = torch.zeros(B, S, device=em.device)
    for t in range(L - 2, -1, -1):
        nxt = torch.logsumexp(step(t + 1) + (em[:, t + 1] + betas[t + 1])[:, None, :], 2)
        betas[t] = torch.where(mask[:, t + 1, None], nxt, betas[t + 1])
    marg = torch.exp(torch.stack(alphas, 1) + torch.stack(betas, 1) - log_z[:, None, None])
    return path, marg


def out_probs(marg):
    """State marginals (..., S) -> probabilities of the 26 output labels (..., len(OUT_LABELS))."""
    idx = torch.tensor(STATE_OUT, device=marg.device)
    return torch.zeros(marg.shape[:-1] + (len(OUT_LABELS),), device=marg.device).index_add_(-1, idx, marg)


# ----------------------------------------------------------------------------------------------- batches
def batch_inputs(samples, device):
    """samples: list of (scan, verts, view, hidden, mirror, rng) -> dict of batched tensors (gate: skip_gate)."""
    xs, owns, lms, pos, allowed, targets, gates = [], [], [], [], [], [], []
    L = max(len(s[1]) for s in samples)
    for b, (st, verts, view, hidden, mirror, rng) in enumerate(samples):
        x, own = make_crops(st, verts, view, hidden, mirror, rng)
        xs.append(x)
        owns.append(own)
        lms.append(landmark_vectors(st, verts, view, mirror))
        gates.append(skip_gate(st, verts))
        for j, ids in enumerate(verts):
            pos.append((b, j))
            if len(ids) == 1:
                allowed.append(st.allowed[ids[0]])
                targets.append(st.targets[ids[0]])
            else:
                allowed.append(np.ones(len(STATES), bool))
                targets.append(np.full(3, -100, np.int16))
    B = len(samples)
    al = torch.ones(B, L, len(STATES), dtype=torch.bool, device=device)
    tg = torch.full((B, L, 3), -100, dtype=torch.long, device=device)
    p = torch.tensor(pos, device=device)
    al[p[:, 0], p[:, 1]] = torch.from_numpy(np.array(allowed)).to(device)
    tg[p[:, 0], p[:, 1]] = torch.from_numpy(np.array(targets).astype(np.int64)).to(device)
    ga = np.zeros((B, L), bool)
    for b, g in enumerate(gates):
        ga[b, :len(g)] = g
    return dict(x=torch.cat(xs), own=torch.cat(owns), lm=torch.from_numpy(np.concatenate(lms)).to(device),
                pos=p, B=B, L=L, allowed=al, targets=tg, gate=torch.from_numpy(ga).to(device))


def forward_batch(model, inp):
    level, region, junction, mask = model(inp['x'].to(amp()), inp['own'].to(amp()), inp['lm'], inp['pos'],
                                          inp['B'], inp['L'])
    return level, region, junction, mask, model.emissions(level, region, junction)


def train_step(model, inp):
    level, region, junction, mask, em = forward_batch(model, inp)
    nll, valid = crf_nll(em, mask, inp['allowed'], model.trans)
    n_tok = mask.sum(1).float()
    crf = (nll * valid).sum() / (n_tok * valid).sum().clamp_min(1)
    tg = inp['targets']
    ce = [F.cross_entropy(h.float().flatten(0, 1), tg[..., k].flatten(), ignore_index=-100)
          if bool((tg[..., k] >= 0).any()) else h.sum() * 0 for k, h in enumerate((level, region, junction))]
    loss = crf + AUX_WEIGHT * sum(ce)
    with torch.no_grad():
        path, _ = crf_decode(em.detach(), mask, model.trans, inp['gate'], model.trans_step)
        ok = inp['allowed'].gather(2, path[..., None])[..., 0] & mask
        labelled = mask & ~inp['allowed'].all(2)
        acc = float((ok & labelled).sum() / labelled.sum().clamp_min(1))
    return loss, {'loss_crf': crf.item(), 'loss_level': ce[0].item(), 'loss_region': ce[1].item(),
                  'loss_junction': ce[2].item(), 'acc': acc, 'bad_seq': float((~valid).sum())}


# ----------------------------------------------------------------------------------------------- prediction
@torch.no_grad()
def predict_view(model, st, verts, view, hidden=()):
    """One view, no augmentation -> (VerSe label per vertebra (L,), probabilities over OUT_LABELS (L, 26), states)."""
    inp = batch_inputs([(st, verts, view, list(hidden), False, None)], st.ct.device)
    level, region, junction, mask, em = forward_batch(model, inp)
    path, marg = crf_decode(em, mask, model.trans, inp['gate'], model.trans_step)
    states = path[0].cpu().numpy()
    probs = out_probs(marg[0]).cpu().numpy()
    return np.array([STATES[s][1] for s in states]), probs, states


@torch.no_grad()
def quick_val(model, scans):
    was = model.training
    model.eval()
    sums = defaultdict(float)
    counts = defaultdict(int)
    for st in scans:
        for v, (verts, view, hidden) in enumerate(val_views(st)):
            if not verts:
                continue
            pred, probs, _ = predict_view(model, st, verts, view, hidden)
            tags = ['full' if v == 0 else 'sub'] + (['trans'] if v == 0 and st.transitional else [])
            lab = np.array([st.labels[ids[0]] if len(ids) == 1 else 0 for ids in verts])
            m = (lab > 0) & (lab != SACRUM)          # ground-truth vertebrae only (S1 = TotalSegmentator's sacrum)
            if not m.any():
                continue
            right = pred[m] == lab[m]
            p_true = probs[m, [OUT_LABELS.index(int(l)) for l in lab[m]]]
            for t in tags:
                sums[f'{t}_right'] += right.sum()
                counts[f'{t}_right'] += len(right)
                sums[f'{t}_scan'] += float(right.all())
                counts[f'{t}_scan'] += 1
                sums[f'{t}_ptrue'] += p_true.sum()
                counts[f'{t}_ptrue'] += len(p_true)
    model.train(was)

    def r(k):
        return sums[k] / counts[k] if counts[k] else float('nan')

    out = {'val_vert_acc': r('full_right'), 'val_scan_acc': r('full_scan'), 'val_true_prob': r('full_ptrue'),
           'val_sub_vert_acc': r('sub_right'), 'val_sub_scan_acc': r('sub_scan'),
           'val_trans_vert_acc': r('trans_right'), 'val_trans_scan_acc': r('trans_scan')}
    out['val_score'] = (out['val_vert_acc'] + out['val_sub_vert_acc']) / 2
    return out


VAL_KEYS = ['val_score', 'val_vert_acc', 'val_scan_acc', 'val_true_prob', 'val_sub_vert_acc', 'val_sub_scan_acc',
            'val_trans_vert_acc', 'val_trans_scan_acc']
TRAIN_STATS = ('loss', 'loss_crf', 'loss_level', 'loss_region', 'loss_junction', 'acc', 'bad_seq')


# ----------------------------------------------------------------------------------------------- data check
@torch.no_grad()
def check_grammar(scans):
    """Every whole column's labels must admit a path of the grammar (uniform emissions)."""
    trans = torch.from_numpy(grammar())
    bad = []
    for st in scans:
        al = torch.from_numpy(st.allowed[st.idx])[None]
        em = torch.zeros(al.shape, dtype=torch.float32)
        _, valid = crf_nll(em, torch.ones(al.shape[:2], dtype=torch.bool), al, trans)
        if not bool(valid[0]):
            bad.append((st.name, [VERSE_NAME.get(int(st.labels[k]), '?') for k in st.idx]))
    return bad


def data_report(scans, tag):
    n_tok = sum(st.n for st in scans)
    src = sum(int(st.source[st.idx].sum()) for st in scans)
    unl = sum(int((st.labels[st.idx] == 0).sum()) for st in scans)
    ribbed = sum(int(((st.contacts[st.idx, :, 0] > 0).any(1)).sum()) for st in scans)
    seen = {k: sum(int(not np.isnan(st.points[k][0])) for st in scans) for k in ('skull', 'sternum', 'hip', 'sacrum')}
    print(f'{tag}: {len(scans)} scans, {n_tok} vertebrae ({src} TotalSegmentator masks, {unl} without label, {ribbed} '
          f'touching a rib); landmarks in scan: {seen}', flush=True)


# ----------------------------------------------------------------------------------------------- training loop
def append_log(path, row):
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


def lr_at(epoch, it, epochs, iters):
    t = epoch + it / iters
    if t < WARMUP_EPOCHS:
        return LR * t / WARMUP_EPOCHS
    return LR * 0.5 * (1 + math.cos(math.pi * (t - WARMUP_EPOCHS) / max(epochs - WARMUP_EPOCHS, 1e-6)))


def train(model, train_set, val_set, run_dir, device, epochs, iters, stop_epoch=0):
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() > 1 and 'rel' not in n]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not (p.dim() > 1 and 'rel' not in n)]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WEIGHT_DECAY}, {'params': other, 'weight_decay': 0}],
                            lr=LR)
    ck_path = os.path.join(run_dir, 'checkpoint_latest.pth')
    best_path = os.path.join(run_dir, 'checkpoint_best.pth')
    log_path = os.path.join(run_dir, 'log.csv')
    epoch, best, best_epoch = 0, None, 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=True)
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
            b = torch.load(best_path, map_location='cpu', weights_only=True)
            if b['epoch'] <= epoch:
                best, best_epoch = tuple(b['score']), b['epoch']
                print(f'best so far: epoch {best_epoch}, {BEST_METRIC} {best}', flush=True)
    else:
        for path in (log_path, best_path):
            if os.path.exists(path):
                os.remove(path)
    rng = np.random.default_rng(SEED + epoch)
    torch.manual_seed(SEED + epoch)
    weights = np.array([TRANS_WEIGHT if st.transitional else 1.0 for st in train_set])
    weights = weights / weights.sum()
    model.train()
    print(f'parameters {sum(p.numel() for p in params) / 1e6:.2f} M (shape encoder '
          f'{sum(p.numel() for p in model.encoder.parameters()) / 1e6:.2f} M), {epochs} epochs x {iters} iterations x '
          f'~{TOKENS_PER_BATCH} vertebrae', flush=True)
    while epoch < epochs and not (stop_epoch and epoch >= stop_epoch):
        t0 = time.time()
        sums, counts = defaultdict(float), defaultdict(int)
        for it in range(iters):
            lr = lr_at(epoch, it, epochs, iters)
            for g in opt.param_groups:
                g['lr'] = lr
            samples, n_tok = [], 0
            while n_tok < TOKENS_PER_BATCH or len(samples) < 2:
                st = train_set[int(rng.choice(len(train_set), p=weights))]
                verts, view, hidden = sample_view(st, rng)
                if not verts:
                    continue
                samples.append((st, verts, view, hidden, rng.random() < P_MIRROR, rng))
                n_tok += len(verts)
            inp = batch_inputs(samples, device)
            loss, stats = train_step(model, inp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            opt.step()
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
            row.update(quick_val(model, val_set))
        append_log(log_path, row)
        msg = (f'epoch {epoch}/{epochs}  loss {row["loss"]:.4f} (crf {row["loss_crf"]:.3f})  train acc '
               f'{row["acc"]:.3f}')
        if not math.isnan(row['val_score']):
            msg += (f'  | val: vertebrae {row["val_vert_acc"]:.3f}, scans {row["val_scan_acc"]:.3f}, sub-columns '
                    f'{row["val_sub_vert_acc"]:.3f}, transitional {row["val_trans_vert_acc"]:.3f}')
        score = tuple(float(row.get(k, np.nan)) for k in BEST_METRIC)
        if not any(math.isnan(v) for v in score) and (best is None or score > best):
            best, best_epoch = score, epoch
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'score': list(score), 'metric': list(BEST_METRIC),
                        'landmarks': LANDMARK_NAMES}, best_path + '.tmp')
            os.replace(best_path + '.tmp', best_path)
            msg += f'  * new best ({BEST_METRIC[0]} {score[0]:.4f})'
        print(msg + f'  {row["seconds"]:.0f} s', flush=True)
        wandb_log({'epoch': epoch, 'lr': lr, 'seconds': row['seconds'],
                   **{f'train_{k}': row[k] for k in TRAIN_STATS}, **{k: row[k] for k in VAL_KEYS}})
        state = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch,
                 'landmarks': LANDMARK_NAMES}
        torch.save(state, ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)
    if epoch < epochs:                              # --stop-epoch: the schedule is not finished, no final checkpoint
        print(f'stopped after epoch {epoch} of {epochs} (--stop-epoch); checkpoint_latest = epoch {epoch}', flush=True)
    else:
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'landmarks': LANDMARK_NAMES},
                   os.path.join(run_dir, 'checkpoint_final.pth'))
    if best_epoch:
        print(f'best model: epoch {best_epoch} ({BEST_METRIC} {best}) -> {best_path}', flush=True)
    with open(log_path) as f:
        last = [r for r in csv.DictReader(f)][-1]
    out = {k: float(last[k]) for k in VAL_KEYS if last.get(k) not in (None, '', 'nan')}
    if best_epoch:
        out.update(best_epoch=best_epoch, best_score=best[0])
    return out


def run_config(args, n_train, n_val):
    keys = ['EPOCHS', 'ITERS_PER_EPOCH', 'TOKENS_PER_BATCH', 'LR', 'WEIGHT_DECAY', 'WARMUP_EPOCHS', 'GRAD_CLIP',
            'AUX_WEIGHT', 'TRANS_WEIGHT', 'P_FULL', 'MIN_SUB', 'P_CUT_THROUGH', 'CUT_RANGE', 'P_DROP', 'P_MERGE',
            'JITTER', 'P_ROTATE', 'MAX_ROTATE_DEG', 'P_SCALE', 'SCALE_RANGE', 'P_MIRROR', 'P_THICK', 'THICK_RANGE',
            'P_BOUNDARY', 'BOUNDARY_AMP', 'P_11T', 'P_T13', 'P_L6', 'P_SKIP', 'SKIP_GAP', 'SKIP_NEAR', 'CROP',
            'SPACING', 'ENC_STEM', 'ENC_WIDTHS', 'EMB', 'D_MODEL', 'N_HEADS', 'N_LAYERS', 'MAX_REL', 'CONTACT_MM',
            'RIB_MIN_MM', 'SEED']
    g = globals()
    cfg = {k.lower(): g[k] for k in keys}
    cfg.update(epochs=args.epochs, iters_per_epoch=args.iters, split_column=args.split_column,
               stop_epoch=args.stop_epoch, landmarks=LANDMARK_NAMES,
               dropped_landmarks=[k for k in ALL_LANDMARKS if k not in LANDMARK_NAMES],
               states=[s[0] for s in STATES], machine='spark' if args.spark else 'cluster', n_train=n_train,
               n_val=n_val)
    return cfg


def stored_landmarks(run_dir):
    """The landmark features an existing run reads (its config.json, written when it starts), None if unknown."""
    path = os.path.join(run_dir, 'config.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get('landmarks')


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
        for k in ('image', 'gt', 'comp', 'ts'):
            if not os.path.isdir(args.paths[ds][k]):
                p.error(f'not found: {args.paths[ds][k]} (use -s for the Spark or -c for the cluster)')
    if not os.path.isdir(os.path.join(args.paths['landmarks'], 'verse', 'ribs')):
        p.error(f'no landmarks in {args.paths["landmarks"]}: run landmarks.py first')
    args.cache = os.path.join(args.out, 'cache_1.5mm')
    args.run_dir = os.path.join(args.out, args.run_name)
    return args


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_location_args(p)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--iters', type=int, default=ITERS_PER_EPOCH, help='iterations per epoch')
    p.add_argument('--limit', type=int, default=0, help='use only the first N scans of each set (tests)')
    p.add_argument('--check-data', action='store_true', help='build the caches and check them; no training')
    p.add_argument('--split-column', default='split', choices=('split', 'exp2_split'),
                   help='split.csv column of the train / val sets (exp2_split: experiment 2\'s split, the same as '
                        'split here: both are the official VerSe split); the test sets of test.py stay column split')
    p.add_argument('--stop-epoch', type=int, default=0,
                   help='stop after this epoch of the --epochs schedule (0: train to the end)')
    p.add_argument('--drop-landmarks', nargs='*', default=list(DROP_LANDMARKS), choices=ALL_LANDMARKS,
                   metavar='NAME',
                   help=f'landmark features the model does not read (default: {" ".join(DROP_LANDMARKS)}); '
                        'no names = all 40 (as runs level / level_c1_l5). A resumed run keeps its own.')
    args = p.parse_args()
    return resolve_paths(p, args)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = False         # batch shapes change every iteration: re-tuning costs more (measured)
    os.makedirs(args.run_dir, exist_ok=True)
    names = [k for k in ALL_LANDMARKS if k not in args.drop_landmarks]
    old = stored_landmarks(args.run_dir)
    if old and os.path.exists(os.path.join(args.run_dir, 'checkpoint_latest.pth')) and old != names:
        print(f'{args.run_name} reads {len(old)} landmark features: kept (resumed run; --drop-landmarks ignored)',
              flush=True)
        names = old
    set_landmarks(names)
    print(f'landmark features: {N_LANDMARK} (not read: {[k for k in ALL_LANDMARKS if k not in LANDMARK_NAMES]})',
          flush=True)
    cfg_path = os.path.join(args.run_dir, 'config.json')
    if os.path.exists(os.path.join(args.run_dir, 'checkpoint_latest.pth')) and os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old_col = json.load(f).get('split_column', 'split')
        if old_col != args.split_column:                        # exit 2: run_training.sh does not retry
            print(f'{args.run_name} was trained with --split-column {old_col}, not {args.split_column}', flush=True)
            sys.exit(2)
    split, rows = read_split(args.split_column)
    sets = {'train': split['train'], 'val': split['val']}       # the test sets (VerSe test, RSNA) are not loaded
    if args.limit:
        sets = {k: v[:args.limit] for k, v in sets.items()}
    for k in sets:
        missing = [s for s in sets[k] if not os.path.exists(os.path.join(args.paths['landmarks'], 'verse', 'ribs',
                                                                          f'{s}.nii.gz'))]
        if missing:                               # exit 2: run_training.sh does not retry
            print(f'{len(missing)} {k} scans have no landmarks yet (landmarks.py), e.g. {missing[:3]}', flush=True)
            sys.exit(2)
    build_cache([('verse', s, 'gt', args.paths, args.cache, None, False) for s in sets['train'] + sets['val']],
                'VerSe')
    train_set = load_scans(sets['train'], 'verse', 'gt', args.cache, device, rows)
    val_set = load_scans(sets['val'], 'verse', 'gt', args.cache, device, rows)
    print(f'{len(train_set)} train / {len(val_set)} val scans, out {args.run_dir}', flush=True)
    data_report(train_set, 'train')
    data_report(val_set, 'val')
    bad = check_grammar(train_set + val_set)
    if bad:
        print(f'{len(bad)} scans whose labels the grammar does not accept (CRF loss skipped there): {bad[:5]}',
              flush=True)
    if args.check_data:
        return
    cfg = run_config(args, len(train_set), len(val_set))
    with open(os.path.join(args.run_dir, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=1, default=str)
    final = os.path.join(args.run_dir, 'checkpoint_final.pth')
    if os.path.exists(final):
        print(f'training finished earlier ({final}); test.py evaluates it', flush=True)
        return
    model = LevelModel().to(device)
    fresh = not os.path.exists(os.path.join(args.run_dir, 'checkpoint_latest.pth'))
    wandb_init(cfg, args.run_name, args.run_dir, fresh=fresh)
    summary = train(model, train_set, val_set, args.run_dir, device, args.epochs, args.iters, args.stop_epoch)
    wandb_summary(summary)
    wandb_finish()


if __name__ == '__main__':
    main()
