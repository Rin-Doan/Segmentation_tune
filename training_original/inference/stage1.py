"""Stage 1 of the vertebra pipeline (the design model; its models are experiment 2's): one shared, frozen
TotalSegmentator encoder with two decoders, then 4 colours -> vertebra instances (four_colour model). Runs on the test
sets (or VerSe val), scores the result against the ground truth and times every study. Stage 2 (stage2.py) names the
vertebrae with experiment 3's level model; run_pipeline.sh runs both.

Pipeline (per study; the CT is the only input, the ground truth is read only for the scoring)
  0 network      TotalSegmentator's vertebrae model (Dataset292, PlainConvUNet) split after its encoder:
                   encoder        TotalSegmentator's, frozen (= the encoder of ../experiment2/components run
                                  components_frozen_encoder_official, trained with --freeze-encoder by ../run_all.sh;
                                  checked tensor by tensor at start-up: a components checkpoint with another encoder is
                                  refused, exit 2)
                   TS decoder     TotalSegmentator's own decoder + output layer, 27 classes (zero-shot TS: background,
                                  C1..L5, S1, sacrum); no mirror tta (TotalSegmentator was trained without mirroring)
                   comp decoder   ../experiment2/components checkpoint_best.pth: 0 background / 1 body / 2 arch /
                                  3 spinous, + left-right mirror tta (one more encoder pass on the mirrored window)
                 The whole CT at 0.7 mm, flipped into TotalSegmentator's orientation, resampled to 1.5 mm and
                 normalised (components training.ct_to_net); sliding window (nnU-Net: half-window steps, Gaussian
                 weights): every window goes through the encoder once and through both decoders. Both probability maps
                 back to 0.7 mm (trilinear, components test.labels_at_native) -> uint8 masks.
  1 combine      TS labels in VerSe numbers (1-7 C1-C7, 8-19 T1-T12, 20-24 L1-L5, 26 S1, 27 sacrum). MASK_LEVELS = C1,
                 C2, S1 and the sacrum (2026-12-17): their voxels are removed from the components mask before
                 four_colour, because four_colour never saw them in training (ground-truth 255 -> 0 in its input), so
                 four_colour only makes the vertebrae between them (C3 .. L5 / L6). Cost: TS calls the last free lumbar
                 vertebra "S1" when it shifts the level names or the spine has an L6 (VerSe: 21 of 293 scans,
                 inference/analysis/s1_on_l5.py); that vertebra then goes with TS's sacrum (stage 2's level model
                 already dropped a piece on TS's S1 the same way). --keep-s1: S1 stays in the 4-colour input (the
                 2026-12-16 design). A masked level needs >= MIN_INST_ML of TS voxels, else it is left to the components
                 mask.
  2 four_colour  ../experiment2/four_colour checkpoint_best.pth on the masked components mask: cropped to its bone
                 (+ CROP_MARGIN) and averaged to 1.5 mm part fractions (as four_colour's cache); colours by
                 predict_colours (windows along the spine aligned by their colour shift, mirror tta), back to 0.7 mm,
                 connected pieces per colour = vertebrae (pieces < MIN_INST_ML join the vertebra they touch most),
                 numbered top first.
  3 instances    TS's C1 = 1, C2 = 2 (when present), four_colour's vertebrae after them (top first), TS's S1 + sacrum
                 last (one piece). four_colour pieces < MIN_INST_ML that touch a TS vertebra (the rim of TS's sacrum the
                 mask leaves in the
                 components mask) join it. Pieces < MIN_INST_ML touching nothing stay their own ids (as four_colour).

Test sets of the pipeline (set_scans): verse_test = the VerSe scans that are 'test' in the split of every model of the
pipeline, ../experiment2/split.csv (components, four_colour) and ../experiment3/level/split.csv (the level model of
stage 2): no model of the pipeline trained on them or chose its checkpoint by them. Both files hold the official VerSe
split (VerSe 2019 + 2020 combined, 2026-12-18), so this is the official test set: 113 scans, VerSe 2019 test 40 +
VerSe 2020 test 73 (the summaries also show the two releases apart: split.csv test_reason). rsna = RSNA2022, all 87
studies. verse_val (../experiment2/split.csv val: the official validation sets, 120 scans; every model chose its
checkpoint on it) can be run on its own (--test-set verse_val); it is not in 'both'.

Scores
  separation   the kept ground-truth vertebrae (body / arch / spinous voxels of the ground-truth component mask; 255 is
               not scored) with four_colour training.score_instances: the numbers of four_colour/test.py (per vertebra
               clean / split / merged / matched Dice; per scan all clean / count ok / order ok), so stage 1 can sit
               next to 4-colour on ground-truth components and zero-shot TotalSegmentator (reference rows, read from
               ../experiment2/four_colour/evaluation when four_colour/test.py has run). count ok (fair) = the same
               count without the predicted vertebrae lying mostly (> 50 %) on ground-truth 255 bone (the sacrum, C1 /
               C2, cut and left-out vertebrae: four_colour/test.py is never asked about them;
               inference/analysis/REPORT.md fix B).
  whole        every ground-truth vertebra (all its voxels: C1, C2 and cut vertebrae too) against the predicted
               vertebrae: Hungarian matching on Dice; detected = matched Dice >= DETECT_DICE; extra = predicted
               vertebrae (>= MIN_INST_ML) without a match. Predicted bone on unannotated bone (ground-truth component
               255 without a level: the sacrum, a vertebra the ground truth left out) is free, and a predicted vertebra
               that lies mostly there is not counted (not in the predicted count, not extra).
  components   the components decoder's part mask (before the TS level mask) against the ground-truth component
               mask (components/test.py score_scan).
  time         seconds per study by step, the GPU synchronised at each step: reading the CT; resampling + normalising
               (CPU); the network (encoder + both decoders); each probability map back to 0.7 mm (+ the mask);
               four_colour (input, network, instances). Total = CT file to instance mask in memory. Writing the NIfTI
               masks and the scoring are timed apart and are not in the total. One study after another; both networks
               are warmed up before the first one.

Outputs
  evaluation/pipeline/stage1/<set>/per_scan.csv, per_vertebra.csv, summary.md, run.json   (next to this file)
  evaluation/pipeline/stage1/summary.md                                                   all sets run
  <out>/<set>/components/<scan>.nii.gz         uint8 0..3 at 0.7 mm, CT header: the components decoder, unmasked (the
                                               four_colour input = this mask with the totalsegmentator C1 / C2 / S1 /
                                               sacrum voxels set to 0)
  <out>/<set>/totalsegmentator/<scan>.nii.gz   uint8 TS labels in VerSe numbers (all 27 classes), 0.7 mm, CT header
                                               (the format of Data/segmentation/validation/zero_shot/predictions)
  <out>/<set>/instances/<scan>.nii.gz          vertebrae 1..N (step 3), uint8 at 0.7 mm, CT header
  <out> = Data/segmentation/training_original/inference/pipeline/stage1 on the Spark (-s): this code tree's own data
        folder (training/inference writes Data/segmentation/inference/pipeline: the models of the earlier split), read
        by stage2.py and by experiment 3's test.py --mode stage1.
evaluation/ next to this file was copied with the code from training/inference: the folders of runs that are not this
tree's (evaluation/stage1, pipeline_s1_kept, pipeline/stage2/level_no_sacrum, ...) are results of the earlier split.
The verse_test / rsna results of evaluation/pipeline/stage1 start again by themselves (the checkpoints changed).
Resumable: scans already in per_scan.csv are skipped. The results of a set start again by themselves when a
checkpoint, the tta setting or the mask changed (run.json), and with --overwrite.

  uv run stage1.py -s                          # both test sets, best checkpoints, tta
  uv run stage1.py -s --test-set verse_val     # one set (verse_test | rsna | verse_val)
  uv run stage1.py -s --limit 2                # first 2 scans of each set
  uv run stage1.py -s --summary-only           # rewrite the summaries (e.g. after four_colour/test.py added its rows)
  ./run_stage1.sh                              # Spark: tmux 'run', memory cap, retries, email when done
  ../run_all.sh                                # trains the three models, tests them, then this script and stage2.py
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
EXP2 = os.path.join(TRAINING, 'experiment2')                    # the stage 1 models (components, four_colour)
EXP3 = os.path.join(TRAINING, 'experiment3', 'level')           # the level model (stage2.py)
SPLITS = {'experiment2': os.path.join(EXP2, 'split.csv'),       # the splits of the pipeline's models
          'experiment3': os.path.join(EXP3, 'split.csv')}


def load_folder(tag):
    """../experiment2/<tag>/training.py and test.py -> (training module, test module). Both model folders have a
    training.py (and a wandb_logger.py) that their test.py imports by those names, so each folder is loaded on its
    own."""
    folder = os.path.join(EXP2, tag)
    shared = ('training', 'wandb_logger')
    saved = {n: sys.modules.pop(n) for n in shared if n in sys.modules}
    sys.path.insert(0, folder)
    mods = []
    try:
        for name, alias in (('training', 'training'), ('test', f'{tag}_test')):
            spec = importlib.util.spec_from_file_location(alias, os.path.join(folder, name + '.py'))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[alias] = mod
            spec.loader.exec_module(mod)
            mods.append(mod)
    finally:
        sys.path.remove(folder)
        for n in shared:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    sys.modules[f'{tag}_training'] = mods[0]
    return mods


comp_tr, comp_te = load_folder('components')
fc_tr, fc_te = load_folder('four_colour')

EVAL_DIR = os.path.join(HERE, 'evaluation', 'pipeline', 'stage1')
FC_EVAL = os.path.join(EXP2, 'four_colour', 'evaluation')      # four_colour/test.py results: reference rows
OUT = {'spark': '/home/rindoan/Documents/PhD/Data/segmentation/training_original/inference/pipeline/stage1',
       'cluster': '/vast/s222440401/segmentation/training_original/inference/pipeline/stage1'}
TEST_SETS = fc_te.TEST_SETS                                     # 'both' = these
SETS = TEST_SETS + ('verse_val',)
DATASET = {**fc_te.DATASET, 'verse_val': 'verse'}
TITLE = {**fc_te.TITLE, 'verse_val': 'VerSe val'}
SRC_SPACING = comp_tr.SRC_SPACING
DEFAULT_COMPONENTS_RUN = 'components_frozen_encoder_official'  # trained with --freeze-encoder (shared encoder)
TS_N_CLASSES = 27
# TotalSegmentator Dataset292 output channels (its dataset.json): 0 background, 1 sacrum, 2 S1, 3 L5, 4 L4, ..., 26 C1
# -> VerSe numbers (1-7 C1-C7, 8-19 T1-T12, 20-24 L1-L5, 26 S1, 27 sacrum), as the zero-shot predictions on disk
TS_TO_VERSE = np.array([0, 27, 26] + [27 - k for k in range(3, TS_N_CLASSES)], np.uint8)
MASK_LEVELS = (1, 2, 26, 27)            # VerSe numbers: C1, C2, S1, sacrum -> removed from the 4-colour input
TOP_LEVELS = (1, 2)                     # their TS vertebrae come first in the instance numbering
BOTTOM_LEVELS = (26, 27)                # S1 + sacrum: one TS piece, the last instance
LEVEL_NAMES = {1: 'C1', 2: 'C2', 26: 'S1', 27: 'sacrum'}
DESIGN = 'shared frozen TS encoder, TS decoder + components decoder, C1/C2/S1/sacrum masked'


def keep_s1():
    """--keep-s1: the 2026-12-16 design, S1 stays in the 4-colour input."""
    global MASK_LEVELS, DESIGN
    MASK_LEVELS = (1, 2, 27)
    DESIGN = 'shared frozen TS encoder, TS decoder + components decoder, C1/C2/sacrum masked'


DETECT_DICE = 0.5                       # whole scoring: a ground-truth vertebra matched with this Dice is detected
MIN_FREE_GB = 64                        # the largest VerSe scans: ~45 GB with one decoder, + ~15 GB of TS probabilities
EXIT_LOW_RAM = 75                       # run_stage1.sh runs the script again after a pause
STEPS = [('t_read', 'read the CT'),
         ('t_pre', 'resample to 1.5 mm + normalise (CPU)'),
         ('t_net', 'network: shared encoder, components decoder (mirror tta) + TS decoder'),
         ('t_comp_up', 'components probabilities back to 0.7 mm'),
         ('t_ts_up', 'TS probabilities (27 classes) back to 0.7 mm + C1 / C2 / S1 / sacrum mask'),
         ('t_fc_pre', '4-colour: crop + 1.5 mm part fractions'),
         ('t_fc_net', '4-colour: network (windows along the spine, mirror tta)'),
         ('t_fc_post', '4-colour: colours at 0.7 mm -> vertebrae, + TS C1 / C2 / S1 + sacrum'),
         ('t_total', '**total inference**')]
COMP_KEYS = ['dice_body', 'dice_arch', 'dice_spinous', 'dice_mean', 'dice_bone', 'part_accuracy', 'missed', 'fp_ml']
TS_KEYS = ['ts_c1_ml', 'ts_c2_ml', 'ts_s1_ml', 'ts_sacrum_ml', 'masked_bone_ml', 'rim_pieces_joined', 'ts_instances']
SCAN_FIELDS = (['scan', 'fov', 'test_reason', 'anatomy', 'shape', 'mvox',
                'n_gt', 'n_pred', 'count_ok', 'n_pred_fair', 'count_ok_fair', 'clean', 'all_clean', 'order_ok',
                'matched_dice', 'split', 'merged', 'steps_bad', 'windows', 'min_agree', 'low_agree',
                'whole_n_gt', 'whole_n_pred', 'whole_count_ok', 'whole_dice', 'whole_detected', 'whole_extra',
                'whole_fp_ml', 'whole_missed_ml']
               + [f'comp_{k}' for k in COMP_KEYS] + TS_KEYS + [k for k, _ in STEPS] + ['t_save', 't_score'])
VERT_FIELDS = ['scan', 'level', 'name', 'region', 'kept', 'voxels', 'cover_main', 'dice', 'clean', 'split', 'merged',
               'whole_voxels', 'whole_dice', 'detected']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true', help='cluster paths; also the default')
    loc.add_argument('-s', '--spark', action='store_true', help='DGX Spark paths')
    p.add_argument('--test-set', choices=SETS + ('both',), default='both',
                   help=f'both = {" + ".join(TEST_SETS)}; verse_val only on its own')
    p.add_argument('--components-run', default=DEFAULT_COMPONENTS_RUN,
                   help=f'components run folder, trained with --freeze-encoder (default {DEFAULT_COMPONENTS_RUN})')
    p.add_argument('--components-checkpoint', choices=('best', 'final', 'latest'), default='best')
    p.add_argument('--four-colour-run', default=fc_tr.RUN, help=f'four_colour run folder (default {fc_tr.RUN})')
    p.add_argument('--four-colour-checkpoint', choices=('best', 'final', 'latest'), default='best')
    p.add_argument('--no-tta', action='store_true', help='no left-right mirror averaging in either model')
    p.add_argument('--keep-s1', action='store_true',
                   help="TS's S1 stays in the 4-colour input (the 2026-12-16 design; default: masked like C1 / C2 / "
                        'sacrum)')
    p.add_argument('--overwrite', action='store_true', help='run every scan again')
    p.add_argument('--limit', type=int, default=0, help='only the first N scans of each test set (tests)')
    p.add_argument('--summary-only', action='store_true', help='only rewrite the summaries from the CSV files')
    p.add_argument('--out', default=None, help='mask folder instead of the default of -s / -c (tests)')
    p.add_argument('--eval-dir', default=EVAL_DIR, help=f'results folder (default {EVAL_DIR})')
    args = p.parse_args()
    where = 'spark' if args.spark else 'cluster'
    args.paths = comp_tr.PATHS[where]                   # CT, ground-truth component mask, instance ground truth
    for ds in ('verse', 'rsna'):
        for k in ('image', 'comp', 'gt'):
            if not os.path.isdir(args.paths[ds][k]):
                p.error(f'not found: {args.paths[ds][k]} (use -s for the Spark or -c for the cluster)')
    args.out = args.out or OUT[where]
    args.ckpt = {
        'components': os.path.join(comp_tr.PATHS[where]['out'], args.components_run,
                                   f'checkpoint_{args.components_checkpoint}.pth'),
        'four_colour': os.path.join(fc_tr.PATHS[where]['out'], args.four_colour_run,
                                    f'checkpoint_{args.four_colour_checkpoint}.pth'),
        'totalsegmentator': comp_tr.PATHS[where]['ts']}
    args.sets = TEST_SETS if args.test_set == 'both' else (args.test_set,)
    if args.keep_s1:
        keep_s1()
    args.fov = comp_te.fov_of_scans()
    args.anatomy = {s: r.get('anatomy', '') for s, r in read_splits()['experiment3'].items()}
    return args


# ----------------------------------------------------------------------------------------------- helpers
def set_dir(args, test_set):
    return os.path.join(args.eval_dir, test_set)


def read_splits():
    """{'experiment2' | 'experiment3': {scan: split.csv row}}."""
    out = {}
    for name, path in SPLITS.items():
        with open(path) as f:
            out[name] = {r['scan']: r for r in csv.DictReader(f)}
    return out


def set_scans(args, test_set):
    """[(scan, test reason)] of a set (module docstring): rsna as four_colour/test.py (every RSNA2022 study);
    verse_test = 'test' in experiment 2's AND experiment 3's split; verse_val = experiment 2's val. The test reason
    (the VerSe release of a test scan: test19 / test20) is experiment 2's: column test_reason, or exp2_test_reason in
    experiment 3's file format."""
    if test_set == 'rsna':
        return fc_te.test_scans(args, test_set)
    sp = read_splits()
    exp2, exp3 = sp['experiment2'], sp['experiment3']
    if test_set == 'verse_test':
        names = [s for s, r in exp2.items() if r['split'] == 'test' and exp3.get(s, {}).get('split') == 'test']
    else:
        names = [s for s, r in exp2.items() if r['split'] == 'val']
    rows = sorted((s, exp2[s].get('test_reason') or exp2[s].get('exp2_test_reason', '')) for s in names)
    return rows[:args.limit] if args.limit else rows


def flip3(a):
    """All 3 axes flipped (TotalSegmentator's orientation <-> layout (I, P, L)), contiguous."""
    return np.ascontiguousarray(a[::-1, ::-1, ::-1])


append, read, remove = fc_te.append, fc_te.read, fc_te.remove


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def values(rows, key):
    v = np.array([num(r.get(key)) for r in rows], np.float64)
    return v[~np.isnan(v)]


def avg(rows, key, digits=3):
    v = values(rows, key)
    return f'{v.mean():.{digits}f}' if len(v) else ''


def rate(rows, key):
    v = [r[key] == 'True' for r in rows if r.get(key, '') in ('True', 'False')]
    return f'{np.mean(v):.3f}' if v else ''


def save_nii(img, arr, path):
    out = nib.Nifti1Image(arr, img.affine, img.header)
    out.set_data_dtype(arr.dtype)
    out.header.set_slope_inter(1, 0)
    tmp = path[:-7] + '.tmp.nii.gz'
    nib.save(out, tmp)
    os.replace(tmp, path)


class Clock:
    """Seconds per step; the GPU is synchronised before every reading, so each step holds its own GPU work."""

    def __init__(self):
        self.t = {}
        self.last = time.perf_counter()

    def lap(self, key):
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.t[key] = self.t.get(key, 0.0) + now - self.last
        self.last = now


# ----------------------------------------------------------------------------------------------- models
def build_ts_net(path):
    """TotalSegmentator's vertebrae model with all its weights (27 output classes): the components network
    (comp_tr.build_net, the same architecture) with TotalSegmentator's output layers; loaded strictly.
    -> (network, TotalSegmentator's state dict)."""
    net = comp_tr.build_net(None, deep_supervision=False)
    seg = net.decoder.seg_layers
    for i, layer in enumerate(seg):
        seg[i] = nn.Conv3d(layer.in_channels, TS_N_CLASSES, 1, 1, 0, bias=True)
    sd = torch.load(path, map_location='cpu', weights_only=False)['network_weights']
    net.load_state_dict(sd, strict=True)
    return net, sd


def encoder_mismatch(ts_sd, comp_sd):
    """-> (encoder tensors compared, those that differ between TotalSegmentator and the components checkpoint)."""
    keys = [k for k in ts_sd if k.startswith('encoder.')]
    bad = [k for k in keys if k not in comp_sd or comp_sd[k].shape != ts_sd[k].shape
           or not torch.equal(comp_sd[k].cpu(), ts_sd[k])]
    return keys, bad


class SharedEncoderNet(nn.Module):
    """TotalSegmentator's encoder, read once per window by two decoders: TotalSegmentator's own (27 classes) and the
    components decoder (4 classes). Exact only because the components decoder was trained on this frozen encoder."""

    def __init__(self, ts_net, comp_net):
        super().__init__()
        self.encoder = ts_net.encoder
        self.ts_decoder = ts_net.decoder
        self.comp_decoder = comp_net.decoder
        for d in (self.ts_decoder, self.comp_decoder):
            d.deep_supervision = False

    def forward(self, x, ts=True):
        skips = self.encoder(x)
        return self.comp_decoder(skips), (self.ts_decoder(skips) if ts else None)


@torch.no_grad()
def sliding_dual(model, ct, tta=True):
    """ct (D, H, W) normalised, network orientation, on the GPU -> (components probabilities (4, D, H, W), TS
    probabilities (27, D, H, W)), network orientation. comp_tr.sliding_probs with both decoders: half-window steps,
    Gaussian weights, padded with air to >= PATCH; tta: the components decoder also reads the left-right mirrored window
    (the TS decoder does not: TotalSegmentator was trained and is run without mirroring)."""
    model.eval()
    dev = ct.device
    shape = ct.shape
    patch = comp_tr.PATCH
    pad = [max(patch - s, 0) for s in shape]
    lo = [p // 2 for p in pad]
    ctp = F.pad(ct.float(), (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]), value=comp_tr.AIR)
    P = ctp.shape
    gauss = comp_tr.gaussian_weights(dev)
    acc_c = torch.zeros((comp_tr.N_CLASSES,) + tuple(P), device=dev)
    acc_t = torch.zeros((TS_N_CLASSES,) + tuple(P), device=dev)
    wsum = torch.zeros(P, device=dev)
    for z in comp_tr.window_starts(P[0]):
        for y in comp_tr.window_starts(P[1]):
            for x in comp_tr.window_starts(P[2]):
                sl = (slice(z, z + patch), slice(y, y + patch), slice(x, x + patch))
                w = ctp[sl][None, None]
                with torch.autocast('cuda', dtype=comp_tr.amp()):
                    c, t = model(w)
                    pc = torch.softmax(c[0].float(), 0)
                    pt = torch.softmax(t[0].float(), 0)
                    del c, t
                    if tta:
                        c, _ = model(w.flip(4), ts=False)
                        pc = (pc + torch.softmax(c[0].float(), 0).flip(3)) / 2
                        del c
                acc_c[(slice(None),) + sl] += pc * gauss
                acc_t[(slice(None),) + sl] += pt * gauss
                wsum[sl] += gauss
    acc_c /= wsum
    acc_t /= wsum
    crop = (slice(None),) + tuple(slice(lo[d], lo[d] + shape[d]) for d in range(3))
    return acc_c[crop], acc_t[crop]


def load_models(args, device):
    for path in args.ckpt.values():
        if not os.path.exists(path):
            print(f'no checkpoint {path} (train first, or choose another checkpoint)', flush=True)
            sys.exit(2)                     # run_stage1.sh does not retry exit code 2
    info = {'tta': not args.no_tta, 'design': DESIGN, 'mask_levels': [LEVEL_NAMES[l] for l in MASK_LEVELS]}
    ts_net, ts_sd = build_ts_net(args.ckpt['totalsegmentator'])
    path = args.ckpt['components']
    state = torch.load(path, map_location='cpu', weights_only=False)
    keys, bad = encoder_mismatch(ts_sd, state['model'])
    if not keys or bad:
        print(f'{path}: its encoder is not TotalSegmentator\'s ({len(bad)} of {len(keys)} encoder tensors differ, e.g. '
              f'{bad[:3]}): the shared-encoder pipeline needs a components run trained with --freeze-encoder '
              f'(--components-run {DEFAULT_COMPONENTS_RUN})', flush=True)
        sys.exit(2)
    comp_net = comp_tr.build_net(None, deep_supervision=False)
    comp_net.load_state_dict(state['model'])
    comp_net.encoder = comp_net.decoder.encoder = ts_net.encoder    # identical (checked above): one shared copy
    models = {'dual': SharedEncoderNet(ts_net, comp_net).to(device).eval()}
    info['components'] = {'run': args.components_run, 'checkpoint': args.components_checkpoint, 'path': path,
                          'epoch': int(state['epoch']), 'mtime': os.path.getmtime(path)}
    info['totalsegmentator'] = {'path': args.ckpt['totalsegmentator'],
                                'mtime': os.path.getmtime(args.ckpt['totalsegmentator']),
                                'encoder_tensors_identical': len(keys)}
    del state, ts_sd
    path = args.ckpt['four_colour']
    net = fc_tr.build_unet().to(device)
    state = torch.load(path, map_location='cpu', weights_only=False)
    net.load_state_dict(state['model'])
    net.eval()
    models['four_colour'] = net
    info['four_colour'] = {'run': args.four_colour_run, 'checkpoint': args.four_colour_checkpoint, 'path': path,
                           'epoch': int(state['epoch']), 'mtime': os.path.getmtime(path)}
    del state
    info['gpu'] = torch.cuda.get_device_name(device)
    return models, info


@torch.no_grad()
def warm_up(models, device, tta):
    """One pass of each prediction on a dummy input: CUDA / cuDNN set-up is not timed with the first study."""
    ct = torch.full((comp_tr.PATCH,) * 3, comp_tr.AIR, device=device).half()
    sliding_dual(models['dual'], ct, tta=tta)
    x = torch.zeros((len(fc_tr.COMP_PARTS),) + fc_tr.PATCH, device=device).half()
    x[0, 40:90, 30:80, 30:70] = 1
    fc_tr.predict_colours(models['four_colour'], x, tta=tta)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


@torch.no_grad()
def infer(models, args, dataset, scan, device):
    """CT -> (CT image, components mask uint8 (unmasked), TS labels uint8 (VerSe numbers), instances, four_colour
    instance colours, 4-colour window log, TS / mask facts, seconds per step)."""
    tta = not args.no_tta
    clock = Clock()
    path = comp_tr.find_volume(args.paths[dataset]['image'], scan)
    if path is None:
        raise FileNotFoundError(f'{dataset} {scan}: no CT in {args.paths[dataset]["image"]}')
    img = nib.load(path)
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: CT spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    ct = np.asarray(img.dataobj, dtype=np.float32)
    if not ct.flags.owndata:                            # an uncompressed .nii is mapped: read it here
        ct = ct.copy()
    shape = ct.shape
    clock.lap('t_read')

    # 0 network: shared encoder, both decoders (TotalSegmentator's orientation = all axes of layout (I, P, L) flipped)
    x = comp_tr.ct_to_net(ct)
    del ct
    clock.lap('t_pre')
    t = torch.from_numpy(x).to(device).half()
    del x
    pc, pt = sliding_dual(models['dual'], t, tta=tta)
    del t
    clock.lap('t_net')
    comp = comp_te.labels_at_native(pc.flip((1, 2, 3)), shape)      # as components/test.py (identical mask)
    del pc
    clock.lap('t_comp_up')
    # TS: back to 0.7 mm in the network orientation, then the labels flipped. The interpolation maps voxel centres
    # symmetrically, so this equals flipping the 27 probability maps first (up to floating-point ties: 1 voxel in 16 M
    # in a test) without a copy of them (~15 GB on the largest VerSe scans).
    ts = TS_TO_VERSE[flip3(comp_te.labels_at_native(pt, shape))]
    del pt

    # 1 combine: TS's C1 / C2 / S1 / sacrum (MASK_LEVELS, each >= MIN_INST_ML) leave the 4-colour input
    vox_ml = SRC_SPACING ** 3 / 1000
    min_vox = fc_tr.min_vox(SRC_SPACING)
    n_ts = np.bincount(ts.ravel(), minlength=256)
    use = [l for l in MASK_LEVELS if n_ts[l] >= min_vox]
    lut = np.zeros(256, bool)
    lut[use] = True
    mask = lut[ts]
    bone = (comp > 0) & ~mask
    facts = {'ts_c1_ml': n_ts[1] * vox_ml, 'ts_c2_ml': n_ts[2] * vox_ml, 'ts_s1_ml': n_ts[26] * vox_ml,
             'ts_sacrum_ml': n_ts[27] * vox_ml,
             'masked_bone_ml': float(np.count_nonzero(comp[mask])) * vox_ml}
    clock.lap('t_ts_up')

    # 2 four_colour (input as four_colour training.cache_scan, prediction as four_colour/test.py predict_scan)
    pieces, cols, log, sl = None, [], [], None
    if bone.any():
        lo, hi = fc_tr.crop_box(bone)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        c = torch.from_numpy(np.where(bone[sl], comp[sl], 0)).to(device)
        size = fc_tr.net_shape(c.shape)
        x = torch.stack([F.interpolate((c == p).float()[None, None], size=size, mode='area')[0, 0]
                         for p in fc_tr.COMP_PARTS]).half()
        del c
        clock.lap('t_fc_pre')
        probs, log = fc_tr.predict_colours(models['four_colour'], x, tta=tta)
        del x
        clock.lap('t_fc_net')
        crop = tuple(int(b - a) for a, b in zip(lo, hi))
        col = F.interpolate(probs[None, 1:].half(), size=crop, mode='trilinear', align_corners=False)[0]
        del probs
        col = (col.argmax(0) + 1).to(torch.uint8).cpu().numpy()
        pieces, cols = fc_tr.colour_instances(np.where(bone[sl], col, 0).astype(np.uint8), min_vox)
        del col
    else:
        clock.lap('t_fc_pre')
        clock.lap('t_fc_net')
    del bone

    # 3 instances: TS C1 = 1, C2 = 2 (when used), four_colour's vertebrae, TS S1 + sacrum last (one piece). Put together
    # in int32 and checked against uint8 at the end: around a masked sacrum four_colour can leave hundreds of specks
    # (a few voxels each), most of which join TS's vertebra below.
    ids = np.zeros(256, np.int64)
    n = 0
    for l in TOP_LEVELS:
        if l in use:
            n += 1
            ids[l] = n
    n_fc = int(pieces.max()) if pieces is not None and pieces.size else 0
    top = n + n_fc + 1
    inst = np.zeros(shape, np.int32)
    if n_fc:
        inst[sl] = np.where(pieces > 0, pieces.astype(np.int32) + n, 0)
    del pieces
    bottom = [lv for lv in BOTTOM_LEVELS if lv in use]
    if bottom:
        ids[bottom] = top
    inst[mask] = ids[ts[mask]]                          # masked voxels are never four_colour bone: no overlap
    del mask

    def consecutive(inst, ids):
        remap = np.zeros(top + 1, np.int32)
        present = np.nonzero(np.bincount(inst.ravel(), minlength=top + 1))[0]
        remap[present] = np.arange(len(present))
        return remap[inst], remap[ids]

    # four_colour pieces < MIN_INST_ML touching a TS vertebra (the rim of TS's sacrum / C1 / C2 that the mask leaves in
    # the components mask: thin shells, tens of them around a sacrum) join it; ids are made consecutive again
    joined = 0
    ts_ids = [int(ids[l]) for l in use]
    if ts_ids and n_fc:
        size = np.bincount(inst.ravel(), minlength=top + 1)
        small = [i for i in range(n + 1, n + n_fc + 1) if 0 < size[i] < min_vox]
        if small:
            s26 = np.ones((3, 3, 3), bool)
            objs = ndimage.find_objects(inst)
            for i in small:
                b = tuple(slice(max(0, q.start - 1), q.stop + 1) for q in objs[i - 1])
                m = inst[b] == i
                nb = inst[b][ndimage.binary_dilation(m, s26) & ~m]
                nb = nb[np.isin(nb, ts_ids)]
                if len(nb):
                    inst[b][m] = np.bincount(nb).argmax()
                    joined += 1
            if joined:
                inst, ids = consecutive(inst, ids)
    # still more than uint8 holds: four_colour pieces < MIN_INST_ML (counted by neither the scores here nor stage 2,
    # MIN_TOKEN_ML) become background
    if inst.max() > 255:
        size = np.bincount(inst.ravel())
        keep_ids = {int(ids[l]) for l in use}
        tiny = [i for i in range(1, len(size)) if 0 < size[i] < min_vox and i not in keep_ids]
        lut = np.arange(len(size), dtype=np.int32)
        lut[tiny] = 0
        inst = lut[inst]
        inst, ids = consecutive(inst, ids)
        print(f'{scan}: {len(tiny)} four_colour pieces < {fc_tr.MIN_INST_ML} ml left as background '
              f'({joined} joined a TS vertebra), {int(inst.max())} vertebrae', flush=True)
    if inst.max() > 255:
        raise ValueError(f'{scan}: {int(inst.max())} vertebrae do not fit uint8')
    inst = inst.astype(np.uint8)
    facts['rim_pieces_joined'] = joined
    facts['ts_instances'] = ' '.join(f'{LEVEL_NAMES[l]}={ids[l]}' for l in MASK_LEVELS if l in use)
    torch.cuda.empty_cache()
    clock.lap('t_fc_post')
    times = dict(clock.t)
    times['t_total'] = sum(times.values())
    return img, comp, ts, inst, cols, log, facts, times


# ----------------------------------------------------------------------------------------------- scoring
def whole_scores(pred, gt, gcomp, min_vox):
    """Every ground-truth vertebra (all its voxels) vs the predicted vertebrae -> (scan dict, {level: dict})."""
    vox_ml = SRC_SPACING ** 3 / 1000
    free = (gcomp == comp_tr.IGNORE) & (gt == 0)          # unannotated bone: a prediction there is free
    total = np.bincount(pred.ravel(), minlength=int(pred.max()) + 1)
    on_free = np.bincount(pred[free], minlength=len(total))
    p = np.where(free, 0, pred)
    m = (gt > 0) | (p > 0)
    g = gt[m].astype(np.int64)
    p = p[m].astype(np.int64)
    levels = np.unique(g[g > 0])
    pids = np.unique(p[p > 0])
    if len(levels) == 0:
        return dict(whole_n_gt=0), {}
    npp = int(p.max()) + 1 if len(p) else 1
    conf = np.bincount(g * npp + p, minlength=(int(g.max()) + 1) * npp).reshape(-1, npp)
    size_g = conf[levels].sum(1)
    best = np.zeros(len(levels))
    matched, extra, fp = set(), 0, 0.0
    if len(pids):
        size_p = conf[:, pids].sum(0)
        dice = 2 * conf[np.ix_(levels, pids)] / (size_g[:, None] + size_p[None, :])
        r, c = linear_sum_assignment(-dice)
        best[r] = dice[r, c]
        matched = {int(j) for i, j in zip(r, c) if dice[i, j] >= DETECT_DICE}
        # predicted vertebrae of annotated bone: >= min_vox, at most half of them on unannotated bone (a sacrum or a
        # vertebra the ground truth left out is neither counted nor extra)
        own = (total[pids] >= min_vox) & (on_free[pids] <= 0.5 * total[pids])
        extra = int(sum(own[j] and j not in matched for j in range(len(pids))))
        n_pred = int(own.sum())
        fp = float(conf[0, pids].sum() * vox_ml)
    else:
        n_pred = 0
    verts = {int(l): dict(whole_voxels=int(size_g[i]), whole_dice=float(best[i]),
                          detected=bool(best[i] >= DETECT_DICE)) for i, l in enumerate(levels)}
    return dict(whole_n_gt=len(levels), whole_n_pred=n_pred, whole_count_ok=n_pred == len(levels),
                whole_dice=float(best.mean()), whole_detected=float(np.mean(best >= DETECT_DICE)),
                whole_extra=extra, whole_fp_ml=fp, whole_missed_ml=float(conf[levels, 0].sum() * vox_ml)), verts


def fair_count(pred, gid, gcomp, min_vox, n_gt):
    """count ok without the predicted vertebrae lying mostly on ground-truth 255 bone (inference/analysis/ablation.py):
    counted = >= min_vox on kept ground-truth voxels (as score_instances), fair = those with <= 50 % of their voxels
    on ground-truth component 255."""
    kept = (gid > 0) & (gid != fc_tr.IGNORE)
    npid = int(pred.max()) + 1
    on_kept = np.bincount(pred[kept], minlength=npid)
    total = np.bincount(pred.ravel(), minlength=npid)
    on_ign = np.bincount(pred[gcomp == comp_tr.IGNORE], minlength=npid)
    n = sum(1 for i in range(1, npid) if on_kept[i] >= min_vox and on_ign[i] <= 0.5 * total[i])
    return dict(n_pred_fair=n, count_ok_fair=n == n_gt)


def score(args, dataset, scan, comp, inst, cols, log):
    """-> (scan row, vertebra rows) of one study's prediction against its ground truth."""
    _, gcomp = comp_tr.load_comp(dataset, scan, args.paths)
    if gcomp.shape != comp.shape:
        raise ValueError(f'{scan}: prediction {comp.shape} vs ground-truth component mask {gcomp.shape}')
    gt = comp_te.load_gt(dataset, scan, args.paths, gcomp.shape)
    s_comp, _, _ = comp_te.score_scan(comp, gcomp, gt, dataset)
    row = {f'comp_{k}': s_comp.get(k, float('nan')) for k in COMP_KEYS}
    agrees = [w['agree'] for w in log if not math.isnan(w['agree'])]
    row.update(steps_bad=fc_tr.colour_steps(cols), windows=len(log),
               min_agree=min(agrees) if agrees else float('nan'), low_agree=bool(agrees) and min(agrees) < fc_tr.LOW_AGREE)
    sl = comp_te.bbox_slices(gcomp > 0, gt > 0, inst > 0)
    if sl is None:
        return row, []
    g, gc, p = gt[sl], gcomp[sl], inst[sl]
    min_vox = fc_tr.min_vox(SRC_SPACING)
    gid, slot = fc_te.kept_ground_truth(gc, g, dataset)
    s, verts = fc_tr.score_instances(p, gid, min_vox)
    row.update(s)
    row.update(fair_count(p, gid, gc, min_vox, s.get('n_gt', 0)))
    w, wverts = whole_scores(p, g, gc, min_vox)
    row.update(w)
    by_slot = {v: k for k, v in slot.items()}
    per_level = {}
    for k, v in verts.items():
        per_level[by_slot[k - 1]] = dict(kept=True, voxels=v['voxels'], cover_main=v['cover_main'], dice=v['dice'],
                                         clean=v['clean'], split=v['split'], merged=v['merged'])
    for level, v in wverts.items():
        per_level.setdefault(level, dict(kept=False)).update(v)
    rows = []
    for level in sorted(per_level, key=lambda l: comp_te.level_rank(l, dataset)):
        name = fc_tr.level_name(level, dataset)
        rows.append(dict(scan=scan, level=level, name=name, region=fc_tr.region(name), **per_level[level]))
    return row, rows


# ----------------------------------------------------------------------------------------------- run
def start_fresh_if_changed(out_dir, info, overwrite, files):
    """Results of other checkpoints / tta (or --overwrite) are removed; run.json records what these results are from."""
    meta = os.path.join(out_dir, 'run.json')

    def key(i):
        return tuple((i.get(m, {}).get('epoch'), i.get(m, {}).get('mtime')) for m in ('components', 'four_colour')) + \
            (i.get('tta'), i.get('totalsegmentator', {}).get('mtime'), i.get('design'), tuple(i.get('mask_levels', ())))
    if os.path.exists(meta):
        with open(meta) as f:
            old = json.load(f)
        if key(old) != key(info) and not overwrite:
            print(f'{out_dir}: a checkpoint or the tta setting changed since these results: starting again', flush=True)
            overwrite = True
    if overwrite:
        remove(*files)
    with open(meta, 'w') as f:
        json.dump(info, f, indent=1)


def run_set(args, test_set, scans, models, info, device):
    dataset = DATASET[test_set]
    out_dir = set_dir(args, test_set)
    mask_dirs = {k: os.path.join(args.out, test_set, k) for k in ('components', 'totalsegmentator', 'instances')}
    for d in [out_dir, *mask_dirs.values()]:
        os.makedirs(d, exist_ok=True)
    scan_csv, vert_csv = os.path.join(out_dir, 'per_scan.csv'), os.path.join(out_dir, 'per_vertebra.csv')
    start_fresh_if_changed(out_dir, info, args.overwrite, [scan_csv, vert_csv])
    reasons = dict(scans)
    done = {r['scan'] for r in read(scan_csv)}
    todo = [s for s, _ in scans if s not in done]
    print(f'=== {TITLE[test_set]}: {len(todo)} of {len(scans)} studies to run -> {out_dir}', flush=True)
    failed, spent = [], []
    for i, scan in enumerate(todo):
        if comp_tr.free_gb() < MIN_FREE_GB:
            print(f'only {comp_tr.free_gb():.0f} GB RAM free: stopping (run again to continue)', flush=True)
            sys.exit(EXIT_LOW_RAM)
        t_scan = time.perf_counter()
        try:
            img, comp, ts, inst, cols, log, facts, times = infer(models, args, dataset, scan, device)
            t0 = time.perf_counter()
            save_nii(img, comp, os.path.join(mask_dirs['components'], scan + '.nii.gz'))
            save_nii(img, ts, os.path.join(mask_dirs['totalsegmentator'], scan + '.nii.gz'))
            save_nii(img, inst, os.path.join(mask_dirs['instances'], scan + '.nii.gz'))
            del ts
            times['t_save'] = time.perf_counter() - t0
            t0 = time.perf_counter()
            s, rows = score(args, dataset, scan, comp, inst, cols, log)
            times['t_score'] = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001
            print(f'{scan}: FAILED {e!r}', flush=True)
            failed.append(scan)
            torch.cuda.empty_cache()
            continue
        s.update(scan=scan, fov=comp_te.fov(args, dataset, scan), test_reason=reasons.get(scan, ''),
                 anatomy=args.anatomy.get(scan, '') if dataset == 'verse' else '',
                 shape='x'.join(map(str, comp.shape)), mvox=comp.size / 1e6, **facts, **times)
        del img, comp, inst
        append(scan_csv, SCAN_FIELDS, [s])
        append(vert_csv, VERT_FIELDS, rows)
        spent.append(time.perf_counter() - t_scan)
        eta = np.mean(spent) * (len(todo) - i - 1) / 60
        print(f'[{i + 1}/{len(todo)}] {scan}: kept {s.get("n_gt", 0)} vertebrae, {s.get("n_pred", 0)} predicted, '
              f'count ok {s.get("count_ok", "")} (fair {s.get("count_ok_fair", "")}), clean {num(s.get("clean")):.2f}, '
              f'matched Dice {num(s.get("matched_dice")):.3f} | TS {facts["ts_instances"] or "-"} | whole '
              f'{s.get("whole_n_gt", 0)} vertebrae, Dice {num(s.get("whole_dice")):.3f}, {s.get("whole_extra", 0)} extra '
              f'| parts Dice {num(s["comp_dice_mean"]):.3f} | inference {times["t_total"]:.1f} s (network + '
              f'upsampling {times["t_pre"] + times["t_net"] + times["t_comp_up"] + times["t_ts_up"]:.1f}, 4-colour '
              f'{times["t_fc_pre"] + times["t_fc_net"] + times["t_fc_post"]:.1f}) | ~{eta:.0f} min left', flush=True)
    write_summary(args, test_set, info)
    return failed


# ----------------------------------------------------------------------------------------------- reports
def models_line(info):
    c, f, t = info['components'], info['four_colour'], info.get('totalsegmentator', {})
    return (f'Shared frozen TotalSegmentator encoder ({t.get("encoder_tensors_identical", "?")} tensors identical in '
            f'the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run {c["run"]} '
            f'checkpoint {c["checkpoint"]}, epoch {c["epoch"]}) -> TS {" / ".join(info.get("mask_levels", []))} out '
            f'of the 4-colour input, added as their own vertebrae -> four_colour run {f["run"]} checkpoint '
            f'{f["checkpoint"]} (epoch {f["epoch"]}). Mirror tta {info["tta"]} (components, four_colour), GPU '
            f'{info.get("gpu", "?")}. Input = the CT only.')


def references(args, test_set):
    """four_colour/test.py results of this test set, when that script has run: [(title, scan rows, vertebra rows)]."""
    out = []
    for title, d in (('4-colour on ground-truth components',
                      os.path.join(FC_EVAL, args.four_colour_run, args.four_colour_checkpoint, test_set)),
                     ('zero-shot TotalSegmentator', os.path.join(FC_EVAL, 'totalsegmentator', test_set))):
        sc = read(os.path.join(d, 'per_scan.csv'))
        if not sc:
            continue
        meta = os.path.join(d, 'run.json')
        if os.path.exists(meta):
            with open(meta) as f:
                title += f' (epoch {json.load(f).get("epoch")})'
        out.append((title, sc, read(os.path.join(d, 'per_vertebra.csv'))))
    return out


def sep_vert_line(title, name, rows):
    if not rows:
        return f'| {title} | {name} | 0 | | | | | |'
    return (f'| {title} | {name} | {len(rows)} | {rate(rows, "clean")} | {rate(rows, "split")} | {rate(rows, "merged")} '
            f'| {avg(rows, "dice")} | {avg(rows, "cover_main")} |')


def sep_scan_line(title, name, rows):
    if not rows:
        return f'| {title} | {name} | 0 | | | | | |'
    return (f'| {title} | {name} | {len(rows)} | {rate(rows, "all_clean")} | {rate(rows, "count_ok")} '
            f'| {rate(rows, "count_ok_fair")} | {rate(rows, "order_ok")} | {avg(rows, "matched_dice")} |')


def whole_vert_line(name, rows):
    if not rows:
        return f'| {name} | 0 | | |'
    return f'| {name} | {len(rows)} | {avg(rows, "whole_dice")} | {rate(rows, "detected")} |'


def time_lines(sc):
    total = values(sc, 't_total').mean()
    lines = ['| step | mean | sd | median | p90 | max | share of the total |', '|---|---|---|---|---|---|---|']
    for key, label in STEPS:
        v = values(sc, key)
        lines.append(f'| {label} | {v.mean():.1f} | {v.std():.1f} | {np.median(v):.1f} | {np.percentile(v, 90):.1f} '
                     f'| {v.max():.1f} | {v.mean() / total:.0%} |')
    return lines


def write_summary(args, test_set, info):
    out_dir = set_dir(args, test_set)
    sc, vt = read(os.path.join(out_dir, 'per_scan.csv')), read(os.path.join(out_dir, 'per_vertebra.csv'))
    if not sc:
        return
    n_all = len(set_scans(args, test_set))
    kept = [r for r in vt if r['kept'] == 'True']
    mv = values(sc, 'mvox')
    lines = [f'# Stage 1, CT -> shared TS encoder -> components + TS decoders -> 4-colour vertebrae: {TITLE[test_set]}', '',
             f'{len(sc)} of {n_all} studies. {models_line(info)}', '',
             '## Inference time per study (seconds)', ''] + time_lines(sc)
    lines += ['', f'Total = CT file to vertebra mask in memory, the GPU synchronised at every step. Not in it: writing '
              f'the three NIfTI masks ({values(sc, "t_save").mean():.1f} s per study) and the scoring '
              f'({values(sc, "t_score").mean():.1f} s). Study size at 0.7 mm: median {np.median(mv):.0f} M voxels '
              f'(largest {mv.max():.0f} M). One study after another; both networks warmed up first.']

    lines += ['', '## Vertebra separation: kept ground-truth vertebrae (as four_colour/test.py)', '',
              'Scored on the body / arch / spinous voxels of the ground-truth component mask (C1, C2, cut / unannotated '
              'vertebrae are 255 there, not scored). clean = one predicted vertebra holds >= 80 % of the ground-truth '
              'vertebra and not >= 20 % of another; split = >= 2 predicted vertebrae hold >= 20 % of it; merged = its '
              'main predicted vertebra holds >= 20 % of another; matched Dice = Hungarian pairing; main share = share '
              'of it in its main predicted vertebra. No level names. count ok (fair) leaves out predicted vertebrae '
              'lying mostly (> 50 %) on ground-truth 255 bone (sacrum, C1 / C2, cut / left-out vertebrae).', '',
              '| model | vertebrae | n | clean | split | merged | matched Dice | main share |',
              '|---|---|---|---|---|---|---|---|']
    groups = [('all', None), ('cervical', 'cervical'), ('thoracic', 'thoracic'), ('lumbar', 'lumbar')]
    for name, reg in groups:
        lines.append(sep_vert_line('stage 1 (CT)', name, [r for r in kept if reg is None or r['region'] == reg]))
    lines += ['', '| model | scans | n | all clean | count ok | count ok (fair) | order ok | matched Dice |',
              '|---|---|---|---|---|---|---|---|', sep_scan_line('stage 1 (CT)', 'all', sc)]
    if test_set == 'verse_test':
        for reason, label in fc_te.TEST_RELEASES:
            lines.append(sep_scan_line('stage 1 (CT)', label, [r for r in sc if r['test_reason'] == reason]))

    refs = references(args, test_set)
    if refs:
        common = set(r['scan'] for r in sc)
        for _, rsc, _ in refs:
            common &= {r['scan'] for r in rsc}
        lines += ['', f'### Same scans, other inputs ({len(common)} scans scored by all; four_colour/test.py results)',
                  '', '| model | vertebrae | n | clean | split | merged | matched Dice | main share |',
                  '|---|---|---|---|---|---|---|---|']
        entries = [('stage 1 (CT)', [r for r in sc if r['scan'] in common],
                    [r for r in kept if r['scan'] in common])]
        entries += [(t, [r for r in rsc if r['scan'] in common], [r for r in rvt if r['scan'] in common])
                    for t, rsc, rvt in refs]
        for title, _, rvt in entries:
            for name, reg in groups:
                lines.append(sep_vert_line(title, name, [r for r in rvt if reg is None or r['region'] == reg]))
        lines += ['', '| model | scans | n | all clean | count ok | count ok (fair) | order ok | matched Dice |',
                  '|---|---|---|---|---|---|---|---|']
        for title, rsc, _ in entries:
            lines.append(sep_scan_line(title, 'all', rsc))
    else:
        lines += ['', 'Reference rows (4-colour on ground-truth components, zero-shot TotalSegmentator on the same '
                  'scans) appear here once four_colour/test.py has run; then `uv run stage1.py -s --summary-only`.']

    lines += ['', '## Whole vertebrae: every ground-truth vertebra, all its voxels', '',
              f'C1, C2 and cut vertebrae included. Hungarian pairing on Dice with the predicted vertebrae; detected = '
              f'matched Dice >= {DETECT_DICE}; extra = predicted vertebrae without a match. Predicted bone on '
              'unannotated bone (ground-truth component 255 without a level: the sacrum, vertebrae the ground truth '
              'left out) is free, and a predicted vertebra mostly there is not counted.', '', '| vertebrae | n | matched Dice | detected |', '|---|---|---|---|']
    for name, reg in groups:
        lines.append(whole_vert_line(name, [r for r in vt if reg is None or r['region'] == reg]))
    lines += ['', '| level | n | matched Dice | detected |', '|---|---|---|---|']
    dataset = DATASET[test_set]
    for level in sorted({int(r['level']) for r in vt}, key=lambda l: comp_te.level_rank(l, dataset)):
        rows = [r for r in vt if int(r['level']) == level]
        lines.append(whole_vert_line(rows[0]['name'], rows))
    extra = values(sc, 'whole_extra')
    lines += ['', '| scans | n | count ok | matched Dice | detected | extra vertebrae per scan | scans with extra '
              '| bone on GT background (ml) | GT vertebra missed (ml) |', '|---|---|---|---|---|---|---|---|---|',
              f'| all | {len(sc)} | {rate(sc, "whole_count_ok")} | {avg(sc, "whole_dice")} | {avg(sc, "whole_detected")} '
              f'| {extra.mean():.2f} | {int((extra > 0).sum())} | {avg(sc, "whole_fp_ml", 1)} '
              f'| {avg(sc, "whole_missed_ml", 1)} |']

    used = [r.get('ts_instances', '') for r in sc]
    lines += ['', f'## TS decoder: {" / ".join(LEVEL_NAMES[lv] for lv in MASK_LEVELS)} (removed from the 4-colour '
              'input, own vertebrae; S1 + sacrum one)', '',
              f'Scans with a TS vertebra used: C1 {sum("C1=" in u for u in used)}, C2 {sum("C2=" in u for u in used)}, '
              f'S1 {sum("S1=" in u for u in used)}, sacrum {sum("sacrum=" in u for u in used)} of {len(sc)} (each '
              f'needs >= {fc_tr.MIN_INST_ML} ml). Mean volume (ml): C1 {avg(sc, "ts_c1_ml", 1)}, '
              f'C2 {avg(sc, "ts_c2_ml", 1)}, '
              f'S1 {avg(sc, "ts_s1_ml", 1)}, sacrum {avg(sc, "ts_sacrum_ml", 1)}; '
              f'components bone removed by the mask {avg(sc, "masked_bone_ml", 1)} ml per scan; rim pieces (< '
              f'{fc_tr.MIN_INST_ML} ml) joined to a TS vertebra {avg(sc, "rim_pieces_joined", 1)} per scan. C1 / C2 detection: '
              'the whole-vertebra table above (levels C1, C2).']
    lines += ['', '## Components stage: part mask vs the ground-truth component mask', '',
              '| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml |',
              '|---|---|---|---|---|---|---|---|---|---|',
              f'| all | {len(sc)} | ' + ' | '.join(avg(sc, f'comp_{k}', 1 if k == 'fp_ml' else 3) for k in COMP_KEYS) + ' |']

    bad = sorted(sc, key=lambda r: (num(r.get('clean')) if not math.isnan(num(r.get('clean'))) else -1,
                                    num(r.get('whole_dice'))))[:15]
    lines += ['', '## Worst scans (share of clean kept vertebrae)', '',
              '| scan | FOV | kept | predicted | clean | matched Dice | whole Dice | extra | parts Dice | seconds |',
              '|---|---|---|---|---|---|---|---|---|---|']
    lines += [f'| {r["scan"]} | {r["fov"]} | {r.get("n_gt", "")} | {r.get("n_pred", "")} | {num(r.get("clean")):.2f} '
              f'| {num(r.get("matched_dice")):.3f} | {num(r.get("whole_dice")):.3f} | {r.get("whole_extra", "")} '
              f'| {num(r.get("comp_dice_mean")):.3f} | {num(r.get("t_total")):.0f} |' for r in bad]
    with open(os.path.join(out_dir, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def write_overall(args):
    """evaluation/stage1/summary.md: both test sets side by side."""
    done = []
    for test_set in SETS:
        d = set_dir(args, test_set)
        sc = read(os.path.join(d, 'per_scan.csv'))
        if not sc or not os.path.exists(os.path.join(d, 'run.json')):
            continue
        with open(os.path.join(d, 'run.json')) as f:
            info = json.load(f)
        kept = [r for r in read(os.path.join(d, 'per_vertebra.csv')) if r['kept'] == 'True']
        done.append((test_set, sc, kept, info))
    if not done:
        return
    lines = ['# Stage 1, CT -> shared TS encoder -> components + TS decoders -> 4-colour vertebrae', '']
    lines += [f'{TITLE[t]}: {models_line(info)}' for t, _, _, info in done]
    lines += ['', '## Inference time per study (seconds, CT file to vertebra mask in memory)', '',
              '| set | studies | mean | sd | median | p90 | max |', '|---|---|---|---|---|---|---|']
    pooled = []
    for t, sc, _, _ in done:
        v = values(sc, 't_total')
        pooled.append(v)
        lines.append(f'| {TITLE[t]} | {len(v)} | {v.mean():.1f} | {v.std():.1f} | {np.median(v):.1f} '
                     f'| {np.percentile(v, 90):.1f} | {v.max():.1f} |')
    if len(done) > 1:
        v = np.concatenate(pooled)
        lines.append(f'| both | {len(v)} | {v.mean():.1f} | {v.std():.1f} | {np.median(v):.1f} '
                     f'| {np.percentile(v, 90):.1f} | {v.max():.1f} |')
    lines += ['', '## Scores', '',
              '| set | studies | clean kept vertebrae | all-clean scans | count ok | count ok (fair) | matched Dice '
              '| whole Dice | whole detected | extra per scan | parts mean Dice | bone Dice |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for t, sc, kept, _ in done:
        lines.append(f'| {TITLE[t]} | {len(sc)} | {rate(kept, "clean")} | {rate(sc, "all_clean")} '
                     f'| {rate(sc, "count_ok")} | {rate(sc, "count_ok_fair")} | {avg(sc, "matched_dice")} | {avg(sc, "whole_dice")} '
                     f'| {avg(sc, "whole_detected")} | {avg(sc, "whole_extra", 2)} | {avg(sc, "comp_dice_mean")} '
                     f'| {avg(sc, "comp_dice_bone")} |')
    lines += ['', 'Details, the steps of the time and the reference rows: <test set>/summary.md.']
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(args.eval_dir, 'summary.md'), 'w') as f:
        f.write(text)
    print(text, flush=True)


def main():
    args = parse_args()
    os.makedirs(args.eval_dir, exist_ok=True)
    scans_of = {t: set_scans(args, t) for t in args.sets}
    if args.summary_only:
        for t in args.sets:
            meta = os.path.join(set_dir(args, t), 'run.json')
            if os.path.exists(meta):
                with open(meta) as f:
                    write_summary(args, t, json.load(f))
        write_overall(args)
        return
    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    models, info = load_models(args, device)
    print(models_line(info), flush=True)
    warm_up(models, device, tta=not args.no_tta)
    failed = []
    for t in args.sets:
        failed += run_set(args, t, scans_of[t], models, info, device)
    write_overall(args)
    if failed:
        print(f'{len(failed)} studies failed: {failed}', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
