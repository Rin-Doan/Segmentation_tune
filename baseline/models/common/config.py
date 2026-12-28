"""Shared settings of the baselines: paths (-c cluster, the default / -s DGX Spark), the split, label maps, NIfTI
helpers and the job time budget.

Data = the same prepared scans as training_original (validation/prepare/prepare.py and training/prepare/prepare.py):
0.7 mm isotropic, array layout (I, P, L) (axis 0 superior -> inferior, axis 1 anterior -> posterior, axis 2 right ->
left), CT in HU clipped to [-200, 1800], ground truth = VerSe numbers (1-7 C1-C7, 8-19 T1-T12, 20-24 L1-L5, 25 L6,
28 T13; RSNA2022: 1-7 C1-C7, 8-11 T1-T4).

Split = training_original's (split.csv here is a frozen copy of training_original/experiment3/level/split.csv, whose
'split' column is experiment2/split.csv's): the official VerSe 2019 + 2020 split, train 141 / val 120 / test 113
scans; RSNA2022 (87 studies) is an external test set only. check_split() stops a script when the copy and
training_original's files disagree.
"""
import argparse
import csv
import os
import sys
import time

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.dirname(HERE)                                   # baseline/models
SEGMENTATION_DIR = os.path.dirname(os.path.dirname(MODELS_DIR))      # .../segmentation  (cluster: /home/s222440401/project/segmentation)
SPLIT_CSV = os.path.join(MODELS_DIR, 'split.csv')
SOURCE_SPLITS = (os.path.join(SEGMENTATION_DIR, 'training_original', 'experiment2', 'split.csv'),
                 os.path.join(SEGMENTATION_DIR, 'training_original', 'experiment3', 'level', 'split.csv'))

SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
CLUSTER_DATA = '/vast/s222440401'       # this cluster: /vast/s222440401 (same tree as /scratch/s222440401)
TS_FOLDER = ('Dataset292_TotalSegmentator_part2_vertebrae_1532subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres')
PATHS = {
    'spark': dict(
        verse=dict(image=f'{SPARK_DATA}/Verse/images_nii', gt=f'{SPARK_DATA}/Verse/segmentations_nii',
                   comp=f'{SPARK_DATA}/VerSe_components/segmentations_nii'),
        rsna=dict(image=f'{SPARK_DATA}/segmentation/agg_data/images_nii',
                  gt=f'{SPARK_DATA}/segmentation/agg_data/segmentations_nii',
                  comp=f'{SPARK_DATA}/RSNA2022_components/segmentations_nii'),
        ts=f'{SPARK_DATA}/totalsegmentator_weights/{TS_FOLDER}',
        pipeline=f'{SPARK_DATA}/segmentation/training_original/inference/pipeline/stage2/levels',
        out=f'{SPARK_DATA}/segmentation/baseline',
        eval=os.path.join(MODELS_DIR, 'evaluation')),
    'cluster': dict(
        verse=dict(image=f'{CLUSTER_DATA}/Verse_validation/images_nii', gt=f'{CLUSTER_DATA}/Verse_validation/segmentations_nii',
                   comp=f'{CLUSTER_DATA}/VerSe_components/segmentations_nii'),
        rsna=dict(image=f'{CLUSTER_DATA}/agg_data/images_nii', gt=f'{CLUSTER_DATA}/agg_data/segmentations_nii',
                  comp=f'{CLUSTER_DATA}/RSNA2022_components/segmentations_nii'),
        ts=f'{CLUSTER_DATA}/totalsegmentator_weights/{TS_FOLDER}',
        pipeline=f'{CLUSTER_DATA}/segmentation/training_original/inference/pipeline/stage2/levels',
        out=f'{CLUSTER_DATA}/segmentation/baseline',
        eval=f'{CLUSTER_DATA}/segmentation/baseline/evaluation'),
}

SRC_SPACING = 0.7                       # mm, the prepared scans
EXIT_RESUBMIT = 75                      # "not finished, run me again": the SLURM scripts queue the next job
EXIT_STOP = 2                           # a setup problem: running again would not help

# ----------------------------------------------------------------------------------------------- labels
VERSE_NAME = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
              **{i: f'L{i - 19}' for i in range(20, 25)}, 25: 'L6', 26: 'S1', 27: 'sacrum', 28: 'T13'}
# the trained baselines' classes: 0 background, 1-24 C1 .. L5, 25 L6, 26 T13 (VerSe 28); S1 / sacrum are not in the
# ground truth
CLASS_TO_VERSE = np.array(list(range(0, 26)) + [28], np.uint8)
N_CLASSES = len(CLASS_TO_VERSE)         # 27 with the background
VERSE_TO_CLASS = np.zeros(256, np.uint8)
VERSE_TO_CLASS[CLASS_TO_VERSE] = np.arange(N_CLASSES)
CLASS_NAMES = ['background'] + [VERSE_NAME[int(v)] for v in CLASS_TO_VERSE[1:]]
# zero-shot TotalSegmentator (Dataset292): 1 sacrum, 2 S1, 3 L5 .. 26 C1 -> VerSe numbers (as training_original's
# inference/stage1.py TS_TO_VERSE)
TS_N_CLASSES = 27
TS_TO_VERSE = np.array([0, 27, 26] + [27 - k for k in range(3, TS_N_CLASSES)], np.uint8)


def region(v):
    return 'C' if v <= 7 else 'T' if v <= 19 or v == 28 else 'L' if v <= 25 else 'S'


# ----------------------------------------------------------------------------------------------- saved weights
# The best weights of every trained baseline are also gathered in one place: <out>/models_weight/<model>/ (cluster:
# /vast/s222440401/segmentation/baseline/models_weight) -- checkpoint_best.pth and checkpoint_final.pth; Payer: the
# final checkpoints of its three stages (the authors pick no best: the last iteration is their model);
# totalsegmentator_zs: the pre-trained Dataset292 checkpoint it uses. The training scripts update them whenever a
# checkpoint is saved, and at the start of a job (so a run that finished earlier is synced too).
def weights_dir(paths, model):
    return os.path.join(paths['out'], 'models_weight', model)


def copy_weights(src, dest_dir, name=None):
    """Copy a weights file into dest_dir (atomically: a temporary file, then a rename). Skipped when the copy has
    the same size and is not older. -> True when copied."""
    import shutil
    if not os.path.exists(src):
        return False
    os.makedirs(dest_dir, exist_ok=True)
    dst = os.path.join(dest_dir, name or os.path.basename(src))
    if (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)
            and os.path.getmtime(dst) >= os.path.getmtime(src)):
        return False
    tmp = dst + '.tmp'
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    print(f'weights copied: {src} -> {dst}', flush=True)
    return True


# ----------------------------------------------------------------------------------------------- arguments
def add_location_args(parser):
    loc = parser.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true', help=f'cluster paths ({CLUSTER_DATA}); also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'DGX Spark paths ({SPARK_DATA})')
    return parser


def location(args):
    return 'spark' if args.spark else 'cluster'


def paths_of(args):
    return PATHS[location(args)]


# ----------------------------------------------------------------------------------------------- split
def read_split():
    with open(SPLIT_CSV) as f:
        return {r['scan']: r for r in csv.DictReader(f)}


def check_split():
    """Stop when the frozen split.csv and training_original's split files disagree (a file that is not there, e.g. on
    a machine without training_original, is skipped)."""
    mine = read_split()
    for path in SOURCE_SPLITS:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            theirs = {r['scan']: r['split'] for r in csv.DictReader(f)}
        diff = [s for s in set(mine) | set(theirs) if mine.get(s, {}).get('split') != theirs.get(s)]
        if diff:
            print(f'split.csv differs from {path} for {len(diff)} scans (e.g. {sorted(diff)[:3]}): the baselines must '
                  f'use training_original\'s split. Copy the file again (experiment3/level/split.csv) or fix it.',
                  flush=True)
            sys.exit(EXIT_STOP)
    return mine


def scans(split_name):
    """Scans of 'train' / 'val' / 'test' (VerSe)."""
    return sorted(s for s, r in read_split().items() if r['split'] == split_name)


SETS = {'verse_test': ('verse', 'test'), 'verse_val': ('verse', 'val'), 'verse_train': ('verse', 'train'),
        'rsna': ('rsna', None)}


def set_scans(test_set, paths):
    """-> (dataset, [scans]) of a test set: verse_test = the 113 official test scans, rsna = every RSNA2022 study."""
    dataset, split_name = SETS[test_set]
    if dataset == 'rsna':
        return dataset, list_scans(paths['rsna']['gt'])
    return dataset, scans(split_name)


# ----------------------------------------------------------------------------------------------- files
def list_scans(folder):
    return sorted(f[:-7] if f.endswith('.nii.gz') else f[:-4] for f in os.listdir(folder)
                  if (f.endswith('.nii.gz') or f.endswith('.nii')) and '.tmp' not in f)


def find_volume(folder, scan):
    for ext in ('.nii.gz', '.nii'):
        p = os.path.join(folder, scan + ext)
        if os.path.exists(p):
            return p
    return None


def load_ct(dataset, scan, paths):
    """(nibabel image, CT float32 (I, P, L) at 0.7 mm)."""
    p = find_volume(paths[dataset]['image'], scan)
    if p is None:
        raise FileNotFoundError(f'{dataset} {scan}: no CT in {paths[dataset]["image"]}')
    img = nib.load(p)
    if not np.allclose(img.header.get_zooms()[:3], SRC_SPACING, atol=1e-3):
        raise ValueError(f'{scan}: spacing {img.header.get_zooms()[:3]}, expected {SRC_SPACING} mm')
    return img, np.asarray(img.dataobj, dtype=np.float32)


def load_gt(dataset, scan, paths):
    """Ground truth (VerSe numbers, int16, (I, P, L))."""
    p = find_volume(paths[dataset]['gt'], scan)
    if p is None:
        raise FileNotFoundError(f'{dataset} {scan}: no ground truth in {paths[dataset]["gt"]}')
    gt = np.asarray(nib.load(p).dataobj)
    return (np.rint(gt) if gt.dtype.kind == 'f' else gt).astype(np.int16)


def load_comp(dataset, scan, paths):
    """Ground-truth component mask (uint8: 1 body, 2 arch, 3 spinous, 255 = bone without a level / ignore) or None."""
    p = find_volume(paths[dataset]['comp'], scan)
    return None if p is None else np.asarray(nib.load(p).dataobj).astype(np.uint8)


def save_like(ref_img, arr, path):
    """Save arr with ref_img's affine and header (dtype of arr, no scaling); tmp file + rename."""
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(arr.dtype)
    hdr['scl_slope'], hdr['scl_inter'] = 1, 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-7] + f'.tmp{os.getpid()}.nii.gz'
    nib.save(nib.Nifti1Image(arr, ref_img.affine, hdr), tmp)
    os.replace(tmp, path)


def flip3(a):
    """All 3 axes flipped: layout (I, P, L) <-> (S, A, R), the RAS order nnU-Net's NibabelIOWithReorient hands to the
    networks (what TotalSegmentator was trained on); contiguous copy."""
    return np.ascontiguousarray(a[::-1, ::-1, ::-1])


# ----------------------------------------------------------------------------------------------- job time
class Deadline:
    """Wall-clock budget of this job: --hours from the start of the process (SLURM's --time=1-00:00:00 minus a
    margin). A script that runs out stops after its current item, saves, and exits EXIT_RESUBMIT."""

    def __init__(self, hours):
        self.start = time.time()
        self.end = self.start + hours * 3600 if hours and hours > 0 else float('inf')

    def left(self):
        return self.end - time.time()

    def passed(self, need_seconds=0.0):
        return time.time() + need_seconds > self.end


def add_time_args(parser, hours=23.0):
    parser.add_argument('--hours', type=float, default=hours,
                        help=f'time budget of this job in hours (default {hours}: SLURM --time is 24 h); when it runs '
                             f'out the script saves and exits {EXIT_RESUBMIT}, and the .sh script queues the next job '
                             f'(0 = no limit)')
    return parser


def n_cpus():
    for k in ('SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE'):
        if os.environ.get(k, '').isdigit():
            return int(os.environ[k])
    return len(os.sched_getaffinity(0))
