"""Payer et al. baseline: folders, the prepared scans in the authors' input format, their setup files, and the loader
of their code (vendor/).

The authors' data (vendor/verse2020/README_original.md, other/preprocess.py and docker/start_cv.py of their
repository):
  images_reoriented/<id>.nii.gz   CT reoriented to RAI (ITK: x right -> left, y anterior -> posterior, z inferior ->
                                  superior), origin 0, identity direction, Gaussian smoothing sigma 0.75 mm, clamped
                                  to [-1024, 8192], int16; <id>_seg.nii.gz = the labels, only reoriented (uint8)
  setup/landmarks.csv             per image 26 landmarks (index 0-24 = VerSe 1-25 C1 .. L6, 25 = VerSe 28 T13), x y z
                                  in mm of the reoriented image, nan = absent
  setup/valid_landmarks.csv       per image the indices present
  setup/cv/<k>/{train,val}.txt    image ids
Here the prepared 0.7 mm scans (array layout (I, P, L), common/config.py) are written in that form directly: the
array flipped along I is the RAI (z, y, x) array; spacing 0.7 mm, origin 0, identity direction. Landmarks = the
centres of mass of the ground-truth labels (how VerSe made its centroid files), every label of the scan.

Folders (<out> = common/config.py PATHS[...]['out']):
  <out>/payer/verse2020_dataset/  images_reoriented/ (train + val, with _seg), images_verse_test/, images_rsna/
                                  (inference inputs), landmarks/<scan>.json, setup/ (+ the two pickles of the
                                  landmark graph), prepare.json
  <out>/payer/runs/<stage>/       training: weights/ckpt-<iteration>.*, train.csv, done.json (--iters N:
                                  <stage>_iters<N>/)
  <out>/payer/inference/<checkpoint>/<set>/   the inference scripts' setup folder: spine_localization/,
                                  vertebrae_localization/, vertebrae_segmentation/
The training scripts read '../verse2020_dataset' relative to the working directory, so training.py runs in
<out>/payer/runs.
"""
import importlib.util
import json
import os
import pickle
import sys

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from common import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, 'vendor')
STAGES = ('spine_localization', 'vertebrae_localization', 'vertebrae_segmentation')
CV = 0                                  # setup/cv/0 = our train / val split
N_LANDMARKS = 26
LANDMARK_LABELS = list(range(1, 26)) + [28]       # landmark index -> VerSe number (the code's landmark_mapping)
LABEL_TO_INDEX = {v: i for i, v in enumerate(LANDMARK_LABELS)}
SIGMA = 0.75                            # preprocess.py --sigma 0.75 (README, docker/start_cv.py)
CLAMP = (-1024, 8192)                   # preprocess.py clamp()
MIN_PAIRS = 3                           # fewer train pairs: the authors' landmark-graph statistics are kept
PAD_HU = -200                           # outside the scan: the air value of the prepared (clipped) CT

# hyperparameters of the authors' training scripts (their __main__ blocks; cv is set by training.py)
TRAIN_CONFIG = {
    'spine_localization': dict(num_filters_base=96, dropout_ratio=0.25, activation='lrelu', learning_rate=0.0001,
                               model='unet', num_levels=5, spacing=8.0, info='d0_25_fin'),
    'vertebrae_localization': dict(num_filters_base=96, dropout_ratio=0.25, activation='lrelu', spatial_downsample=4,
                                   heatmap_sigma=3.0, learnable_sigma=False, learning_rate=0.0001, model='scn',
                                   local_activation='tanh', spatial_activation='tanh', num_levels=4, spacing=2.0,
                                   info='fin_cv'),
    'vertebrae_segmentation': dict(num_filters_base=96, dropout_ratio=0.25, activation='lrelu', learning_rate=0.0001,
                                   model='unet', num_levels=5, spacing=1.0, info='d0_25_fin'),
}
# ... and of their inference scripts (cv 'inference'; load_model_filenames, image / setup / output folders: test.py)
INFER_CONFIG = {
    'spine_localization': dict(num_filters_base=96, activation='lrelu', model='unet', num_levels=5, spacing=8.0),
    'vertebrae_localization': dict(num_filters_base=96, activation='lrelu', spatial_downsample=4,
                                   learning_rate=0.0001, model='scn', loss='l2', local_activation='tanh',
                                   spatial_activation='tanh', num_levels=4, spacing=2.0),
    'vertebrae_segmentation': dict(num_filters_base=96, activation='lrelu', model='unet', num_levels=5,
                                   spacing=1.0),
}


# ----------------------------------------------------------------------------------------------- folders
def root(paths):
    return os.path.join(paths['out'], 'payer')


def dataset_dir(paths):
    return os.path.join(root(paths), 'verse2020_dataset')


def setup_dir(paths):
    return os.path.join(dataset_dir(paths), 'setup')


def train_images_dir(paths):
    return os.path.join(dataset_dir(paths), 'images_reoriented')


def test_images_dir(paths, test_set):
    return os.path.join(dataset_dir(paths), f'images_{test_set}')


def landmark_file(paths, scan):
    return os.path.join(dataset_dir(paths), 'landmarks', scan + '.json')


def runs_dir(paths):
    return os.path.join(root(paths), 'runs')


def run_dir(paths, stage, iters=0):
    """runs/<stage>; a short run (training.py --iters N, a smoke test) goes to runs/<stage>_iters<N>, apart from the
    real one."""
    return os.path.join(runs_dir(paths), stage + (f'_iters{iters}' if iters else ''))


def done_file(paths, stage, iters=0):
    return os.path.join(run_dir(paths, stage, iters), 'done.json')


def inference_dir(paths, checkpoint, test_set):
    return os.path.join(root(paths), 'inference', checkpoint, test_set)


def prepared(paths):
    p = os.path.join(dataset_dir(paths), 'prepare.json')
    if not os.path.exists(p):
        return False
    with open(p) as f:
        return bool(json.load(f).get('complete'))


# ----------------------------------------------------------------------------------------------- the authors' code
def vendor_module(kind, stage):
    """vendor/verse2020/<kind>/main_<stage>.py (kind 'training' or 'inference') as a module; the framework
    (vendor/MedicalDataAugmentationTool) and vendor/verse2020 go on sys.path, as the authors' PYTHONPATH."""
    for d in ('MedicalDataAugmentationTool', 'verse2020'):
        p = os.path.join(VENDOR, d)
        if p not in sys.path:
            sys.path.insert(0, p)
    name = f'payer_{kind}_{stage}'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(VENDOR, 'verse2020', kind, f'main_{stage}.py'))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def use_air_padding(mod):
    """The vendored Dataset resamples with -1024 HU outside the image (air in the authors' unclipped CT); the
    prepared scans are clipped at PAD_HU, so their Dataset gets PAD_HU instead (no artificial edge where the scan
    ends). Replaces the Dataset class the stage module `mod` uses."""
    base = mod.Dataset
    if getattr(base, 'air_padding', False):
        return

    class Dataset(base):
        air_padding = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.image_default_pixel_value = PAD_HU

    mod.Dataset = Dataset


class _NumpyUnpickler(pickle.Unpickler):
    """The authors' pickles hold sets, dicts, lists and numpy float32 values: nothing else is loaded."""
    ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype'),
               ('numpy.core.multiarray', 'scalar')}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f'{module}.{name} is not allowed in this pickle')
        return super().find_class(module, name)


def authors_pickle(name):
    """vendor/verse2020/pickle/<name>.pickle: possible_successors (26 sets of landmark indices) or units_distances
    ((offsets_mean, distances_mean, distances_std), 26 dicts each)."""
    with open(os.path.join(VENDOR, 'verse2020', 'pickle', name + '.pickle'), 'rb') as f:
        return _NumpyUnpickler(f).load()


# ----------------------------------------------------------------------------------------------- images
def rai_image(arr_ipl, dtype):
    """(I, P, L) array -> SimpleITK image in the RAI orientation of the authors' preprocess.py (identity direction,
    origin 0, 0.7 mm): the array flipped along I is the (z, y, x) array, z inferior -> superior."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr_ipl[::-1], dtype=dtype))
    img.SetSpacing((C.SRC_SPACING,) * 3)
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return img


def from_rai(img):
    """Inverse of rai_image: SimpleITK image on that grid -> (I, P, L) array."""
    return np.ascontiguousarray(sitk.GetArrayFromImage(img)[::-1])


def preprocess_ct(ct_ipl):
    """The authors' preprocess.py on a prepared CT: Gaussian smoothing (sigma 0.75 mm, int16 in and out), clamp to
    [-1024, 8192]."""
    img = rai_image(np.clip(np.rint(ct_ipl), -32768, 32767), np.int16)
    img = sitk.Cast(sitk.SmoothingRecursiveGaussian(img, SIGMA), sitk.sitkInt16)
    return sitk.Clamp(img, sitk.sitkInt16, *CLAMP)


def write_image(img, path):
    """Compressed .nii.gz, tmp file + rename."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-7] + f'.tmp{os.getpid()}.nii.gz'
    sitk.WriteImage(img, tmp, True)
    os.replace(tmp, path)


def centroids_rai(gt_ipl):
    """{VerSe number: [x, y, z] mm in the image of rai_image} = centre of mass of every label."""
    labels = [int(v) for v in np.unique(gt_ipl) if v]
    com = ndimage.center_of_mass(gt_ipl > 0, gt_ipl, labels)
    n0 = gt_ipl.shape[0]
    return {v: [float(c[2]) * C.SRC_SPACING, float(c[1]) * C.SRC_SPACING, float(n0 - 1 - c[0]) * C.SRC_SPACING]
            for v, c in zip(labels, com)}


def prepare_scan(job):
    """One scan -> the authors' input format. Train / val (test_set None): image + _seg + landmarks/<scan>.json (the
    done marker, written last); a test set: the image only (images_<set>/)."""
    scan, dataset, test_set, paths = job
    if test_set is None:
        out = os.path.join(train_images_dir(paths), scan + '.nii.gz')
        seg = out[:-7] + '_seg.nii.gz'
        lm = landmark_file(paths, scan)
        if os.path.exists(lm):
            return f'{scan}: done before'
        gt = C.load_gt(dataset, scan, paths)
        bad = sorted(set(int(v) for v in np.unique(gt) if v) - set(LANDMARK_LABELS))
        if bad:
            raise ValueError(f'{scan}: labels {bad} are not landmarks of the code (VerSe 1-25, 28)')
        _, ct = C.load_ct(dataset, scan, paths)
        if ct.shape != gt.shape:
            raise ValueError(f'{scan}: CT {ct.shape} vs ground truth {gt.shape}')
        write_image(preprocess_ct(ct), out)
        del ct
        write_image(rai_image(gt, np.uint8), seg)
        cents = centroids_rai(gt)
        os.makedirs(os.path.dirname(lm), exist_ok=True)
        with open(lm + '.tmp', 'w') as f:
            json.dump(dict(scan=scan, shape=list(gt.shape), centroids={str(k): v for k, v in cents.items()}), f)
        os.replace(lm + '.tmp', lm)
        return f'{scan}: {len(cents)} landmarks'
    out = os.path.join(test_images_dir(paths, test_set), scan + '.nii.gz')
    if os.path.exists(out):
        return f'{test_set} {scan}: done before'
    _, ct = C.load_ct(dataset, scan, paths)
    write_image(preprocess_ct(ct), out)
    return f'{test_set} {scan}: {ct.shape}'


# ----------------------------------------------------------------------------------------------- setup files
def load_landmarks(paths, scans):
    out = {}
    for s in scans:
        with open(landmark_file(paths, s)) as f:
            out[s] = {int(k): np.array(v, np.float64) for k, v in json.load(f)['centroids'].items()}
    return out


def unit_distances(train_lms):
    """The landmark graph statistics of the vertebrae localization post-processing (units_distances.pickle):
    for every allowed transition i -> j (possible_successors) the mean direction (unit vector of landmark i minus
    landmark j, RAI mm), the mean and the std of the distance, from the TRAIN ground truth. As in the authors'
    pickle, C6 -> T1, T11 -> L1 and T13 -> L1 (a vertebra not there) use the statistics of the regular step into the
    same vertebra (C7 -> T1, T12 -> L1); a transition with fewer than MIN_PAIRS train pairs keeps the authors'
    values. -> ((offsets_mean, distances_mean, distances_std), info rows)."""
    succ = authors_pickle('possible_successors')
    a_off, a_mean, a_std = authors_pickle('units_distances')
    copy = {(5, 7): (6, 7), (17, 19): (18, 19), (25, 19): (18, 19)}
    off = [dict() for _ in range(N_LANDMARKS)]
    dmean = [dict() for _ in range(N_LANDMARKS)]
    dstd = [dict() for _ in range(N_LANDMARKS)]
    rows = []
    for i in range(N_LANDMARKS):
        for j in sorted(succ[i]):
            si, sj = copy.get((i, j), (i, j))
            li, lj = LANDMARK_LABELS[si], LANDMARK_LABELS[sj]
            v = np.array([c[li] - c[lj] for c in train_lms.values() if li in c and lj in c]).reshape(-1, 3)
            if len(v) >= MIN_PAIRS:
                m = v.mean(0)
                off[i][j] = (m / np.linalg.norm(m)).astype(np.float32)
                d = np.linalg.norm(v, axis=1)
                dmean[i][j], dstd[i][j] = np.float32(d.mean()), np.float32(d.std())
                source = 'train' if (si, sj) == (i, j) else f'train {C.VERSE_NAME[li]}->{C.VERSE_NAME[lj]}'
            else:
                off[i][j], dmean[i][j], dstd[i][j] = a_off[i][j], a_mean[i][j], a_std[i][j]
                source = 'authors'
            rows.append(dict(transition=f'{C.VERSE_NAME[LANDMARK_LABELS[i]]}->{C.VERSE_NAME[LANDMARK_LABELS[j]]}',
                             pairs=len(v), source=source, mean_mm=round(float(dmean[i][j]), 2),
                             std_mm=round(float(dstd[i][j]), 2),
                             authors_mean_mm=round(float(a_mean[i][j]), 2), authors_std_mm=round(float(a_std[i][j]), 2),
                             direction=[round(float(x), 3) for x in off[i][j]]))
    return (off, dmean, dstd), rows


def write_setup(paths):
    """setup/: landmarks.csv, valid_landmarks.csv, cv/0/{train,val}.txt (split.csv's train / val), the two pickles of
    the landmark graph (possible_successors: the authors'; units_distances: unit_distances()) + units_distances.json."""
    train, val = C.scans('train'), C.scans('val')
    lms = load_landmarks(paths, train + val)
    d = setup_dir(paths)
    os.makedirs(os.path.join(d, 'cv', str(CV)), exist_ok=True)
    with open(os.path.join(d, 'landmarks.csv'), 'w') as f:
        for s in sorted(lms):
            row = [s]
            for v in LANDMARK_LABELS:
                row += [repr(float(x)) for x in lms[s][v]] if v in lms[s] else ['nan'] * 3
            f.write(','.join(row) + '\n')
    with open(os.path.join(d, 'valid_landmarks.csv'), 'w') as f:
        for s in sorted(lms):
            f.write(','.join([s] + [str(LABEL_TO_INDEX[v]) for v in sorted(lms[s], key=LABEL_TO_INDEX.get)]) + '\n')
    for name, ids in (('train', train), ('val', val)):
        with open(os.path.join(d, 'cv', str(CV), name + '.txt'), 'w') as f:
            f.write('\n'.join(ids) + '\n')
    stats, rows = unit_distances({s: lms[s] for s in train})
    with open(os.path.join(d, 'possible_successors.pickle'), 'wb') as f:
        pickle.dump(authors_pickle('possible_successors'), f)
    with open(os.path.join(d, 'units_distances.pickle'), 'wb') as f:
        pickle.dump(stats, f)
    with open(os.path.join(d, 'units_distances.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    return dict(train=len(train), val=len(val), landmarks_train=sum(len(lms[s]) for s in train),
                landmarks_val=sum(len(lms[s]) for s in val),
                transitions_from_train=sum(r['source'] != 'authors' for r in rows),
                transitions_authors=[r['transition'] for r in rows if r['source'] == 'authors'])
