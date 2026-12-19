"""SLoRD data: the 1 mm volumes and vertebra geometry of the train / val scans (prepare.py), the 3-vertebra patches
of training (paper Sec. IV-A), and the Gaussian positional prompts (Eq. 7-8).

Prepared files (<out>/slord/prepared/):
  scans/<scan>_ct.npy     int16 HU, 1 mm, the ground-truth bounding box + MARGIN_MM (I, P, L)
  scans/<scan>_gt.npy     uint8 VerSe numbers, same grid
  scans/<scan>_geom.npz   per vertebra (>= MIN_VOX_1MM voxels): label, com, ext, cs (spherical centroid), rho,
                          bnd (outer boundary points), all in that grid's voxel coordinates (= mm); lo = the grid's
                          first voxel in the 0.7 mm scan (native index = lo + j * 1.0 / 0.7)
  basis.npz               U(k), singular values, coefficient mean / std, mean extents of the train vertebrae
"""
import os
import time

import numpy as np
import torch
from scipy import ndimage

from common import config as C
from common import evaluate as E
from slord import geometry as G

SPACING = 1.0                       # mm, SLoRD's grid (paper: 0.8262 x 0.8262 x 1 mm for VerSe 2020; README)
PATCH = (128, 128, 112)             # (I, P, L) voxels = mm; 3 vertebrae + context, divisible by 16
MARGIN_MM = 75.0                    # context kept around the ground truth: half a patch + the [-5, 5] shift
MIN_VOX_1MM = 500                   # 0.5 ml
N_BOUNDARY = 4000                   # boundary points per vertebra (the code's 4000)
SHIFT = 5                           # random patch translation, voxels per axis (paper: [-5, 5], 3 repeats)
REPEATS = 3
HU_SCALE = 1000.0                   # network input = HU / 1000 (the prepared CT is clipped to [-200, 1800] HU)
PAD_HU = -200
ANAT = {v: i for i, v in enumerate(E.ORDER)}


def root(paths):
    return os.path.join(paths['out'], 'slord')


def prep_dir(paths):
    return os.path.join(root(paths), 'prepared')


def scan_files(paths, scan):
    d = os.path.join(prep_dir(paths), 'scans')
    return {k: os.path.join(d, f'{scan}_{k}.npy' if k != 'geom' else f'{scan}_geom.npz') for k in ('ct', 'gt', 'geom')}


# ----------------------------------------------------------------------------------------------- resampling
def to_grid(arr, order, cval, lo=(0, 0, 0), hi=None):
    """arr[lo:hi] (0.7 mm) -> the 1 mm grid whose voxel j sits at native index lo + j * SPACING / 0.7 (the same first
    voxel centre). order 0 = labels, 1 = CT."""
    f = SPACING / C.SRC_SPACING
    hi = arr.shape if hi is None else hi
    shape = tuple(int(np.floor((h - l - 1) / f)) + 1 for l, h in zip(lo, hi))
    sub = arr[tuple(slice(l, h) for l, h in zip(lo, hi))]
    out_dtype = np.float32 if order else sub.dtype
    return ndimage.affine_transform(sub, np.full(3, f), output_shape=shape, order=order, mode='constant',
                                    cval=cval, prefilter=False, output=out_dtype)


def margin_box(mask, margin_mm, shape):
    """Bounding box (lo, hi) of mask, widened by margin_mm, clipped to shape (native voxels)."""
    sl = ndimage.find_objects(mask.astype(np.uint8))[0]
    m = int(np.ceil(margin_mm / C.SRC_SPACING))
    return (np.array([max(0, s.start - m) for s in sl]), np.array([min(n, s.stop + m) for s, n in zip(sl, shape)]))


# ----------------------------------------------------------------------------------------------- prepare (worker)
def prepare_scan(job):
    """One train / val scan -> scans/<scan>_{ct,gt}.npy + _geom.npz (geom written last = done marker)."""
    scan, paths = job
    t0 = time.time()
    f = scan_files(paths, scan)
    img, ct = C.load_ct('verse', scan, paths)
    gt = C.load_gt('verse', scan, paths)
    lo, hi = margin_box(gt > 0, MARGIN_MM, gt.shape)
    ct1 = np.clip(np.rint(to_grid(ct, 1, PAD_HU, lo, hi)), -1024, 3071).astype(np.int16)
    del ct
    gt1 = to_grid(gt.astype(np.uint8), 0, 0, lo, hi)
    del gt
    rows = {k: [] for k in ('label', 'com', 'ext', 'cs', 'rho', 'bnd')}
    boxes = ndimage.find_objects(gt1)
    for v in sorted((int(v) for v in np.unique(gt1) if v), key=lambda v: ANAT.get(v, 99)):
        box = boxes[v - 1]
        if box is None or np.count_nonzero(gt1[box] == v) < MIN_VOX_1MM:
            continue
        g = G.vertebra_geometry(gt1, v, box, seed=v, n_points=N_BOUNDARY)
        rows['label'].append(v)
        for k in ('com', 'ext', 'cs', 'rho', 'bnd'):
            rows[k].append(g[k])
    os.makedirs(os.path.dirname(f['ct']), exist_ok=True)
    for k, a in (('ct', ct1), ('gt', gt1)):
        tmp = f[k][:-4] + '.tmp.npy'
        np.save(tmp, a)
        os.replace(tmp, f[k])
    geom = {k: np.asarray(v) for k, v in rows.items()}
    geom['bnd'] = geom['bnd'].astype(np.float32) if len(rows['bnd']) else np.zeros((0, N_BOUNDARY, 3), np.float32)
    tmp = f['geom'][:-4] + '.tmp.npz'
    np.savez(tmp, lo=lo, native_shape=np.array(img.shape), **geom)
    os.replace(tmp, f['geom'])
    return f'{scan}: {len(rows["label"])} vertebrae, grid {ct1.shape}, {time.time() - t0:.0f} s'


def scan_done(paths, scan):
    f = scan_files(paths, scan)
    return all(os.path.exists(p) for p in f.values())


def load_geom(paths, scan):
    with np.load(scan_files(paths, scan)['geom']) as z:
        return {k: z[k] for k in z.files}


def load_basis(paths):
    with np.load(os.path.join(prep_dir(paths), 'basis.npz')) as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------------------- prompts
def gaussian_prompt(shape, mu, sigma):
    """Eq. 7: G(mu; sigma) = G(mu_z; sigma_z) G(mu_y; sigma_y) G(mu_x; sigma_x), peak 1 (separable)."""
    g = [np.exp(-0.5 * ((np.arange(n, dtype=np.float32) - m) / max(s, 1e-3)) ** 2)
         for n, m, s in zip(shape, mu, sigma)]
    return g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :]


def prompt_sigma(ext, mean_ext):
    """Eq. 8: sigma = max(m, m_bar) / 4 (per axis; m = the instance's extents, m_bar = the train mean, voxels)."""
    return np.maximum(np.asarray(ext, np.float32), mean_ext) / 4.0


def crop(arr, start, size, cval):
    """arr[start:start + size] with cval outside the array."""
    out = np.full(size, cval, arr.dtype)
    src = tuple(slice(max(0, s), min(n, s + k)) for s, k, n in zip(start, size, arr.shape))
    dst = tuple(slice(a.start - s, a.stop - s) for a, s in zip(src, start))
    if all(a.stop > a.start for a in src):
        out[dst] = arr[src]
    return out


# ----------------------------------------------------------------------------------------------- training data
def triplets(geom):
    """Consecutive vertebrae (anatomical order) of a scan -> [(i_top, i_mid, i_bottom)] row indices."""
    n = len(geom['label'])
    return [(i - 1, i, i + 1) for i in range(1, n - 1)]


class TripletPatches(torch.utils.data.Dataset):
    """Patches of 3 sequential vertebrae centred at the middle vertebra's spherical centroid + a random translation
    in [-SHIFT, SHIFT] per axis (REPEATS per triplet and epoch); deterministic translations for validation.

    Prompts: the paper builds them from the coarse predictions of several stage-1 checkpoints (to simulate
    imprecise boundaries); here from the ground truth with noise instead (README): mu = centre of mass + N(0, 2)
    voxels (clipped to +-5), extents x U(0.9, 1.1); validation without noise.
    Item: x (4, *PATCH) float32 = CT / 1000 + 3 prompts (top, middle, bottom), mask (*PATCH) int64 = union of the 3
    vertebrae, centers (3, 3) = spherical centroids in patch voxels (vertebra, axis), bnd (3, N_BOUNDARY, 3) = their
    outer boundary points in patch voxels."""

    def __init__(self, paths, scans, basis, train=True, seed=0):
        self.paths, self.train, self.seed = paths, train, seed
        self.mean_ext = basis['mean_ext'].astype(np.float32)
        self.geoms, self.items = {}, []
        for s in scans:
            g = load_geom(self.paths, s)
            self.geoms[s] = g
            self.items += [(s, t) for t in triplets(g)]
        self.repeats = REPEATS if train else 1
        self.epoch = 0
        self._vol = {}

    def __len__(self):
        return len(self.items) * self.repeats

    def set_epoch(self, epoch):
        self.epoch = epoch

    def volumes(self, scan):
        if scan not in self._vol:              # memory-mapped: only the patch is read
            f = scan_files(self.paths, scan)
            self._vol[scan] = (np.load(f['ct'], mmap_mode='r'), np.load(f['gt'], mmap_mode='r'))
        return self._vol[scan]

    def __getitem__(self, idx):
        scan, (a, b, c) = self.items[idx % len(self.items)]
        g = self.geoms[scan]
        rng = np.random.default_rng((self.seed, idx, self.epoch) if self.train else (self.seed, idx))
        shift = rng.integers(-SHIFT, SHIFT + 1, 3)
        start = np.rint(g['cs'][b]).astype(int) - np.array(PATCH) // 2 + shift
        ct, gt = self.volumes(scan)
        img = crop(ct, start, PATCH, np.int16(PAD_HU)).astype(np.float32) / HU_SCALE
        lab = crop(gt, start, PATCH, np.uint8(0))
        labels = g['label'][[a, b, c]]
        mask = np.isin(lab, labels).astype(np.int64)
        if self.train:
            if rng.random() < 0.5:
                img = img + rng.uniform(-0.1, 0.1)
            if rng.random() < 0.5:
                img = img * rng.uniform(0.9, 1.1)
        chans = [img]
        for i in (a, b, c):
            mu = g['com'][i] - start
            ext = g['ext'][i]
            if self.train:
                mu = mu + np.clip(rng.normal(0, 2.0, 3), -SHIFT, SHIFT)
                ext = ext * rng.uniform(0.9, 1.1, 3)
            chans.append(gaussian_prompt(PATCH, mu, prompt_sigma(ext, self.mean_ext)))
        x = np.stack(chans).astype(np.float32)
        centers = (g['cs'][[a, b, c]] - start).astype(np.float32)
        bnd = (g['bnd'][[a, b, c]] - start).astype(np.float32)
        return dict(x=torch.from_numpy(x), mask=torch.from_numpy(mask), centers=torch.from_numpy(centers),
                    bnd=torch.from_numpy(bnd))
