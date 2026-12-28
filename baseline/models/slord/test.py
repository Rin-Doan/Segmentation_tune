"""SLoRD inference (paper Sec. III-D, Fig. 5) on top of a coarse model's level maps (default: the MedNeXt L k3
baseline, as the paper's stage 1), then the scores (common/evaluate.py) of the test sets.

Per scan:
  1. coarse instances = the vertebra labels (C1 .. L6, T13) of the coarse level map with >= 0.5 ml, in anatomical
     order; prompt of each = centre of mass + extents of its largest connected component (Eq. 7-8,
     sigma = max(m, m_bar) / 4)
  2. a window (PATCH, 1 mm) at the centre of mass of every instance that has a neighbour on both sides: CT + the
     prompts of the 3 vertebrae -> 3 refined spherical centroids + 3 coefficient vectors -> 3 contours
     (rho = U(k) c); each vertebra takes the contour of the window it is the middle of, the first and last vertebra
     those of the first / last window's top / bottom outputs; with fewer than 3 instances the coarse map is kept
  3. filled volume of every contour on the 0.7 mm grid (slord/geometry.py fill); a voxel inside several takes the
     one it is deepest in (smallest r / rho)
  4. binarised attention (Eq. 12-13): refined = 1(coarse > 0) * SLoRD labels (coarse foreground outside every
     contour -> 0); labels = the coarse instance's.
Level maps: <out>/predictions/slord/<checkpoint>/<set>/ (resumes; exit 75 when --hours run out); the coarse maps of
the set must be there first (mednext/test.sh).
  uv run test.py -c                                   # VerSe test + RSNA, checkpoint_final
  uv run test.py -c --coarse totalsegmentator_zs      # SLoRD on another model's level maps (own output folder)
"""
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import config as C                    # noqa: E402
from common import evaluate as E                  # noqa: E402
from common import nnunet_predict as P            # noqa: E402
from slord import data as D                       # noqa: E402
from slord import geometry as G                   # noqa: E402
from slord.network import SLoRD, n_params         # noqa: E402
from slord.training import run_dir                # noqa: E402

TITLE = 'SLoRD (MedNeXt L coarse)'
WINDOW_BATCH = 4


class Refiner:
    def __init__(self, paths, checkpoint, device):
        path = os.path.join(run_dir(paths), f'checkpoint_{checkpoint}.pth')
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.basis = D.load_basis(paths)
        self.k = int(ck['k'])
        self.net = SLoRD(4, self.k)
        self.net.load_state_dict(ck['model'])
        self.device = torch.device(device)
        self.net.to(self.device).eval()
        self.epoch, self.path = ck['epoch'], path
        self.mean_ext = self.basis['mean_ext'].astype(np.float32)

    def info(self):
        return dict(checkpoint=self.path, epoch=self.epoch, parameters=n_params(self.net), rank_k=self.k,
                    patch=list(D.PATCH), spacing_mm=D.SPACING)

    @torch.no_grad()
    def run_windows(self, xs):
        cs, ks = [], []
        for i in range(0, len(xs), WINDOW_BATCH):
            x = torch.from_numpy(np.stack(xs[i:i + WINDOW_BATCH])).to(self.device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.device.type == 'cuda'):
                _, c, k = self.net(x)
            cs.append(c.float().transpose(1, 2).cpu().numpy())        # (b, vertebra, axis), normalised
            ks.append(k.float().transpose(1, 2).cpu().numpy())        # (b, vertebra, k)
        return np.concatenate(cs), np.concatenate(ks)

    def refine(self, ct, coarse):
        """ct (HU) and coarse (uint8 VerSe levels) on the 0.7 mm grid -> (refined level map, note)."""
        inst = instances(coarse)
        if inst is None:
            return coarse, 'fewer than 3 coarse vertebrae: kept'
        labels, lo, hi, com, ext = inst
        ct1 = D.to_grid(ct, 1, D.PAD_HU, lo, hi) / D.HU_SCALE
        starts, xs = windows(ct1, com, ext, self.mean_ext)
        cn, kn = self.run_windows(xs)
        shapes = [(lo + c1 * (D.SPACING / C.SRC_SPACING), G.rho_from_coef(k, self.basis))
                  for c1, k in contours(cn, kn, starts)]
        return paint(shapes, labels, coarse), f'{len(labels)} vertebrae, {len(xs)} windows'


# ----------------------------------------------------------------------------------------------- steps
def instances(coarse):
    """Coarse vertebrae (>= 0.5 ml, anatomical order) -> (labels, lo, hi, centres of mass (1 mm grid), extents (mm))
    of their largest connected components; lo / hi = the 1 mm grid's box on the 0.7 mm grid (data.to_grid); None
    when there are fewer than 3."""
    counts = np.bincount(coarse.ravel(), minlength=256)
    labels = sorted((int(v) for v in C.CLASS_TO_VERSE[1:] if counts[v] >= E.MIN_VOX), key=lambda v: D.ANAT[v])
    if len(labels) < 3:
        return None
    f = D.SPACING / C.SRC_SPACING
    lo, hi = D.margin_box(coarse > 0, D.MARGIN_MM, coarse.shape)
    boxes = ndimage.find_objects(coarse)
    com, ext = [], []
    for v in labels:
        sl = boxes[v - 1]
        cc, n = ndimage.label(coarse[sl] == v)
        if n > 1:
            cc = cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        off = np.array([s.start for s in sl])
        com.append((np.array(ndimage.center_of_mass(cc > 0)) + off - lo) / f)
        b = ndimage.find_objects((cc > 0).astype(np.uint8))[0]
        ext.append(np.array([s.stop - s.start for s in b]) * C.SRC_SPACING)
    return labels, lo, hi, com, ext


def windows(ct1, com, ext, mean_ext):
    """One network input per vertebra with a neighbour on both sides: (starts (1 mm grid), inputs (4, *PATCH))."""
    starts, xs = [], []
    for i in range(1, len(com) - 1):
        start = np.rint(com[i]).astype(int) - np.array(D.PATCH) // 2
        img = D.crop(ct1, start, D.PATCH, np.float32(D.PAD_HU / D.HU_SCALE))
        chans = [img] + [D.gaussian_prompt(D.PATCH, com[j] - start, D.prompt_sigma(ext[j], mean_ext))
                         for j in (i - 1, i, i + 1)]
        starts.append(start)
        xs.append(np.stack(chans).astype(np.float32))
    return starts, xs


def contours(cn, kn, starts):
    """Window outputs (normalised centroids (W, 3, 3), coefficients (W, 3, k)) -> per vertebra (centroid on the 1 mm
    grid, coefficients): each vertebra from the window it is the middle of, the first / last vertebra from the top /
    bottom output of the first / last window."""
    half = np.array(D.PATCH, np.float32) / 2
    use = [(0, 0)] + [(w, 1) for w in range(len(starts))] + [(len(starts) - 1, 2)]
    return [((cn[w, pos] + 1) * half + starts[w], kn[w, pos]) for w, pos in use]


def paint(shapes, labels, coarse):
    """Filled contours [(centre on the 0.7 mm grid, rho (mm))] -> level map: a voxel inside several takes the one it
    is deepest in (smallest r / rho); then Eq. 12-13: refined = 1(coarse > 0) * SLoRD labels."""
    out = np.zeros_like(coarse)
    depth = np.full(coarse.shape, np.inf, np.float32)
    for (c, rho), v in zip(shapes, labels):
        r = G.fill(c, rho, coarse.shape, C.SRC_SPACING)
        if r is None:
            continue
        sl, inside, nr = r
        take = inside & (nr < depth[sl])
        out[sl][take] = v
        depth[sl][take] = nr[take]
    out[coarse == 0] = 0
    return out


def extra_args(p):
    p.add_argument('--coarse', default='mednext_l_k3', help='baseline whose level maps are refined (default '
                                                            'mednext_l_k3, the paper\'s stage 1)')
    p.add_argument('--coarse-checkpoint', default='final', help='its checkpoint folder (default final)')


def main(argv=None):
    args = P.parse_test_args(TITLE, argv, checkpoints=('final', 'best'), extra=extra_args)
    C.check_split()
    paths = C.paths_of(args)
    deadline = C.Deadline(args.hours)
    name = 'slord' if args.coarse == 'mednext_l_k3' else f'slord_on_{args.coarse}'
    title = TITLE if args.coarse == 'mednext_l_k3' else f'SLoRD ({args.coarse} coarse)'
    for test_set in args.sets:
        dataset, scans = C.set_scans(test_set, paths)
        scans = scans[:args.limit] if args.limit else scans
        cdir = P.predictions_dir(paths, args.coarse, args.coarse_checkpoint, test_set)
        miss = [s for s in scans if C.find_volume(cdir, s) is None]
        if miss:
            # MedNeXt may still be training or testing. Exit 75 so run.sh / test.sh queue the next job
            # instead of ending the chain (exit 2).
            print(f'{len(miss)} of {len(scans)} coarse level maps missing in {cdir} (e.g. {miss[0]}): '
                  f'waiting for the {args.coarse} test; exit {C.EXIT_RESUBMIT}', flush=True)
            return C.EXIT_RESUBMIT
    try:
        refiner = Refiner(paths, args.checkpoint, args.device)
    except FileNotFoundError as e:
        print(f'no checkpoint: {e}', flush=True)
        return C.EXIT_STOP
    print(f'{title}: {refiner.info()}', flush=True)

    def predict(test_set, dataset, scan, ct):
        cdir = P.predictions_dir(paths, args.coarse, args.coarse_checkpoint, test_set)
        coarse = np.asarray(nib.load(C.find_volume(cdir, scan)).dataobj).astype(np.uint8)
        if coarse.shape != ct.shape:
            raise ValueError(f'{scan}: coarse map {coarse.shape} vs CT {ct.shape}')
        t0 = time.time()
        levels, note = refiner.refine(ct, coarse)
        print(f'    {scan}: {note} ({time.time() - t0:.1f} s)', flush=True)
        return levels

    return P.run_sets(name, title, refiner, args, paths, deadline, args.checkpoint, predict=predict)


if __name__ == '__main__':
    sys.exit(main())
