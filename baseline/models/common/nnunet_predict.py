"""Prediction of the nnU-Net baselines (trained models and zero-shot TotalSegmentator) on the test sets, within a
bounded memory: the largest VerSe test scans have 1.4 G voxels at 0.7 mm, where nnU-Net's own export (all class
probabilities of the whole scan, resampled to 0.7 mm in float32) would need > 100 GB.

Per scan: the prepared CT (I, P, L), flipped into the RAS order of the raw dataset (common/nnunet_setup.py) ->
nnU-Net's preprocessing (DefaultPreprocessor.run_case_npy: crop, normalisation, resampling to the plans' spacing) ->
nnU-Net's sliding window (nnUNetPredictor.predict_sliding_window_return_logits: tile step 0.5, Gaussian weighting,
mirroring TTA when the model was trained with mirroring) on overlapping slabs along the first axis (a margin of half
a patch on each side; one slab when the logits fit in --slab-gb) -> trilinear interpolation of the logits to the
0.7 mm grid as nnU-Net's export does it (convert_predicted_logits_to_segmentation_with_correct_shape: order-1
resampling of the logits, align_corners False mapping, edge clamping; softmax does not change the most likely
class), only around the predicted bone (where all 8 neighbours say background, the interpolation does too) -> most
likely class -> VerSe numbers -> level map (uint8, the CT's header, layout (I, P, L)).

Output: <out>/predictions/<model>/<checkpoint>/<set>/<scan>.nii.gz, then common/evaluate.py scores the set.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from . import config as C
from . import nnunet_setup as S


# ----------------------------------------------------------------------------------------------- model
class Model:
    """A trained nnU-Net model folder (plans.json, dataset.json, fold_0/checkpoint_*.pth) ready for in-memory
    prediction; lut maps its classes to VerSe numbers."""

    def __init__(self, folder, checkpoint, trainer_cls, lut, device, tta=True, step=0.5):
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        self.folder = folder
        self.ckpt_path = os.path.join(folder, 'fold_0', f'checkpoint_{checkpoint}.pth')
        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(self.ckpt_path)
        self.dataset_json = json.load(open(os.path.join(folder, 'dataset.json')))
        self.pm = PlansManager(json.load(open(os.path.join(folder, 'plans.json'))))
        ck = torch.load(self.ckpt_path, map_location='cpu', weights_only=False)
        self.cm = self.pm.get_configuration(ck['init_args']['configuration'])
        self.epoch = ck.get('current_epoch')
        self.trainer_name = ck['trainer_name']
        mirror = ck.get('inference_allowed_mirroring_axes')
        n_in = determine_num_input_channels(self.pm, self.cm, self.dataset_json)
        n_out = self.pm.get_label_manager(self.dataset_json).num_segmentation_heads
        net = trainer_cls.build_network_architecture(self.pm, self.cm, n_in, n_out, enable_deep_supervision=False)
        net.load_state_dict(ck['network_weights'])
        self.device = torch.device(device)
        self.pred = nnUNetPredictor(tile_step_size=step, use_gaussian=True, use_mirroring=tta and mirror is not None,
                                    perform_everything_on_device=self.device.type == 'cuda', device=self.device,
                                    verbose=False, allow_tqdm=False)
        self.pred.manual_initialization(net, self.pm, self.cm, [ck['network_weights']], self.dataset_json,
                                        self.trainer_name, mirror)
        self.pred.network = net.to(self.device).eval()
        self.tta = self.pred.use_mirroring
        self.lut = np.asarray(lut, np.uint8)
        self.n_classes = n_out
        if len(self.lut) != n_out:
            raise ValueError(f'{n_out} classes but a label map of {len(self.lut)}')

    def info(self):
        return dict(folder=self.folder, checkpoint=self.ckpt_path, epoch=self.epoch, trainer=self.trainer_name,
                    spacing=list(self.cm.spacing), patch=list(self.cm.patch_size), tta=self.tta,
                    step=self.pred.tile_step_size)


def load_trained(model, checkpoint, device, tta=True):
    from .nnunet_train import trainer_class
    return Model(S.results_dir(model), checkpoint, trainer_class(S.MODELS[model]['trainer']), C.CLASS_TO_VERSE,
                 device, tta)


def load_totalsegmentator(paths, device):
    """TotalSegmentator's vertebrae model (Dataset292) as TotalSegmentator runs it: 1.5 mm, no mirroring."""
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    return Model(paths['ts'], 'final', nnUNetTrainer, C.TS_TO_VERSE, device, tta=False)


# ----------------------------------------------------------------------------------------------- prediction
def _src(n_out, n_in, lo, hi, dev):
    """Source coordinates (nnU-Net / skimage / align_corners=False mapping, clamped) of output indices lo..hi-1."""
    i = torch.arange(lo, hi, dtype=torch.float64, device=dev)
    return ((i + 0.5) * (n_in / n_out) - 0.5).clamp(0, n_in - 1)


def _lerp_axis(p, s, axis, base):
    """Linear interpolation of p along axis at source coordinates s (absolute; p starts at index base)."""
    s = s - base
    i0 = s.floor().long().clamp(0, p.shape[axis] - 1)
    i1 = (i0 + 1).clamp(max=p.shape[axis] - 1)
    w = (s - i0).float()
    shape = [1] * p.ndim
    shape[axis] = -1
    w = w.view(shape)
    return p.index_select(axis, i0) * (1 - w) + p.index_select(axis, i1) * w


MIN_CORE = 64           # rows of a slab that are kept (the slab itself = core + a margin of half a patch on each side)


def _argmax_rows(logits, chunk_voxels=2 ** 25):
    """logits (C, z, y, x) -> class of the most likely channel (uint8, (z, y, x)), a few rows at a time:
    logits.argmax(0) would allocate an int64 copy of the whole slab (3.8 GB and more on the largest scans)."""
    out = torch.empty(logits.shape[1:], dtype=torch.uint8, device=logits.device)
    step = max(1, chunk_voxels // max(1, logits.shape[2] * logits.shape[3]))
    for r in range(0, logits.shape[1], step):
        out[r:r + step] = logits[:, r:r + step].argmax(0).to(torch.uint8)
    return out


@torch.inference_mode()
def predict_labels(model, ct_ipl, slab_gb=4.0, chunk_voxels=2 ** 24):
    """CT (I, P, L) at 0.7 mm -> class labels (uint8, model classes) on the same grid."""
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    pm, cm, dev = model.pm, model.cm, model.device
    data = C.flip3(ct_ipl)[None]                                     # (1, z, y, x): RAS order
    props = {'spacing': [C.SRC_SPACING] * 3}
    data, _, props = DefaultPreprocessor(verbose=False).run_case_npy(data, None, props, pm, cm, model.dataset_json)
    data = torch.from_numpy(np.ascontiguousarray(data, np.float32))
    net_shape = tuple(data.shape[1:])
    nat_shape = tuple(int(v) for v in props['shape_after_cropping_and_before_resampling'])
    same = net_shape == nat_shape
    out = np.zeros(nat_shape, np.uint8)
    C_ = model.n_classes
    patch = list(cm.patch_size)
    margin = patch[0] // 2
    per_row = C_ * net_shape[1] * net_shape[2] * 2                   # fp16 logits of one slice
    # Rows of one slab that fit slab_gb. The core never goes below MIN_CORE: the old minimum (one patch, 256 rows
    # + 2 x 128 margin) made 12.7 GB of fp16 logits on the largest scans, which together with nnU-Net's own
    # buffers filled a 32 GB GPU (CUDA OOM, or a very slow fallback to the CPU).
    core = max(MIN_CORE, int(slab_gb * 2 ** 30 // per_row) - 2 * margin)
    zs_nat = _src(nat_shape[0], net_shape[0], 0, nat_shape[0], torch.device('cpu')).numpy()
    for a in range(0, net_shape[0], core):
        b = min(net_shape[0], a + core)
        ea, eb = max(0, a - margin), min(net_shape[0], b + margin)
        logits = model.pred.predict_sliding_window_return_logits(data[:, ea:eb])    # (C, eb-ea, y, x) fp16
        logits = logits.to(dev) if dev.type == 'cuda' else logits
        if same:
            lab = _argmax_rows(logits[:, a - ea:b - ea])
            out[a:b] = lab.cpu().numpy()
            del logits, lab
            continue
        rows = np.nonzero((zs_nat >= a) & ((zs_nat < b) | (b == net_shape[0])))[0]
        if len(rows) == 0:
            continue
        A, B = int(rows[0]), int(rows[-1]) + 1
        zlo, zhi = int(np.floor(zs_nat[A])), min(net_shape[0] - 1, int(np.floor(zs_nat[B - 1])) + 1)
        sub = logits[:, zlo - ea:zhi - ea + 1]
        bone = _argmax_rows(sub) > 0
        if not bool(bone.any()):
            del logits, sub, bone
            continue
        lo_hi = []
        for ax in (1, 2):
            nz = torch.nonzero(bone.any(dim=tuple(d for d in range(3) if d != ax)))[:, 0]
            lo, hi = max(0, int(nz[0]) - 1), min(net_shape[ax] - 1, int(nz[-1]) + 1)
            src = _src(nat_shape[ax], net_shape[ax], 0, nat_shape[ax], torch.device('cpu')).numpy()
            idx = np.nonzero((src >= lo - 1e-9) & (src <= hi + 1e-9))[0]
            lo_hi.append((lo, hi, int(idx[0]), int(idx[-1]) + 1))
        (ylo, yhi, ja, jb), (xlo, xhi, ka, kb) = lo_hi
        prob = sub[:, :, ylo:yhi + 1, xlo:xhi + 1].float()     # (C, nz, ny, nx) logits, as nnU-Net's export
        del logits, sub, bone
        sy = _src(nat_shape[1], net_shape[1], ja, jb, prob.device)
        sx = _src(nat_shape[2], net_shape[2], ka, kb, prob.device)
        step = max(1, chunk_voxels // max(1, C_ * (jb - ja) * (kb - ka)))
        for r0 in range(A, B, step):
            r1 = min(B, r0 + step)
            sz = torch.as_tensor(zs_nat[r0:r1], device=prob.device)
            p = _lerp_axis(prob, sz, 1, zlo)
            p = _lerp_axis(p, sy, 2, ylo)
            p = _lerp_axis(p, sx, 3, xlo)
            out[r0:r1, ja:jb, ka:kb] = _argmax_rows(p).cpu().numpy()
            del p
        del prob
    full = np.zeros(tuple(int(v) for v in props['shape_before_cropping']), np.uint8)
    bbox = props['bbox_used_for_cropping']
    full[tuple(slice(int(lo), int(hi)) for lo, hi in bbox)] = out
    full = full.transpose(pm.transpose_backward)
    return C.flip3(full)


def predict_levels(model, ct_ipl, slab_gb=4.0):
    """CT (I, P, L) at 0.7 mm -> level map (uint8 VerSe numbers)."""
    return model.lut[predict_labels(model, ct_ipl, slab_gb)]


# ----------------------------------------------------------------------------------------------- test runner
def predictions_dir(paths, name, checkpoint, test_set):
    return os.path.join(paths['out'], 'predictions', name, checkpoint, test_set)


def parse_test_args(title, argv=None, checkpoints=('final', 'best'), extra=None):
    p = argparse.ArgumentParser(description=f'{title}: level maps of the test sets (resumes by itself), then their '
                                            f'scores (common/evaluate.py).')
    C.add_location_args(p)
    C.add_time_args(p, 23.0)
    p.add_argument('--sets', nargs='+', default=['verse_test', 'rsna'], choices=list(C.SETS),
                   help='test sets (default verse_test rsna)')
    if checkpoints:
        p.add_argument('--checkpoint', default=checkpoints[0], choices=checkpoints,
                       help=f'checkpoint (default {checkpoints[0]}: nnU-Net\'s standard)')
    p.add_argument('--no-tta', action='store_true', help='no mirroring test-time augmentation')
    p.add_argument('--slab-gb', type=float, default=4.0, help='GPU memory for the logits of one slab (GB)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--limit', type=int, default=0, help='first N scans of each set (quick checks)')
    p.add_argument('--overwrite', action='store_true', help='predict scans that have a level map again')
    p.add_argument('--no-eval', action='store_true', help='level maps only')
    if extra:
        extra(p)
    return p.parse_args(argv)


def run_sets(name, title, model, args, paths, deadline, checkpoint, predict=None):
    """Predict every scan of args.sets that has no level map yet (time budget: exits 75 when it runs out), then
    score each complete set. predict(test_set, dataset, scan, ct) -> level map (default: the nnU-Net model's
    predict_levels). -> exit code."""
    from . import evaluate as E
    for test_set in args.sets:
        dataset, scans = C.set_scans(test_set, paths)
        if args.limit:
            scans = scans[:args.limit]
        out_dir = predictions_dir(paths, name, checkpoint, test_set)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'run.json'), 'w') as f:
            json.dump(dict(model=name, title=title, **model.info(), test_set=test_set, slab_gb=args.slab_gb,
                           time=time.strftime('%Y-%m-%d %H:%M:%S')), f, indent=2)
        todo = [s for s in scans if args.overwrite or not os.path.exists(os.path.join(out_dir, s + '.nii.gz'))]
        print(f'{title} on {test_set}: {len(scans) - len(todo)} of {len(scans)} scans done, {len(todo)} to predict '
              f'-> {out_dir}', flush=True)
        longest = 0.0
        for k, scan in enumerate(todo, 1):
            if deadline.passed(1.5 * longest + 300):
                print(f'time budget used up: exit {C.EXIT_RESUBMIT} (the next job continues)', flush=True)
                return C.EXIT_RESUBMIT
            t0 = time.time()
            img, ct = C.load_ct(dataset, scan, paths)
            levels = (predict(test_set, dataset, scan, ct) if predict else predict_levels(model, ct, args.slab_gb))
            C.save_like(img, levels, os.path.join(out_dir, scan + '.nii.gz'))
            dt = time.time() - t0
            longest = max(longest, dt)
            found = ' '.join(C.VERSE_NAME.get(int(v), str(int(v))) for v in np.unique(levels) if v)
            print(f'  [{k}/{len(todo)}] {scan} {ct.shape} {dt:.0f} s: {found}', flush=True)
            del ct, levels
        if not args.no_eval:
            E.evaluate_set(paths, name, title, checkpoint, test_set, dataset, scans, out_dir, limit=bool(args.limit))
    return 0


def test_main(model_name, argv=None):
    """test.py of a trained nnU-Net baseline."""
    spec = S.MODELS[model_name]
    args = parse_test_args(spec['title'], argv)
    C.check_split()
    paths = C.paths_of(args)
    deadline = C.Deadline(args.hours)
    S.set_env(paths)
    try:
        model = load_trained(model_name, args.checkpoint, args.device, tta=not args.no_tta)
    except FileNotFoundError as e:
        print(f'no checkpoint: {e}', flush=True)
        return C.EXIT_STOP
    print(f'{spec["title"]}: {model.info()}', flush=True)
    return run_sets(model_name, spec['title'], model, args, paths, deadline, args.checkpoint)
