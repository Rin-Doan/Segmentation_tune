"""Zero-shot TotalSegmentator on the RSNA studies -> binary vertebra masks (input of training.py).

Model: TotalSegmentator's vertebrae model (part 2 = Dataset292, v2.0.0 weights), as released, no RSNA data. Same
inference as ../../../validation/evaluate/evaluation.py (zero-shot on VerSe), so the RSNA masks made here and the
VerSe zero-shot predictions there come from the identical pipeline.

Input: the prepared CT of ../../prepare/prepare.py (<agg>/images_nii, 0.7 mm, HU clipped to [-200, 1800], whole
scan, no ground-truth mask applied). Studies: those with a ground-truth mask in <agg>/segmentations_nii (the 87 of the
RSNA segmentation set); --full: every study in <agg>/images_nii (needs prepare.py --full).

Orientation: the prepared arrays are (superior -> inferior, anterior -> posterior, right -> left) but their NIfTI affine
is a plain diagonal. TotalSegmentator reorients to RAS from the affine, so the true affine
[[0, 0, -s], [0, -s, 0], [-s, 0, 0]] is used for the network (with the diagonal one it segments nothing useful).

Inference: nnU-Net's own preprocessing (resampling to 1.5 mm, order 3; CT normalisation of the plans), sliding window
(step 0.5, Gaussian, no mirroring: the checkpoint was trained without), logits resampled to the 0.7 mm grid
(trilinear) and argmax, one channel at a time (running argmax).

Outputs (same grid, shape and affine as <agg>/images_nii/<study>.nii, so they overlay the CT and the ground truth)
  <out>/<study>.nii.gz            uint8 binary: 1 = any TotalSegmentator vertebra class (C1 ... L5, S1), 0 = everything
                                  else (background and TotalSegmentator's sacrum class)
  <out>/ts_labels/<study>.nii.gz  uint8 TotalSegmentator levels in RSNA / VerSe numbers (1-7 C1-C7, 8-19 T1-T12,
                                  20-24 L1-L5, 26 S1, 27 sacrum): the same prediction before binarisation, kept for
                                  the zero-shot reference and for checking the size rule of training.py on real errors
  <out>/generate_log.csv          per study: levels found, and against the ground truth: binary Dice inside the slices
                                  the ground truth covers (vertebrae below the annotated ones would count as errors
                                  outside them), recall of the ground-truth bone, share of ground-truth voxels given
                                  their own level
Resumable: a study whose two outputs exist is skipped (delete <out> to redo everything).

    uv run generate_binary.py -s              # Spark paths (SPARK_* below): -> Data/binary
    uv run generate_binary.py -c              # cluster paths (CLUSTER_* below); no flag = same as -c
    uv run generate_binary.py -s --limit 2    # first 2 studies (test)
    uv run generate_binary.py -s --full       # also the studies without a ground-truth mask
On the Spark run it as one GPU job (GPU memory = system RAM), e.g. in tmux 'run' under
systemd-run --user --scope -p MemoryMax=64G -p MemorySwapMax=0. ~10-20 s per study.
"""
import argparse
import csv
import os
import sys
import time

import nibabel as nib
import numpy as np

TS_MODEL = ('Dataset292_TotalSegmentator_part2_vertebrae_1532subj/'
            'nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres')
CHECKPOINT = 'checkpoint_final.pth'

# Paths on the DGX Spark, used with -s / --spark.
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
SPARK_AGG = os.path.join(SPARK_DATA, 'segmentation/agg_data')
SPARK_TS = os.path.join(SPARK_DATA, 'totalsegmentator_weights', TS_MODEL)
SPARK_OUT = os.path.join(SPARK_DATA, 'binary')
# Paths on the cluster, used with -c / --cluster (same layout as ../nn_unet/nnunet.py).
CLUSTER_DATA = '/vast/s222440401'
CLUSTER_AGG = os.path.join(CLUSTER_DATA, 'agg_data')
CLUSTER_TS = os.path.join(CLUSTER_DATA, 'totalsegmentator_weights', TS_MODEL)
CLUSTER_OUT = os.path.join(CLUSTER_DATA, 'binary')

SPACING = 0.7                 # mm, prepared grid (isotropic)
MIN_LEVEL_VOX = 2900          # ~1 cm3 at 0.7 mm: smaller pieces of a level are not listed as "found" in the log
LOG_NAME = 'generate_log.csv'
LOG_FIELDS = ['study_id', 'shape', 'has_gt', 'binary_voxels', 'levels_found', 'gt_levels', 'dice_in_gt_slices',
              'gt_recall', 'gt_level_agree', 'seconds']

# TotalSegmentator part 2: 26 = C1 ... 20 = C7, 19 = T1 ... 8 = T12, 7 = L1 ... 3 = L5, 2 = S1, 1 = sacrum
TS_TO_LEVEL = np.zeros(27, dtype=np.uint8)
TS_TO_LEVEL[26:19:-1] = np.arange(1, 8)      # C1-C7 -> 1-7
TS_TO_LEVEL[19:7:-1] = np.arange(8, 20)      # T1-T12 -> 8-19
TS_TO_LEVEL[7:2:-1] = np.arange(20, 25)      # L1-L5 -> 20-24
TS_TO_LEVEL[2] = 26                          # S1
TS_TO_LEVEL[1] = 27                          # sacrum (not a vertebra class: 0 in the binary mask)
SACRUM = 27
NAMES = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
         **{i: f'L{i - 19}' for i in range(20, 25)}, 26: 'S1', 27: 'sacrum'}


def true_affine(s=SPACING):
    """Affine of the prepared arrays: axis 0 superior -> inferior, 1 anterior -> posterior, 2 right -> left."""
    return np.array([[0, 0, -s, 0], [0, -s, 0, 0], [-s, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


# ------------------------------------------------------------------------------------------------ inference
def predictor(model_dir, device):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,   # axes from checkpoint (none)
                        perform_everything_on_device=device.type == 'cuda', device=device,
                        verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(model_dir, use_folds=(0,), checkpoint_name=CHECKPOINT)
    assert list(p.plans_manager.transpose_forward) == [0, 1, 2]
    print(f'model {model_dir}/fold_0/{CHECKPOINT}: spacing {p.configuration_manager.spacing}, '
          f'mirroring {p.allowed_mirroring_axes}', flush=True)
    return p


def logits_to_labels(logits, shape, device):
    """argmax after trilinear resampling of the logits to `shape`, one channel at a time (as nnU-Net's export)."""
    import torch
    best = arg = None
    for c in range(logits.shape[0]):
        up = torch.nn.functional.interpolate(logits[c][None, None].to(device, torch.float32), size=tuple(shape),
                                             mode='trilinear', align_corners=False)[0, 0]
        if best is None:
            best, arg = up, torch.zeros(up.shape, dtype=torch.uint8, device=device)
        else:
            win = up > best                         # strict: ties keep the lower label, like argmax
            arg[win] = c
            best = torch.maximum(best, up)
        del up
    out = arg.cpu().numpy()
    del best, arg
    return out


def predict_levels(pred, ct, device):
    """Prepared CT (z, y, x) float32 -> uint8 TotalSegmentator levels (RSNA / VerSe numbers) on the same grid."""
    import torch
    from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
    aff = true_affine()
    ornt = io_orientation(aff)
    ras = nib.Nifti1Image(ct, aff).as_reoriented(ornt)                 # what NibabelIOWithReorient does
    data = np.asarray(ras.dataobj, dtype=np.float32).transpose(2, 1, 0)[None]
    spacing = np.sqrt((ras.affine[:3, :3] ** 2).sum(0))[::-1]
    with torch.inference_mode():
        pp = pred.configuration_manager.preprocessor_class(verbose=False)
        x, _, props = pp.run_case_npy(data, None, {'spacing': list(spacing)}, pred.plans_manager,
                                      pred.configuration_manager, pred.dataset_json)
        del data
        logits = pred.predict_logits_from_preprocessed_data(torch.from_numpy(x))
        del x
        shape = props['shape_after_cropping_and_before_resampling']
        try:
            lab = logits_to_labels(logits, shape, device)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            lab = logits_to_labels(logits, shape, torch.device('cpu'))
        del logits
    full = np.zeros(props['shape_before_cropping'], np.uint8)
    full[tuple(slice(a, b) for a, b in props['bbox_used_for_cropping'])] = lab
    del lab
    back_ornt = ornt_transform(axcodes2ornt('RAS'), ornt)              # what NibabelIOWithReorient.write_seg does
    back = nib.Nifti1Image(full.transpose(2, 1, 0), ras.affine).as_reoriented(back_ornt)
    assert np.allclose(back.affine, aff, atol=1e-3), back.affine
    out = TS_TO_LEVEL[np.asarray(back.dataobj)]
    assert out.shape == ct.shape, (out.shape, ct.shape)
    return out


# ------------------------------------------------------------------------------------------------ per study
def find_volume(folder, study):
    for ext in ('.nii', '.nii.gz'):
        p = os.path.join(folder, study + ext)
        if os.path.exists(p):
            return p
    return None


def check_against_gt(levels, binary, gt):
    """QC numbers of one study against its ground truth (RSNA numbers, 1 = C1)."""
    g = gt > 0
    slices = np.nonzero(g.any((1, 2)))[0]
    zs = slice(slices[0], slices[-1] + 1)
    inter = np.count_nonzero(binary[zs] & g[zs])
    dice = 2 * inter / max(np.count_nonzero(binary[zs]) + np.count_nonzero(g[zs]), 1)
    n_gt = np.count_nonzero(g)
    recall = np.count_nonzero(binary & g) / max(n_gt, 1)
    agree = np.count_nonzero((levels == gt) & g) / max(n_gt, 1)
    gt_levels = [int(v) for v in np.unique(gt) if v > 0]
    return dict(gt_levels=' '.join(NAMES.get(v, str(v)) for v in gt_levels), dice_in_gt_slices=round(dice, 4),
                gt_recall=round(recall, 4), gt_level_agree=round(agree, 4))


def process(pred, device, study, agg, out):
    t0 = time.time()
    img = nib.load(find_volume(os.path.join(agg, 'images_nii'), study))
    if not np.allclose(img.header.get_zooms()[:3], SPACING, atol=1e-3):
        raise ValueError(f'{study}: spacing {img.header.get_zooms()[:3]}, expected {SPACING} mm')
    ct = np.asanyarray(img.dataobj).astype(np.float32)
    levels = predict_levels(pred, ct, device)
    del ct
    binary = (levels > 0) & (levels != SACRUM)
    for path, arr in ((os.path.join(out, 'ts_labels', study + '.nii.gz'), levels),
                      (os.path.join(out, study + '.nii.gz'), binary.astype(np.uint8))):
        tmp = path[:-7] + '.tmp.nii.gz'
        nib.save(nib.Nifti1Image(arr, img.affine, img.header), tmp)
        os.replace(tmp, path)
    counts = np.bincount(levels.ravel(), minlength=28)
    found = [v for v in range(1, 28) if counts[v] >= MIN_LEVEL_VOX]
    row = dict(study_id=study, shape='x'.join(map(str, levels.shape)), has_gt=0,
               binary_voxels=int(binary.sum()), levels_found=' '.join(NAMES[v] for v in found),
               gt_levels='', dice_in_gt_slices='', gt_recall='', gt_level_agree='')
    gt_path = find_volume(os.path.join(agg, 'segmentations_nii'), study)
    if gt_path is not None:
        gt = np.rint(np.asanyarray(nib.load(gt_path).dataobj)).astype(np.uint8)
        assert gt.shape == levels.shape, (study, gt.shape, levels.shape)
        row.update(has_gt=1, **check_against_gt(levels, binary, gt))
    row['seconds'] = round(time.time() - t0, 1)
    return row


# ------------------------------------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true',
                     help=f'use the cluster paths ({CLUSTER_DATA}); this is also the default')
    loc.add_argument('-s', '--spark', action='store_true', help=f'use the DGX Spark paths ({SPARK_DATA})')
    p.add_argument('--full', action='store_true',
                   help='every study in <agg>/images_nii, also those without a ground-truth mask')
    p.add_argument('--limit', type=int, default=0, help='only the first N studies (test)')
    args = p.parse_args()
    if args.spark:
        args.agg, args.ts, args.out, where = SPARK_AGG, SPARK_TS, SPARK_OUT, 'Spark'
    else:
        args.agg, args.ts, args.out, where = CLUSTER_AGG, CLUSTER_TS, CLUSTER_OUT, 'cluster'
    for path in (os.path.join(args.agg, 'images_nii'), os.path.join(args.ts, 'fold_0', CHECKPOINT)):
        if not os.path.exists(path):
            p.error(f'not found: {path} (expected on the {where}; use -s for the Spark or -c for the cluster)')
    return args


def study_ids(agg, full):
    def ids(sub):
        folder = os.path.join(agg, sub)
        if not os.path.isdir(folder):
            return set()
        return {f.split('.nii')[0] for f in os.listdir(folder) if f.endswith(('.nii', '.nii.gz'))}
    images = ids('images_nii')
    return sorted(images if full else images & ids('segmentations_nii'))


def main():
    args = parse_args()
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.join(args.out, 'ts_labels'), exist_ok=True)
    studies = study_ids(args.agg, args.full)
    if args.limit:
        studies = studies[:args.limit]
    log_path = os.path.join(args.out, LOG_NAME)
    logged = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            logged = {r['study_id'] for r in csv.DictReader(f)}
    done = {s for s in studies if s in logged and os.path.exists(os.path.join(args.out, s + '.nii.gz'))
            and os.path.exists(os.path.join(args.out, 'ts_labels', s + '.nii.gz'))}
    todo = [s for s in studies if s not in done]
    print(f'{len(studies)} studies ({"all images" if args.full else "with a ground-truth mask"}) in {args.agg}: '
          f'{len(done)} done earlier, {len(todo)} to run on {device} -> {args.out}', flush=True)
    if not todo:
        return
    pred = predictor(args.ts, device)
    if logged - done:                  # rows of studies that are run again: drop them (no duplicates)
        with open(log_path) as f:
            rows = [r for r in csv.DictReader(f) if r['study_id'] not in set(todo)]
        with open(log_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            w.writeheader()
            w.writerows(rows)
    t0, failed = time.time(), []
    for i, study in enumerate(todo, 1):
        try:
            row = process(pred, device, study, args.agg, args.out)
        except Exception as e:  # noqa: BLE001  one bad study must not stop the rest
            print(f'[{i}/{len(todo)}] {study}: FAILED {e!r}', flush=True)
            failed.append(study)
            continue
        new = not os.path.exists(log_path)
        with open(log_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        qc = (f'  Dice {row["dice_in_gt_slices"]}, recall {row["gt_recall"]}, own level {row["gt_level_agree"]}'
              if row['has_gt'] else '')
        print(f'[{i}/{len(todo)}] {study} {row["shape"]}: {row["levels_found"]}{qc} ({row["seconds"]} s)',
              flush=True)
    print(f'done in {(time.time() - t0) / 60:.1f} min -> {args.out}' +
          (f'; {len(failed)} FAILED: {" ".join(failed)}' if failed else ''), flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
