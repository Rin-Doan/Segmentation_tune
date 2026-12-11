"""Prepare VerSe 2019 + 2020 (CT + vertebra masks) for the external validation of the
segmentation model, with the same preprocessing as the RSNA training data.

The resampling, HU clip, mask cleaning and output affine are imported from
../../training/prepare/prepare.py, so both datasets always go through the same code:

  1. Scans = every <root>/**/rawdata/<subject>/<scan>_ct.nii.gz with its mask
     <...>/derivatives/<subject>/<scan>_seg-vert_msk.nii.gz (all 374 VerSe scans:
     train/val/test of VerSe19 and VerSe20; the seg-subreg masks are not used).
  2. Reorient CT and mask to the voxel layout of the RSNA arrays (z, y, x) =
     (superior -> inferior, anterior -> posterior, right -> left), i.e. nibabel
     axis codes ('I', 'P', 'L'): every RSNA study has ImageOrientationPatient
     (1, 0, 0, 0, 1, 0) and slices sorted superior first. Like the RSNA pipeline,
     the voxel grid is kept as acquired: a tilted (oblique) grid is not rotated
     onto the scanner axes; the tilt is written to the log (oblique_deg).
  3. CT in HU (NIfTI scaling applied) as float32; mask labels as int32.
     VerSe labels are kept: 1-7 C1-C7, 8-19 T1-T12 (same numbers as RSNA),
     20-24 L1-L5, 25 L6, 28 T13.
  4. Resample to 0.7 mm isotropic (linear CT, nearest mask), clip HU to
     [-200, 1800], keep the largest 26-connected piece of every label and drop
     T2-T7 (labels 9-14) under 15,000 voxels -- all from the RSNA prepare.py.
  5. Save <out>/images_nii/<scan>.nii.gz and <out>/segmentations_nii/<scan>.nii.gz
     (same arrays, dtypes and affine as the RSNA .nii files, gzip-compressed:
     about 50 GB instead of 540 GB) and <out>/prepare_log.csv.

Run from this folder:
    uv run prepare.py -c     # paths of the cluster (CLUSTER_* below)
    uv run prepare.py -s     # paths of the DGX Spark (SPARK_* below)
    uv run prepare.py        # same paths as -c

Every run rewrites all outputs. Scans run in parallel within a RAM budget
(MEM_BUDGET_GB): the largest VerSe scan needs about 30 GB on its own.
"""

import argparse
import csv
import glob
import importlib.util
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import nibabel as nib
import numpy as np
from nibabel.orientations import (apply_orientation, axcodes2ornt, inv_ornt_aff,
                                  io_orientation, ornt_transform)
from tqdm import tqdm

# Paths on the DGX Spark, used with -s / --spark.
SPARK_VERSE = '/home/rindoan/validation/VerSe'
SPARK_OUT = '/home/rindoan/Documents/PhD/Data/Verse'

# Paths on the cluster, used with -c / --cluster (edit to where VerSe is unzipped there).
CLUSTER_DATA = '/vast/s222440401'
CLUSTER_VERSE = os.path.join(CLUSTER_DATA, 'VerSe')
CLUSTER_OUT = os.path.join(CLUSTER_DATA, 'Verse_validation')

WORKERS = 4          # scans processed in parallel at most
MEM_BUDGET_GB = 48   # estimated RAM of the scans running at the same time
BYTES_PER_VOXEL = 28  # measured peak RAM per resampled voxel (CT + mask cleaning)

RSNA_LAYOUT = ('I', 'P', 'L')  # (z, y, x) of the RSNA arrays, see step 2

# Shared preprocessing of the RSNA training data.
RSNA_PREPARE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '..', '..', 'training', 'prepare', 'prepare.py')
if not os.path.isfile(RSNA_PREPARE):
    sys.exit(f'needs the RSNA preprocessing at {os.path.normpath(RSNA_PREPARE)}')
_spec = importlib.util.spec_from_file_location('rsna_prepare', RSNA_PREPARE)
rsna = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rsna)

LOG_NAME = 'prepare_log.csv'
LOG_FIELDS = [
    'scan', 'subject', 'release', 'status', 'error', 'native_orientation', 'oblique_deg',
    'native_shape', 'spacing_z', 'spacing_y', 'spacing_x', 'image_shape', 'seg_shape',
    'shape_match', 'labels', 'removed_labels', 'est_gb', 'seconds', 'ct', 'mask',
]


# ---------------------------------------------------------------------------
# Scan list
# ---------------------------------------------------------------------------
def find_scans(root):
    """Every VerSe CT with the path of its vertebra mask (None if the mask is missing)."""
    scans = []
    for ct in sorted(glob.glob(os.path.join(root, '**', 'rawdata', '*', '*_ct.nii.gz'), recursive=True)):
        if '__MACOSX' in ct:
            continue
        subject_dir = os.path.dirname(ct)
        subject = os.path.basename(subject_dir)
        stem = os.path.basename(ct)[:-len('_ct.nii.gz')]
        dataset_dir = os.path.dirname(os.path.dirname(subject_dir))
        mask = os.path.join(dataset_dir, 'derivatives', subject, f'{stem}_seg-vert_msk.nii.gz')
        scans.append({'scan': stem, 'subject': subject,
                      'release': os.path.relpath(ct, root).split(os.sep)[0],
                      'ct': ct, 'mask': mask if os.path.exists(mask) else None})
    names = [s['scan'] for s in scans]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        sys.exit(f'scan names found twice under {root}: {" ".join(duplicates)}')
    return scans


def estimate_gb(ct_path):
    """RAM estimate from the header: resampled voxels x BYTES_PER_VOXEL."""
    h = nib.load(ct_path)
    factors = np.array(h.header.get_zooms()[:3]) / np.array(rsna.TARGET_SPACING)
    voxels = np.prod(np.round(np.array(h.shape[:3]) * factors))
    return float(voxels) * BYTES_PER_VOXEL / 1e9


# ---------------------------------------------------------------------------
# One scan
# ---------------------------------------------------------------------------
def to_rsna_layout(nii):
    """Orientation transform to RSNA_LAYOUT and the voxel spacing in the new (z, y, x) order."""
    transform = ornt_transform(io_orientation(nii.affine), axcodes2ornt(RSNA_LAYOUT))
    new_affine = nii.affine @ inv_ornt_aff(transform, nii.shape[:3])
    if nib.aff2axcodes(new_affine) != RSNA_LAYOUT:
        raise ValueError(f'reorientation gave {nib.aff2axcodes(new_affine)}, not {RSNA_LAYOUT}')
    zooms = np.array(nii.header.get_zooms()[:3], dtype=np.float64)
    spacing = tuple(float(zooms[i]) for i in np.argsort(transform[:, 0]))
    return transform, spacing


def oblique_deg(affine):
    """Largest angle between a voxel axis and its nearest scanner axis."""
    axes = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    return float(np.degrees(np.arccos(np.clip(np.abs(axes).max(axis=0), 0, 1))).max())


def save_nifti_gz(array, path):
    """Same NIfTI as the RSNA files, gzip-compressed; temporary name until complete."""
    tmp = path[:-len('.nii.gz')] + '.tmp.nii.gz'
    nib.save(nib.Nifti1Image(array, rsna.output_affine()), tmp)
    os.replace(tmp, path)


def process_scan(scan, out_dir):
    start = time.time()
    row = {k: scan.get(k, '') for k in ('scan', 'subject', 'release', 'est_gb')}
    row.update(status='', error='', ct=scan['ct'], mask=scan['mask'] or '')
    img_out = os.path.join(out_dir, rsna.IMAGES_SUBDIR, scan['scan'] + '.nii.gz')
    seg_out = os.path.join(out_dir, rsna.SEGMENTATIONS_SUBDIR, scan['scan'] + '.nii.gz')
    try:
        if scan['mask'] is None:
            raise FileNotFoundError('no _seg-vert_msk.nii.gz for this CT')
        ct = nib.load(scan['ct'])
        mask = nib.load(scan['mask'])
        if ct.shape != mask.shape or not np.allclose(ct.affine, mask.affine, atol=1e-3):
            raise ValueError(f'CT {ct.shape} and mask {mask.shape} are not on the same grid')
        transform, spacing = to_rsna_layout(ct)
        row.update(native_orientation=''.join(nib.aff2axcodes(ct.affine)),
                   oblique_deg=round(oblique_deg(ct.affine), 2),
                   native_shape='x'.join(map(str, ct.shape)),
                   spacing_z=spacing[0], spacing_y=spacing[1], spacing_x=spacing[2])

        image = apply_orientation(ct.get_fdata(dtype=np.float32), transform)
        image = rsna.resample(image, spacing, order=1)
        image = np.clip(image, rsna.HU_MIN, rsna.HU_MAX).astype(np.float32)
        row['image_shape'] = 'x'.join(map(str, image.shape))
        save_nifti_gz(image, img_out)
        del image

        seg = np.rint(np.asanyarray(mask.dataobj)).astype(np.int32)
        seg = rsna.resample(apply_orientation(seg, transform), spacing, order=0)
        before = np.flatnonzero(np.bincount(seg.ravel()))
        seg = rsna.clean_segmentation(seg)
        after = np.flatnonzero(np.bincount(seg.ravel()))
        row['seg_shape'] = 'x'.join(map(str, seg.shape))
        row['labels'] = ' '.join(str(v) for v in after if v > 0)
        row['removed_labels'] = ' '.join(str(v) for v in sorted(set(before) - set(after)))
        save_nifti_gz(seg, seg_out)
        row['shape_match'] = row['seg_shape'] == row['image_shape']
        row['status'] = 'success'
    except Exception as e:
        row['status'] = 'error'
        row['error'] = f'{type(e).__name__}: {e}'
    row['seconds'] = round(time.time() - start, 1)
    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description='Resample VerSe CT + vertebra masks to 0.7 mm in the RSNA layout '
                    '(same preprocessing as the RSNA segmentation data).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true',
                     help=f'use the cluster paths ({CLUSTER_VERSE} -> {CLUSTER_OUT}); '
                          f'this is also the default')
    loc.add_argument('-s', '--spark', action='store_true',
                     help=f'use the DGX Spark paths ({SPARK_VERSE} -> {SPARK_OUT})')
    args = p.parse_args()
    args.verse, args.out = (SPARK_VERSE, SPARK_OUT) if args.spark else (CLUSTER_VERSE, CLUSTER_OUT)
    if not os.path.isdir(args.verse):
        where = 'Spark' if args.spark else 'cluster'
        p.error(f'folder not found: {args.verse} (expected on the {where}; '
                f'use -s for the Spark or -c for the cluster)')
    return args


def run(scans, out_dir):
    """Largest scans first, as many in parallel as WORKERS and MEM_BUDGET_GB allow."""
    pending = sorted(scans, key=lambda s: -s['est_gb'])
    running, rows = {}, []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool, tqdm(total=len(scans), desc='Scans') as bar:
        while pending or running:
            i = 0
            while i < len(pending) and len(running) < WORKERS:
                if not running or sum(running.values()) + pending[i]['est_gb'] <= MEM_BUDGET_GB:
                    scan = pending.pop(i)
                    running[pool.submit(process_scan, scan, out_dir)] = scan['est_gb']
                else:
                    i += 1
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                running.pop(fut)
                row = fut.result()
                rows.append(row)
                bar.update()
                if row['status'] == 'error':
                    tqdm.write(f"  FAILED {row['scan']}: {row['error']}")
                elif row['shape_match'] is False:
                    tqdm.write(f"  shape mismatch {row['scan']}: image {row['image_shape']}, "
                               f"mask {row['seg_shape']}")
    return rows


def main():
    args = parse_args()
    scans = find_scans(args.verse)
    if not scans:
        sys.exit(f'no */rawdata/*/*_ct.nii.gz under {args.verse}')
    for s in scans:
        s['est_gb'] = round(estimate_gb(s['ct']), 1)

    os.makedirs(os.path.join(args.out, rsna.IMAGES_SUBDIR), exist_ok=True)
    os.makedirs(os.path.join(args.out, rsna.SEGMENTATIONS_SUBDIR), exist_ok=True)

    print('=' * 60)
    print('VerSe preparation (same preprocessing as the RSNA segmentation data)')
    print('=' * 60)
    print(f'VerSe:      {args.verse}')
    print(f'Output:     {args.out}')
    print(f'Scans:      {len(scans)} ({sum(s["mask"] is not None for s in scans)} with a mask)')
    print(f'Layout:     {RSNA_LAYOUT} (RSNA), spacing {rsna.TARGET_SPACING} mm, '
          f'HU clip [{rsna.HU_MIN}, {rsna.HU_MAX}]')
    print(f'Parallel:   up to {WORKERS} scans within {MEM_BUDGET_GB} GB '
          f'(largest scan ~{max(s["est_gb"] for s in scans):.0f} GB)')
    print('=' * 60, flush=True)

    rows = sorted(run(scans, args.out), key=lambda r: r['scan'])
    log_path = os.path.join(args.out, LOG_NAME)
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    print('\n' + '=' * 60)
    print('Done: ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
    print(f'Log: {log_path}')
    print('=' * 60)
    if counts.get('error'):
        sys.exit(1)


if __name__ == '__main__':
    main()
