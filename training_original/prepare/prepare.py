"""Prepare the RSNA 2022 segmentation data (CT + vertebra masks) for training.

Same preprocessing as Code/aggregate_data/aggregate_data.py, WITHOUT the YOLO
step (no first_slices.csv z-trim, no centers.csv):

  1. Studies = DICOM study folders that also have a mask (--full: all of them).
  2. CT: load every .dcm, sort superior -> inferior by ImagePositionPatient
     projected on the slice normal (InstanceNumber if positions are missing),
     convert to HU (RescaleSlope / RescaleIntercept), stack as (z, y, x).
     Spacing: z = mean |diff| of sorted ImagePositionPatient[2], y/x = PixelSpacing.
  3. Mask: NIfTI -> [:, ::-1, ::-1].transpose(2, 1, 0) to match the CT (z, y, x)
     layout, int32; spacing from the NIfTI header (reversed to z, y, x).
  4. Resample both to 0.7 mm isotropic (scipy zoom, linear for CT, nearest
     for the mask; skipped when every zoom factor is within 1 % of 1).
  5. Mask cleaning: keep the largest 26-connected component of every label,
     then drop T2-T7 (labels 9-14) with fewer than 15,000 voxels.
  6. Save <out>/images_nii/<study>.nii   (HU clipped to [-200, 1800], float32)
          <out>/segmentations_nii/<study>.nii   (cleaned labels, int32)
     with the same diagonal 0.7 mm affine as aggregate_data.py.

Load-time steps of aggregate_data/data_process.py (scaling to [0, 1], crop or
pad to the training shape, binary labels, augmentation) are left to the training
code. Without the YOLO trim, z starts at the top of the scan, not at C1.

Run from this folder:
    uv run prepare.py -c            # paths of the cluster (CLUSTER_* below)
    uv run prepare.py -s            # paths of the DGX Spark (SPARK_* below)
    uv run prepare.py -c --full     # also studies without a mask (image only)
    uv run prepare.py               # same paths as -c

Every run rewrites all outputs. A per-study log is written to <out>/prepare_log.csv.
"""

import argparse
import csv
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import pydicom
from scipy.ndimage import label as ndimage_label
from scipy.ndimage import zoom
from tqdm import tqdm

# pydicom warns on many RSNA headers; aggregate_data.py silenced them the same way.
warnings.filterwarnings('ignore')

# Paths on the DGX Spark, used with -s / --spark.
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
SPARK_IMAGES = os.path.join(SPARK_DATA, 'RSNA2022/train_images')
SPARK_SEGMENTATIONS = os.path.join(SPARK_DATA, 'RSNA2022/segmentations')
SPARK_OUT = os.path.join(SPARK_DATA, 'segmentation/agg_data')

# Paths on the cluster, used with -c / --cluster (same layout as aggregate_data.py).
CLUSTER_DATA = '/vast/s222440401'
CLUSTER_IMAGES = os.path.join(CLUSTER_DATA, 'training_images')
CLUSTER_SEGMENTATIONS = os.path.join(CLUSTER_DATA, 'segmentations')
CLUSTER_OUT = os.path.join(CLUSTER_DATA, 'agg_data')

WORKERS = 4  # studies processed in parallel (each needs about 3 GB RAM)

TARGET_SPACING = (0.7, 0.7, 0.7)  # (z, y, x) in mm
HU_MIN, HU_MAX = -200, 1800
PIXEL_THRESHOLD = 15000           # T2-T7 smaller than this are removed
T2_T7_LABELS = tuple(range(9, 15))  # RSNA labels 9-14 = T2-T7
_CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=np.int32)

IMAGES_SUBDIR = 'images_nii'
SEGMENTATIONS_SUBDIR = 'segmentations_nii'
LOG_NAME = 'prepare_log.csv'
LOG_FIELDS = [
    'study_id', 'status', 'error', 'n_slices', 'n_slices_loaded',
    'dicom_spacing_z', 'dicom_spacing_y', 'dicom_spacing_x',
    'nifti_spacing_z', 'nifti_spacing_y', 'nifti_spacing_x',
    'native_image_shape', 'native_seg_shape', 'image_shape', 'seg_shape',
    'shape_match', 'labels', 'seconds',
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_dicom_volume(study_dir):
    """Return the CT as a (z, y, x) float32 HU volume, its (z, y, x) spacing and the slice count."""
    dicom_files = []
    for root, _, files in os.walk(study_dir):
        for name in files:
            if name.lower().endswith('.dcm'):
                dicom_files.append(os.path.join(root, name))
    if not dicom_files:
        raise ValueError(f'no DICOM files in {study_dir}')

    # One header pass for the slice order and the spacing.
    headers = {}
    meta = []
    have_positions = True
    for path in dicom_files:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        headers[path] = ds
        ipp = getattr(ds, 'ImagePositionPatient', None)
        iop = getattr(ds, 'ImageOrientationPatient', None)
        if ipp is not None and iop is not None:
            normal = np.cross(np.asarray(iop[:3], dtype=np.float64),
                              np.asarray(iop[3:], dtype=np.float64))
            position = float(np.dot(np.asarray(ipp, dtype=np.float64), normal))
        elif ipp is not None:
            position = float(ipp[2])
        else:
            have_positions = False
            position = None
        meta.append((position, getattr(ds, 'InstanceNumber', 0), path))
    if have_positions:
        meta.sort(key=lambda m: m[0], reverse=True)  # superior-most first
    else:
        meta.sort(key=lambda m: m[1])
    sorted_paths = [m[2] for m in meta]

    # Spacing as in aggregate_data.get_spacing_from_dicom_series, except that a
    # missing tag fails the study instead of silently falling back to 1 mm.
    first = headers[sorted_paths[0]]
    if not hasattr(first, 'PixelSpacing'):
        raise ValueError('PixelSpacing missing')
    spacing_y = float(first.PixelSpacing[0])
    spacing_x = float(first.PixelSpacing[1])
    z_positions = []
    for path in sorted_paths:
        if not path.endswith('.dcm'):
            continue
        ipp = getattr(headers[path], 'ImagePositionPatient', None)
        if ipp is None:
            raise ValueError(f'ImagePositionPatient missing in {os.path.basename(path)}')
        z_positions.append(ipp[2])
    if len(z_positions) < 2:
        raise ValueError('fewer than 2 slices with a position')
    spacing_z = np.mean(np.abs(np.diff(np.array(sorted(z_positions)))))

    slices = []
    for path in sorted_paths:
        try:
            ds = pydicom.dcmread(path)
            pixels = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, 'RescaleSlope', 1.0))
            intercept = float(getattr(ds, 'RescaleIntercept', 0.0))
            slices.append(pixels * slope + intercept)
        except Exception as e:  # same as aggregate_data: skip unreadable slices
            print(f'  warning: cannot read {path}: {e}', flush=True)
    if not slices:
        raise ValueError(f'no readable DICOM slices in {study_dir}')

    return np.stack(slices, axis=0), (spacing_z, spacing_y, spacing_x), len(sorted_paths)


def load_segmentation(seg_path):
    """Return the mask in the CT's (z, y, x) layout (int32) and its (z, y, x) spacing."""
    nii = nib.load(seg_path)
    seg = nii.get_fdata()
    seg = seg[:, ::-1, ::-1].transpose(2, 1, 0).astype(np.int32)
    zooms = nii.header.get_zooms()
    return seg, (float(zooms[2]), float(zooms[1]), float(zooms[0]))


def find_segmentation(seg_dir, study_id):
    for ext in ('.nii', '.nii.gz'):
        path = os.path.join(seg_dir, study_id + ext)
        if os.path.exists(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Resampling and mask cleaning (unchanged from aggregate_data.py)
# ---------------------------------------------------------------------------
def resample(volume, spacing, target_spacing=TARGET_SPACING, order=1):
    factors = tuple(spacing[i] / target_spacing[i] for i in range(3))
    if all(abs(f - 1.0) < 0.01 for f in factors):
        return volume
    return zoom(volume, factors, order=order)


def keep_largest_component(seg):
    """For each label, keep only its largest 26-connected component."""
    result = np.zeros_like(seg)
    for cls in range(1, int(seg.max()) + 1):
        mask = seg == cls
        if not mask.any():
            continue
        labeled, n = ndimage_label(mask, structure=_CONNECTIVITY_26)
        if n == 0:
            continue
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        result[labeled == counts.argmax()] = cls
    return result


def remove_small_t2_t7(seg, pixel_threshold=PIXEL_THRESHOLD):
    result = seg.copy()
    for cls in T2_T7_LABELS:
        mask = result == cls
        if mask.any() and mask.sum() < pixel_threshold:
            result[mask] = 0
    return result


def clean_segmentation(seg):
    return remove_small_t2_t7(keep_largest_component(seg))


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def output_affine():
    # Same (x, y, z) diagonal as aggregate_data.py; the array stays (z, y, x).
    affine = np.eye(4)
    affine[0, 0] = TARGET_SPACING[2]
    affine[1, 1] = TARGET_SPACING[1]
    affine[2, 2] = TARGET_SPACING[0]
    return affine


def save_nifti(array, path):
    """Write to a temporary file first so a killed job never leaves a half-written .nii."""
    tmp = path[:-len('.nii')] + '.tmp.nii'
    nib.save(nib.Nifti1Image(array, output_affine()), tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# One study
# ---------------------------------------------------------------------------
def process_study(study_id, images_dir, seg_dir, out_dir):
    start = time.time()
    row = {'study_id': study_id, 'status': '', 'error': ''}
    img_out = os.path.join(out_dir, IMAGES_SUBDIR, study_id + '.nii')
    seg_out = os.path.join(out_dir, SEGMENTATIONS_SUBDIR, study_id + '.nii')
    seg_path = find_segmentation(seg_dir, study_id)

    try:
        image, dicom_spacing, n_slices = load_dicom_volume(os.path.join(images_dir, study_id))
        row.update(n_slices=n_slices, n_slices_loaded=image.shape[0],
                   native_image_shape='x'.join(map(str, image.shape)),
                   dicom_spacing_z=round(float(dicom_spacing[0]), 4),
                   dicom_spacing_y=dicom_spacing[1], dicom_spacing_x=dicom_spacing[2])

        image = resample(image, dicom_spacing, order=1)
        image = np.clip(image, HU_MIN, HU_MAX).astype(np.float32)
        row['image_shape'] = 'x'.join(map(str, image.shape))
        save_nifti(image, img_out)
        del image

        if seg_path is None:
            row['status'] = 'no_segmentation'
        else:
            seg, nifti_spacing = load_segmentation(seg_path)
            row.update(native_seg_shape='x'.join(map(str, seg.shape)),
                       nifti_spacing_z=nifti_spacing[0], nifti_spacing_y=nifti_spacing[1],
                       nifti_spacing_x=nifti_spacing[2])
            seg = clean_segmentation(resample(seg, nifti_spacing, order=0))
            row['seg_shape'] = 'x'.join(map(str, seg.shape))
            row['labels'] = ' '.join(str(v) for v in np.unique(seg) if v > 0)
            save_nifti(seg, seg_out)
            row['status'] = 'success'
        row['shape_match'] = row.get('seg_shape') == row['image_shape'] if seg_path else ''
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
        description='Resample RSNA 2022 CT + vertebra masks to 0.7 mm for segmentation '
                    '(aggregate_data.py preprocessing without YOLO).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true',
                     help=f'use the cluster paths ({CLUSTER_DATA}); this is also the default')
    loc.add_argument('-s', '--spark', action='store_true',
                     help=f'use the DGX Spark paths ({SPARK_DATA})')
    p.add_argument('--full', action='store_true',
                   help='also prepare studies without a mask (image only)')
    args = p.parse_args()

    if args.spark:
        args.images, args.segmentations, args.out = SPARK_IMAGES, SPARK_SEGMENTATIONS, SPARK_OUT
    else:
        args.images, args.segmentations, args.out = CLUSTER_IMAGES, CLUSTER_SEGMENTATIONS, CLUSTER_OUT
    for path in (args.images, args.segmentations):
        if not os.path.isdir(path):
            where = 'Spark' if args.spark else 'cluster'
            p.error(f'folder not found: {path} (expected on the {where}; '
                    f'use -s for the Spark or -c for the cluster)')
    return args


def strip_ext(name):
    return name[:-len('.nii.gz')] if name.endswith('.nii.gz') else name[:-len('.nii')]


def main():
    args = parse_args()

    image_studies = {d for d in os.listdir(args.images) if os.path.isdir(os.path.join(args.images, d))}
    seg_studies = {strip_ext(f) for f in os.listdir(args.segmentations) if f.endswith(('.nii', '.nii.gz'))}
    studies = sorted(image_studies if args.full else image_studies & seg_studies)

    os.makedirs(os.path.join(args.out, IMAGES_SUBDIR), exist_ok=True)
    os.makedirs(os.path.join(args.out, SEGMENTATIONS_SUBDIR), exist_ok=True)

    print('=' * 60)
    print('Segmentation data preparation (aggregate_data.py, no YOLO)')
    print('=' * 60)
    print(f'Images:        {args.images}')
    print(f'Segmentations: {args.segmentations}')
    print(f'Output:        {args.out}')
    print(f'Studies:       {len(studies)} ({len(image_studies & seg_studies)} with a mask)')
    print(f'Spacing:       {TARGET_SPACING} mm, HU clip [{HU_MIN}, {HU_MAX}], workers {WORKERS}')
    print('=' * 60, flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(process_study, s, args.images, args.segmentations, args.out): s
                   for s in studies}
        for fut in tqdm(as_completed(futures), total=len(futures), desc='Studies'):
            row = fut.result()
            rows.append(row)
            if row['status'] == 'error':
                tqdm.write(f"  FAILED {row['study_id']}: {row['error']}")
            elif row.get('shape_match') is False:
                tqdm.write(f"  shape mismatch {row['study_id']}: image {row['image_shape']}, "
                           f"mask {row['seg_shape']}")

    rows.sort(key=lambda r: r['study_id'])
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
