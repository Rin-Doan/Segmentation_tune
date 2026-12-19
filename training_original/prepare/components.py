"""Split every vertebra mask into 3 parts -- body, arch, spinous process -- for experiment 2
(train on VerSe, validate on RSNA2022). The same code runs on both datasets so the targets match.

Output labels (uint8):
    0   background
    1   body          in front of the vertebral canal (C3-C7: within the canal's left-right extent,
                      so the anterior tubercles of the transverse processes stay with the arch)
    2   arch          pedicles, laminae, articular and transverse processes
    3   spinous       spinous process: behind the junction of the laminae, near the midline
    255 ignore        bone the loss must not see (leave it out of the loss, do not train it as 0):
                      - C1, C2 (no body + arch + spinous layout), S1 / sacrum (TotalSegmentator labels
                        26/27, not in the VerSe / RSNA ground truth)
                      - vertebrae touching the first or last slice (cut by the field of view at the top
                        or bottom); a vertebra touching a side or the front / back of the volume is
                        split anyway (the CT is cut there too) and flagged fov_side in vertebrae.csv
                      - vertebrae whose canal or spinous process is not found, or with a part
                        under its minimum size (see `vertebrae.csv`, column status)
                      - bone that TotalSegmentator (zero-shot) segments as a vertebra where the
                        ground truth has none (VerSe often leaves edge vertebrae unannotated):
                        thick pieces of (TS vertebra & GT background), grown by GROW_VOX voxels
                        into the GT background

How a vertebra is split (geometry of the ground-truth mask only, VerSe has no part labels):
  1. Canal: the canal is a tube through the ring, so looking down its own axis it is a hole in the
     vertebra's footprint. The projection axis is searched (sagittal tilt -60..60 deg, coronal
     -30..30 deg; 6 deg grid, then 2 deg around the best); the canal is the largest hole of at least
     MIN_CANAL_MM2 within MID_MM of the footprint's left-right middle. If no axis gives one (open
     ring), the footprint is closed with a disk of 1..4 mm first. This is the canal search of
     Code/burst_fracture/canal.py (= classification/fracture_line/canal_split.py, canal found on
     724/728 RSNA cervical vertebrae), copied here so the script runs on its own; changed: points are
     the mask voxels at their own spacing (no 0.5 mm resampling, pixel = voxel size) and the coronal
     tilt range is wider (scoliosis).
  2. Frame: mirror axis of the footprint (left-right symmetry, +-SYM_DEG) through the canal;
     u' = left-right, v' = front-back (+ posterior) about the canal centroid (canal_split.py).
  3. Body: v' in front of the canal's front edge (median over the central 60 % of the canal width of
     the most anterior canal pixel) + POST_MARGIN_MM, and within lateral limits. C3-C7: the canal's
     left-right extent clamped to WIDTH_MM (canal_split.py; keeps the anterior tubercles of the
     transverse processes out). T/L: the body's own width -- slab by slab along the canal axis (SLAB_MM),
     the bone run through the midline in every row more than BODY_GAP_MM in front of the canal; the
     limits are the BODY_ROW_PCT percentile of the runs' ends (the transverse processes, e.g. the
     massive L5 ones, widen only the few slabs at their height).
  4. Spinous process, slab by slab along the canal axis: behind the canal (its most posterior pixel
     near the midline) the bone run through the midline is wide where the laminae join (it reaches
     the articular processes) and narrow along the spinous process. A slab's junction = first row
     where that run is <= BAND (canal half width clamped to BAND_MM) for SP_PERSIST_MM after having
     been wider; cut = median junction over the slabs (>= SP_MIN_SLABS). Spinous = in every slab, the
     bone behind the cut, within BAND of the mirror axis, connected (inside the slab) to the midline;
     the articular processes beside it are separate pieces in a slab and stay arch. Shorter than
     SP_MIN_LEN_MM -> not found.
  5. Arch: the rest. Small loose pieces of a part (< FRAG_FRAC of its largest piece) are given to
     the part that touches them most.

Outputs (<out>):
    segmentations_nii/<scan>.nii.gz   part labels above (affine/header of the input mask)
    images_nii/<scan>.nii(.gz)        symlink to the input CT (nothing copied)
    components_log.csv                one row per scan
    vertebrae.csv                     one row per ground-truth vertebra: status, canal, part volumes
    qc/<scan>.png                     with --qc N / --only: mid-sagittal + axial slices with parts

Run from this folder:
    python components.py -s                         # VerSe on the DGX Spark -> Data/VerSe_components
    python components.py -s --dataset rsna          # RSNA2022 (agg_data) -> Data/RSNA2022_components
    python components.py -s --only sub-verse014 --qc 0   # one scan, QC figure, nothing else
    python components.py -c ...                     # cluster paths (CLUSTER_*), the default
Every run rewrites the outputs of the scans it processes (the CSVs only with a full run).
"""

import argparse
import csv
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from tqdm import tqdm

# ----------------------------------------------------------------------------------------------- paths
SPARK_DATA = '/home/rindoan/Documents/PhD/Data'
CLUSTER_DATA = '/vast/s222440401'          # edit to the cluster layout
PATHS = {
    'spark': {
        'verse': dict(images=f'{SPARK_DATA}/Verse/images_nii', masks=f'{SPARK_DATA}/Verse/segmentations_nii',
                      ts=f'{SPARK_DATA}/segmentation/validation/zero_shot/predictions',
                      out=f'{SPARK_DATA}/VerSe_components'),
        'rsna': dict(images=f'{SPARK_DATA}/segmentation/agg_data/images_nii',
                     masks=f'{SPARK_DATA}/segmentation/agg_data/segmentations_nii',
                     ts=f'{SPARK_DATA}/binary/ts_labels', out=f'{SPARK_DATA}/RSNA2022_components'),
    },
    'cluster': {
        'verse': dict(images=f'{CLUSTER_DATA}/Verse_validation/images_nii',
                      masks=f'{CLUSTER_DATA}/Verse_validation/segmentations_nii',
                      ts=f'{CLUSTER_DATA}/zero_shot_predictions', out=f'{CLUSTER_DATA}/VerSe_components'),
        'rsna': dict(images=f'{CLUSTER_DATA}/agg_data/images_nii', masks=f'{CLUSTER_DATA}/agg_data/segmentations_nii',
                     ts=f'{CLUSTER_DATA}/binary/ts_labels', out=f'{CLUSTER_DATA}/RSNA2022_components'),
    },
}
WORKERS = 10
MEM_BUDGET_GB = 60
BYTES_PER_VOXEL = 14          # peak RAM per voxel of one scan (int32 GT read + uint8 copies + TS)

# ----------------------------------------------------------------------------------------------- labels
BODY, ARCH, SPINOUS, IGNORE = 1, 2, 3, 255
PART_NAMES = {BODY: 'body', ARCH: 'arch', SPINOUS: 'spinous'}
NAMES = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
         **{i: f'L{i - 19}' for i in range(20, 25)}, 25: 'L6', 26: 'S1', 27: 'sacrum', 28: 'T13'}
DROP_LEVELS = (1, 2, 26, 27)  # C1, C2, S1, sacrum: not the body + arch + spinous layout
CERVICAL = range(3, 8)

# ----------------------------------------------------------------------------------------------- geometry
MARGIN_MM = 6.0               # crop margin around a vertebra
MIN_CANAL_MM2 = 60.0          # foramina transversaria ~20-40 mm2; cervical canal >= ~120, T/L ~150-300
MID_MM = 10.0                 # canal centre within this of the footprint's left-right middle
CLOSE_MM = [0.0, 1.0, 2.0, 3.0, 4.0]
COARSE_TH = np.arange(-60, 61, 6)   # sagittal tilt grid, degrees
COARSE_PH = np.arange(-30, 31, 6)   # coronal tilt grid, degrees
SYM_DEG = 25.0                # axial rotation searched for the mirror axis, degrees
SYM_OFF_MM = 4.0              # mirror axis offset from the canal centroid searched, mm
POST_MARGIN_MM = 1.0          # the posterior wall of the body stays with the body
WIDTH_MM = (22.0, 28.0)       # C3-C7: lateral limit of the body = canal width clamped to this
BODY_GAP_MM = 5.0             # T/L body width measured in rows this far in front of the canal and more
BODY_ROW_PCT = 75             # ... as this percentile of the per-row left / right extents
BODY_LAT_MARGIN_MM = 1.0      # ... plus this margin
BAND_MM = (8.0, 14.0)         # spinous band half width = canal half width clamped to this; also the
                              # width under which the midline run counts as spinous process
SLAB_MM = 1.5                 # slab thickness along the canal axis for the spinous search
SP_PERSIST_MM = 2.0           # the midline run must stay narrow this long from a slab's junction
SP_MIN_SLABS = 2              # slabs with a junction needed
SP_MID_TOL_MM = 2.0           # a spinous piece must reach this close to the mirror axis
SP_MIN_LEN_MM = 4.0           # shorter spinous process -> not found
FRAG_FRAC = 0.2               # loose pieces smaller than this share of a part's largest piece move
MIN_SHARE = {BODY: 0.15, ARCH: 0.10, SPINOUS: 0.01}   # part share of the vertebra, else dropped
MIN_SPINOUS_MM3 = 50.0

# ----------------------------------------------------------------------------------------------- TS ignore
TS_MIN_VOX = 500              # TotalSegmentator labels smaller than this are skipped
TS_ERODE = 2                  # thin (TS & GT-background) shells at GT borders are not ignored:
TS_MIN_CORE_VOX = 1000        # a piece needs >= this many voxels left after eroding TS_ERODE times
GROW_VOX = 2                  # ignore region grown this far into the GT background


# =============================================================================================== canal
def crop_slices(sel, spacing, margin_mm):
    idx = np.nonzero(sel)
    m = np.ceil(margin_mm / spacing).astype(int)
    return tuple(slice(max(0, int(a.min()) - k), min(n, int(a.max()) + k + 1))
                 for a, k, n in zip(idx, m, sel.shape))


def largest_component(m):
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(sizes.argmax())


def frame(th, ph):
    """Axis a, front-back direction v (+ posterior) and left-right direction u (+ image x) of the plane
    perpendicular to the axis with sagittal tilt th and coronal tilt ph (degrees); arrays are (z, y, x)
    = (superior -> inferior, anterior -> posterior, right -> left)."""
    t, p = np.deg2rad(th), np.deg2rad(ph)
    a = np.array([np.cos(t) * np.cos(p), np.sin(t) * np.cos(p), np.sin(p)])
    a /= np.linalg.norm(a)
    y = np.array([0.0, 1.0, 0.0])
    v = y - (y @ a) * a
    v /= np.linalg.norm(v)
    u = np.cross(a, v)
    return a, v, (u if u[2] >= 0 else -u)


def disk(r_px):
    yy, xx = np.mgrid[-r_px:r_px + 1, -r_px:r_px + 1]
    return (yy ** 2 + xx ** 2) <= r_px ** 2


def footprint(P, v, u, pix, close_mm=0.0):
    """Projected footprint raster (rows = v, cols = u) and its origin (u0, v0) in mm."""
    U, V = P @ u, P @ v
    pad = 4 + int(np.ceil(close_mm / pix))
    u0, v0 = U.min() - pad * pix, V.min() - pad * pix
    iu = np.floor((U - u0) / pix).astype(int)
    iv = np.floor((V - v0) / pix).astype(int)
    F = np.zeros((iv.max() + pad + 1, iu.max() + pad + 1), bool)
    F[iv, iu] = True
    F = ndi.binary_closing(F, structure=np.ones((3, 3), bool), border_value=0)
    if close_mm > 0:
        F = ndi.binary_closing(F, structure=disk(int(round(close_mm / pix))), border_value=0)
    return F, (u0, v0)


def canal_hole(F, pix):
    """The canal hole of a footprint, its area (mm2) and the number of holes."""
    H = ndi.binary_fill_holes(F) & ~F
    lab, n = ndi.label(H)
    if n == 0:
        return np.zeros_like(F), 0.0, 0
    idx = np.arange(1, n + 1)
    sizes = ndi.sum(H, lab, idx) * pix ** 2
    cols = np.flatnonzero(F.any(0))
    mid = 0.5 * (cols.min() + cols.max())
    cu = np.array(ndi.center_of_mass(H, lab, idx)).reshape(-1, 2)[:, 1]
    ok = (sizes >= MIN_CANAL_MM2) & (np.abs(cu - mid) * pix <= MID_MM)
    if not ok.any():
        return np.zeros_like(F), 0.0, n
    k = int(np.argmax(np.where(ok, sizes, -1)))
    return lab == k + 1, float(sizes[k]), n


def search_axis(P, pix, close_mm):
    def best_of(ths, phs):
        best = (0.0, 0.0, 0.0)
        for th in ths:
            for ph in phs:
                _, v, u = frame(th, ph)
                _, area, _ = canal_hole(footprint(P, v, u, pix, close_mm)[0], pix)
                if area > best[0]:
                    best = (area, float(th), float(ph))
        return best
    area, th, ph = best_of(COARSE_TH, COARSE_PH)
    if area <= 0:
        return 0.0, 0.0, 0.0
    return best_of(np.arange(th - 6, th + 6.1, 2), np.arange(ph - 6, ph + 6.1, 2))


def find_canal(P, pix):
    for close_mm in CLOSE_MM:
        area, th, ph = search_axis(P, pix, close_mm)
        if area > 0:
            a, v, u = frame(th, ph)
            F, (u0, v0) = footprint(P, v, u, pix, close_mm)
            H, area, n_holes = canal_hole(F, pix)
            return {'ok': True, 'th': th, 'ph': ph, 'area_mm2': area, 'close_mm': close_mm, 'a': a, 'v': v,
                    'u': u, 'F': F, 'H': H, 'u0': u0, 'v0': v0, 'n_holes': n_holes}
    return {'ok': False}


# =============================================================================================== split
def symmetry(F, H, pix):
    """Mirror axis of the footprint: angle psi (deg, of the front-back axis from v) and offset (px)
    through the canal centroid that maximise the share of footprint pixels whose mirror image is
    footprint too."""
    cv, cu = ndi.center_of_mass(H)
    vv, uu = np.nonzero(F)
    off_px = SYM_OFF_MM / pix
    best = (-1.0, 0.0, 0.0)
    for psi in np.arange(-SYM_DEG, SYM_DEG + 0.1, 1.0):
        r = np.deg2rad(psi)
        s0 = (uu - cu) * np.cos(r) - (vv - cv) * np.sin(r)
        for off in np.arange(-off_px, off_px + 0.01, 1.0):
            s = s0 - off
            iu = np.round(uu - 2 * s * np.cos(r)).astype(int)
            iv = np.round(vv + 2 * s * np.sin(r)).astype(int)
            ok = (iu >= 0) & (iu < F.shape[1]) & (iv >= 0) & (iv < F.shape[0])
            score = F[iv[ok], iu[ok]].sum() / len(uu)
            if score > best[0]:
                best = (float(score), float(psi), float(off))
    return best


def rotate(U, V, fr):
    """Raster coordinates (pixels) -> (u', v') about the canal centroid, v' along the mirror axis."""
    du, dv = U - fr['cu'], V - fr['cv']
    return du * fr['cos'] - dv * fr['sin'], du * fr['sin'] + dv * fr['cos']


def split_frame(c, level, pix):
    """Body front line and lateral limits, canal back and spinous band, in the rotated footprint frame
    (pixels; u' = left-right about the canal centroid with the mirror axis at u' = off, v' = front-back)."""
    H, F = c['H'], c['F']
    score, psi, off = symmetry(F, H, pix)
    cv, cu = ndi.center_of_mass(H)
    r = np.deg2rad(psi)
    fr = {'cu': float(cu), 'cv': float(cv), 'psi': psi, 'cos': float(np.cos(r)), 'sin': float(np.sin(r)),
          'sym_score': score, 'off': off}
    hv, hu = np.nonzero(H)
    up, vp = rotate(hu, hv, fr)
    col = np.round(up).astype(int)
    cols = np.unique(col)
    lo, hi = cols.min(), cols.max()
    w = hi - lo + 1
    cen = cols[(cols >= lo + 0.2 * w) & (cols <= hi - 0.2 * w)]
    fr['vf'] = float(np.median([vp[col == j].min() for j in cen]))       # canal front edge
    width_mm = float((up.max() - up.min() + 1) * pix)
    fr['canal_width_mm'] = width_mm
    fr['u_lo'], fr['u_hi'] = -np.inf, np.inf
    if level in CERVICAL:                                                 # canal_split.py lateral limits
        half_lo, half_hi = 0.5 * WIDTH_MM[0] / pix, 0.5 * WIDTH_MM[1] / pix
        dl = float(np.clip(off - (up.min() - 0.5), half_lo, half_hi))
        dr = float(np.clip((up.max() + 0.5) - off, half_lo, half_hi))
        fr['u_lo'], fr['u_hi'] = off - dl, off + dr
    band = float(np.clip(0.5 * width_mm, *BAND_MM)) / pix
    fr['band_mm'] = band * pix
    in_band_hole = np.abs(up - off) <= band
    fr['vb'] = float(vp[in_band_hole].max()) if in_band_hole.any() else float(vp.max())   # canal back
    return fr


def canal_coords(Pmm, c, fr, pix):
    """Points (mm, crop frame) -> (u', v') in pixels of the rotated footprint frame and position along
    the canal axis (mm)."""
    U = (Pmm @ c['u'] - c['u0']) / pix - 0.5        # pixel-centre coordinates of the footprint raster
    V = (Pmm @ c['v'] - c['v0']) / pix - 0.5
    up, vp = rotate(U, V, fr)
    return up, vp, Pmm @ c['a']


def spinous_points(up, vp, ax, fr, pix):
    """Spinous process of the points behind the canal, slab by slab along the canal axis.
    In a slab (a plane across the canal axis) the bone run through the midline behind the canal is
    wide where the laminae join (it reaches the articular processes) and narrow along the spinous
    process. Junction of a slab = first row behind the canal where that run is <= the band width
    for SP_PERSIST_MM after having been wider; cut = median junction over the slabs. Spinous = in
    every slab, the bone behind the cut, inside the band, connected (in the slab) to the midline;
    the articular processes beside it are separate in the slab, so they stay arch.
    Returns (bool per point or None, info)."""
    info = {}
    iu = np.round(up - fr['off']).astype(int)         # 0 = mirror axis
    iv = np.round(vp - fr['vb']).astype(int)          # 0 = canal back
    behind = iv >= 1
    if behind.sum() < 50:
        return None, info
    ia = np.floor((ax - ax[behind].min()) / SLAB_MM).astype(int)
    a_, v_, u_ = ia[behind], iv[behind], iu[behind]
    u_min = int(u_.min())
    mid = -u_min
    G = np.zeros((a_.max() + 1, v_.max() + 2, u_.max() - u_min + 1), bool)
    G[a_, v_, u_ - u_min] = True
    G = ndi.binary_closing(G, structure=np.ones((1, 3, 3), bool), border_value=0)
    # runs along u' (left-right) in every slab row; width of the run through the midline
    row_st = np.zeros((3, 3, 3), bool)
    row_st[1, 1, :] = True
    runs, _ = ndi.label(G, structure=row_st)
    sizes = np.bincount(runs.ravel())
    sizes[0] = 0
    lab_mid = np.zeros(G.shape[:2], np.int64)
    for o in (0, -1, 1, -2, 2):
        j = mid + o
        if 0 <= j < G.shape[2]:
            lab_mid = np.where(lab_mid == 0, runs[:, :, j], lab_mid)
    width = sizes[lab_mid] * pix                       # (slab, row) mm
    thr = fr['band_mm']
    narrow = (width > 0) & (width <= thr)
    wide = width > thr
    persist = max(1, int(round(SP_PERSIST_MM / pix)))
    junctions = []
    for s_ in range(G.shape[0]):
        seen = np.cumsum(wide[s_]) > 0
        for r0 in range(1, G.shape[1] - persist + 1):
            if seen[r0 - 1] and narrow[s_, r0:r0 + persist].all():
                junctions.append(r0)
                break
    info['sp_slabs'] = len(junctions)
    if len(junctions) < SP_MIN_SLABS:
        return None, info
    cut = int(np.round(np.median(junctions)))
    info['sp_cut_mm'] = cut * pix
    band_px = int(round(fr['band_mm'] / pix))
    cols = np.arange(G.shape[2]) - mid
    R = G.copy()
    R[:, :cut] = False
    R[:, :, np.abs(cols) > band_px] = False
    plane_st = np.zeros((3, 3, 3), bool)
    plane_st[1] = True
    comp, n = ndi.label(R, structure=plane_st)
    if n == 0:
        return None, info
    tol = int(np.ceil(SP_MID_TOL_MM / pix))
    touch = np.unique(comp[:, :, max(0, mid - tol):mid + tol + 1])
    touch = touch[touch > 0]
    S = np.isin(comp, touch)
    if not S.any():
        return None, info
    rows = np.flatnonzero(S.any((0, 2)))
    info['sp_len_mm'] = float((rows.max() - cut + 1) * pix)
    if info['sp_len_mm'] < SP_MIN_LEN_MM:
        return None, info
    out = np.zeros(len(up), bool)
    out[np.flatnonzero(behind)] = S[a_, v_, u_ - u_min]
    return out, info


def body_limits(up, vp, ax, fr, pix):
    """T / L lateral limits of the body (u' pixels): slab by slab along the canal axis, the bone run
    through the midline in every row more than BODY_GAP_MM in front of the canal (no pedicle there);
    limits = BODY_ROW_PCT percentile of the runs' left / right ends + BODY_LAT_MARGIN_MM. The
    transverse processes widen only the few slabs at their height, so they do not move the limits."""
    sel = vp < fr['vf'] - BODY_GAP_MM / pix
    if sel.sum() < 50:
        return -np.inf, np.inf
    iu = np.round(up[sel] - fr['off']).astype(int)
    iv = np.round(vp[sel] - vp[sel].min()).astype(int)
    ia = np.floor((ax[sel] - ax[sel].min()) / SLAB_MM).astype(int)
    u_min = int(iu.min())
    mid = -u_min
    G = np.zeros((ia.max() + 1, iv.max() + 1, iu.max() - u_min + 1), bool)
    G[ia, iv, iu - u_min] = True
    G = ndi.binary_closing(G, structure=np.ones((1, 3, 3), bool), border_value=0)
    row_st = np.zeros((3, 3, 3), bool)
    row_st[1, 1, :] = True
    runs, n = ndi.label(G, structure=row_st)
    if n == 0:
        return -np.inf, np.inf
    lab_mid = np.zeros(G.shape[:2], np.int64)
    for o in (0, -1, 1, -2, 2, -3, 3):
        j = mid + o
        if 0 <= j < G.shape[2]:
            lab_mid = np.where(lab_mid == 0, runs[:, :, j], lab_mid)
    labs = np.unique(lab_mid[lab_mid > 0])
    if len(labs) < 10:
        return -np.inf, np.inf
    cols = np.nonzero(runs)
    lab_of = runs[cols]
    left = ndi.minimum(cols[2], lab_of, labs)
    right = ndi.maximum(cols[2], lab_of, labs)
    m = BODY_LAT_MARGIN_MM / pix
    lo = float(np.percentile(left, 100 - BODY_ROW_PCT)) - mid + fr['off'] - m
    hi = float(np.percentile(right, BODY_ROW_PCT)) - mid + fr['off'] + m
    return lo, hi


def label_points(Pmm, c, fr, level, pix):
    """Part (BODY / ARCH / SPINOUS) of points in mm (crop frame), and info; None if the spinous
    process is not found."""
    up, vp, ax = canal_coords(Pmm, c, fr, pix)
    u_lo, u_hi = (fr['u_lo'], fr['u_hi']) if level in CERVICAL else body_limits(up, vp, ax, fr, pix)
    info = {'body_width_mm': float((u_hi - u_lo) * pix) if np.isfinite(u_hi - u_lo) else np.nan}
    body = (vp < fr['vf'] + POST_MARGIN_MM / pix) & (up >= u_lo) & (up <= u_hi)
    sp, sp_info = spinous_points(up, vp, ax, fr, pix)
    info.update(sp_info)
    if sp is None:
        return None, info
    part = np.full(len(Pmm), ARCH, np.uint8)
    part[body] = BODY
    part[sp & ~body] = SPINOUS
    return part, info


def tidy_parts(part_vol, mask):
    """Move loose pieces of a part (< FRAG_FRAC of its largest piece) to the part touching them most."""
    st = np.ones((3, 3, 3), bool)
    for k in (BODY, ARCH, SPINOUS):
        lab, n = ndi.label(part_vol == k, structure=st)
        if n <= 1:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        keep = sizes.max() * FRAG_FRAC
        for i in np.flatnonzero(sizes < keep) + 1:
            piece = lab == i
            ring = ndi.binary_dilation(piece, structure=st) & ~piece & mask
            nb = part_vol[ring]
            nb = nb[(nb != k) & (nb > 0)]
            if len(nb):
                part_vol[piece] = np.bincount(nb).argmax()
    return part_vol


def split_vertebra(gt, level, spacing):
    """Parts of one vertebra: (status, part volume in its crop, crop slices, info)."""
    sel = gt == level
    sl = crop_slices(sel, spacing, MARGIN_MM)
    Mall = gt[sl] == level
    M = largest_component(Mall)
    pix = float(spacing.mean())
    P = np.argwhere(M) * spacing
    c = find_canal(P, pix)
    if not c['ok']:
        return 'no_canal', None, sl, {}
    fr = split_frame(c, level, pix)
    info = {'canal_mm2': c['area_mm2'], 'th': c['th'], 'ph': c['ph'], 'close_mm': c['close_mm'],
            'sym_score': fr['sym_score'], 'canal_width_mm': fr['canal_width_mm'], 'band_mm': fr['band_mm']}
    idx = np.argwhere(Mall)
    lab, sp_info = label_points(idx * spacing, c, fr, level, pix)
    info.update(sp_info)
    if lab is None:
        return 'no_spinous', None, sl, info
    part = np.zeros(Mall.shape, np.uint8)
    part[tuple(idx.T)] = lab
    part = tidy_parts(part, Mall)
    vox_ml = float(np.prod(spacing)) / 1000.0
    n = {k: int((part == k).sum()) for k in PART_NAMES}
    total = sum(n.values())
    for k, name in PART_NAMES.items():
        info[f'{name}_ml'] = n[k] * vox_ml
        info[f'{name}_share'] = n[k] / total
    # orientation check: body in front of (smaller axis 1 than) the spinous process
    if n[BODY] and n[SPINOUS]:
        yb = np.argwhere(part == BODY)[:, 1].mean()
        ys = np.argwhere(part == SPINOUS)[:, 1].mean()
        if yb >= ys:
            return 'orientation_check_failed', None, sl, info
    for k, name in PART_NAMES.items():
        if n[k] / total < MIN_SHARE[k]:
            return f'small_{name}', None, sl, info
    if n[SPINOUS] * vox_ml * 1000 < MIN_SPINOUS_MM3:
        return 'small_spinous', None, sl, info
    return 'kept', part, sl, info


# =============================================================================================== scans
def find_file(folder, scan):
    for ext in ('.nii.gz', '.nii'):
        p = os.path.join(folder, scan + ext)
        if os.path.exists(p):
            return p
    return None


def scan_ids(folder):
    out = []
    for f in sorted(os.listdir(folder)):
        if f.endswith('.tmp.nii.gz'):
            continue
        for ext in ('.nii.gz', '.nii'):
            if f.endswith(ext):
                out.append(f[:-len(ext)])
                break
    return out


def ts_ignore(ts, gt_fg, out):
    """Mark bone segmented by TotalSegmentator where the ground truth has none (thick pieces only)."""
    n_vox = 0
    st = np.ones((3, 3, 3), bool)
    for lab, box in enumerate(ndi.find_objects(ts), 1):
        if box is None:
            continue
        box = tuple(slice(max(0, s.start - GROW_VOX - 1), min(n, s.stop + GROW_VOX + 1))
                    for s, n in zip(box, ts.shape))
        m = ts[box] == lab
        if m.sum() < TS_MIN_VOX:
            continue
        R = m & ~gt_fg[box]
        core = ndi.binary_erosion(R, structure=st, iterations=TS_ERODE)
        if core.sum() < TS_MIN_CORE_VOX:
            continue
        cl, nc = ndi.label(core, structure=st)
        sizes = np.bincount(cl.ravel())
        sizes[0] = 0
        seeds = np.isin(cl, np.flatnonzero(sizes >= TS_MIN_CORE_VOX))
        if not seeds.any():
            continue
        region = ndi.binary_propagation(seeds, structure=st, mask=R)
        region = ndi.binary_dilation(region, structure=st, iterations=GROW_VOX)
        o = out[box]
        put = region & (o == 0) & ~gt_fg[box]
        o[put] = IGNORE
        n_vox += int(put.sum())
    return n_vox


def process_scan(job):
    t0 = time.time()
    scan, paths, qc = job['scan'], job['paths'], job['qc']
    row = {'scan': scan, 'status': 'success', 'error': ''}
    verts = []
    try:
        m_img = nib.load(job['mask'])
        gt = np.asarray(m_img.dataobj)
        gt = (np.rint(gt) if gt.dtype.kind == 'f' else gt)
        if gt.max() > 254:
            raise ValueError(f'label {gt.max()} > 254')
        gt = gt.astype(np.uint8)
        spacing = np.array(m_img.header.get_zooms()[:3], np.float64)
        out = np.zeros(gt.shape, np.uint8)
        vox_ml = float(np.prod(spacing)) / 1000.0
        dropped = []
        for level, box in enumerate(ndi.find_objects(gt), 1):
            if box is None:
                continue
            rec = {'scan': scan, 'label': level, 'level': NAMES.get(level, str(level))}
            sel_box = gt[box] == level
            rec['voxels'] = int(sel_box.sum())
            # cut at the top / bottom slice = partly scanned vertebra -> ignored; a cut at the side or
            # front / back is cut in the CT too, so the visible bone is labelled (flagged fov_side)
            touches = box[0].start == 0 or box[0].stop == gt.shape[0]
            rec['fov_side'] = any(s.start == 0 or s.stop == n for s, n in zip(box[1:], gt.shape[1:]))
            if level in DROP_LEVELS:
                status, part, sl, info = 'level_dropped', None, None, {}
            elif touches:
                status, part, sl, info = 'cut_by_fov', None, None, {}
            else:
                status, part, sl, info = split_vertebra(gt, level, spacing)
            rec['status'] = status
            rec['_z'] = int(round(np.argwhere(sel_box)[:, 0].mean())) + box[0].start
            rec.update(info)
            if status == 'kept':
                o = out[sl]
                o[part > 0] = part[part > 0]
            else:
                o = out[box]
                o[sel_box] = IGNORE
                dropped.append(f'{rec["level"]}:{status}')
            verts.append(rec)
        ts_path = find_file(paths['ts'], scan) if paths.get('ts') else None
        row['ts_used'] = ts_path is not None
        row['ts_ignore_ml'] = 0.0
        if ts_path is not None:
            ts = np.asarray(nib.load(ts_path).dataobj)
            ts = (np.rint(ts) if ts.dtype.kind == 'f' else ts).astype(np.uint8)
            if ts.shape != gt.shape:
                raise ValueError(f'TotalSegmentator shape {ts.shape} != mask {gt.shape}')
            row['ts_ignore_ml'] = ts_ignore(ts, gt > 0, out) * vox_ml
            del ts
        os.makedirs(os.path.join(paths['out'], 'segmentations_nii'), exist_ok=True)
        img = nib.Nifti1Image(out, m_img.affine, header=m_img.header)
        img.set_data_dtype(np.uint8)
        img.header.set_slope_inter(1, 0)
        tmp = os.path.join(paths['out'], 'segmentations_nii', scan + '.tmp.nii.gz')
        nib.save(img, tmp)
        os.replace(tmp, os.path.join(paths['out'], 'segmentations_nii', scan + '.nii.gz'))
        link_image(job['image'], paths['out'], scan)
        counts = np.bincount(out.ravel(), minlength=256)
        row.update({'shape': 'x'.join(map(str, gt.shape)),
                    'n_vertebrae': len(verts), 'n_kept': sum(v['status'] == 'kept' for v in verts),
                    'kept': ' '.join(v['level'] for v in verts if v['status'] == 'kept'),
                    'dropped': ' '.join(dropped),
                    'body_ml': counts[BODY] * vox_ml, 'arch_ml': counts[ARCH] * vox_ml,
                    'spinous_ml': counts[SPINOUS] * vox_ml, 'ignore_ml': counts[IGNORE] * vox_ml})
        if qc:
            qc_figure(job['image'], out, verts, os.path.join(paths['out'], 'qc', scan + '.png'), scan)
    except Exception as e:  # noqa: BLE001 -- one bad scan must not stop the run
        row['status'] = 'failed'
        row['error'] = f'{type(e).__name__}: {e}'
        traceback.print_exc()
    row['seconds'] = round(time.time() - t0, 1)
    return row, verts


def link_image(src, out_dir, scan):
    d = os.path.join(out_dir, 'images_nii')
    os.makedirs(d, exist_ok=True)
    ext = '.nii.gz' if src.endswith('.nii.gz') else '.nii'
    dst = os.path.join(d, scan + ext)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


# =============================================================================================== QC
QC_RGB = {BODY: (230, 120, 40), ARCH: (70, 130, 255), SPINOUS: (60, 200, 90), IGNORE: (150, 150, 150)}


def qc_figure(image_path, out, verts, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ct = np.asarray(nib.load(image_path).dataobj, dtype=np.float32)
    lut = np.zeros((256, 3), np.float32)
    for k, rgb in QC_RGB.items():
        lut[k] = rgb

    def show(ax, c2, o2, t):
        g = np.clip((c2 + 200.0) / 1200.0, 0, 1)[..., None] * 255 * np.ones(3)
        m = o2 > 0
        g[m] = 0.45 * g[m] + 0.55 * lut[o2[m]]
        ax.imshow(g.astype(np.uint8), interpolation='nearest')
        ax.set_title(t, fontsize=8)
        ax.axis('off')

    sp = np.argwhere(out == SPINOUS)
    if len(sp) == 0:
        return
    x_mid = int(np.median(sp[:, 2]))
    kept = [v for v in verts if v['status'] == 'kept']
    pick = kept if len(kept) <= 6 else [kept[i] for i in np.linspace(0, len(kept) - 1, 6).round().astype(int)]
    fig = plt.figure(figsize=(4 + 3.4 * len(pick), 9))
    gs = fig.add_gridspec(1, 1 + len(pick), width_ratios=[1.6] + [1] * len(pick))
    show(fig.add_subplot(gs[0]), ct[:, :, x_mid], out[:, :, x_mid], f'{title}\nsagittal x={x_mid}')
    for i, v in enumerate(pick, 1):
        show(fig.add_subplot(gs[i]), ct[v['_z']], out[v['_z']], f'{v["level"]} axial z={v["_z"]}')
    fig.suptitle('orange body | blue arch | green spinous | grey ignore', fontsize=9)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)


# =============================================================================================== main
LOG_FIELDS = ['scan', 'status', 'error', 'shape', 'n_vertebrae', 'n_kept', 'kept', 'dropped', 'ts_used',
              'ts_ignore_ml', 'body_ml', 'arch_ml', 'spinous_ml', 'ignore_ml', 'seconds']
VERT_FIELDS = ['scan', 'label', 'level', 'status', 'fov_side', 'voxels', 'canal_mm2', 'th', 'ph', 'close_mm', 'sym_score',
               'canal_width_mm', 'body_width_mm', 'band_mm', 'sp_slabs', 'sp_cut_mm', 'sp_len_mm', 'body_ml', 'arch_ml', 'spinous_ml', 'body_share',
               'arch_share', 'spinous_share']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true', help='cluster paths (CLUSTER_*); the default')
    loc.add_argument('-s', '--spark', action='store_true', help='DGX Spark paths (SPARK_*)')
    p.add_argument('--dataset', choices=('verse', 'rsna'), default='verse')
    p.add_argument('--only', default='', help='comma-separated scans; their CSV rows go to *_only.csv')
    p.add_argument('--qc', type=int, default=20, help='QC figures for this many random scans (+ all --only)')
    p.add_argument('--workers', type=int, default=WORKERS)
    a = p.parse_args()
    a.paths = PATHS['spark' if a.spark else 'cluster'][a.dataset]
    return a


def write_csv(path, fields, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4g}' if isinstance(v, float) else v) for k, v in r.items()})


def main():
    a = parse_args()
    paths = a.paths
    scans = scan_ids(paths['masks'])
    if a.only:
        want = a.only.split(',')
        missing = [s for s in want if s not in scans]
        if missing:
            raise SystemExit(f'not in {paths["masks"]}: {missing}')
        scans = want
    rng = np.random.default_rng(0)
    qc_set = set(scans) if a.only else set(rng.choice(scans, size=min(a.qc, len(scans)), replace=False).tolist())
    jobs = []
    for s in scans:
        img = find_file(paths['images'], s)
        msk = find_file(paths['masks'], s)
        if img is None:
            raise SystemExit(f'no image for {s} in {paths["images"]}')
        n_vox = int(np.prod(nib.load(msk).shape[:3]))
        jobs.append({'scan': s, 'image': img, 'mask': msk, 'paths': paths, 'qc': s in qc_set,
                     'est_gb': n_vox * BYTES_PER_VOXEL / 1e9})
    n_ts = sum(find_file(paths['ts'], s) is not None for s in scans) if os.path.isdir(paths['ts']) else 0
    os.makedirs(paths['out'], exist_ok=True)
    print(f'{a.dataset}: {len(jobs)} scans, {paths["masks"]} -> {paths["out"]}')
    print(f'TotalSegmentator predictions for the ignore step: {n_ts}/{len(jobs)} ({paths["ts"]})')
    print(f'QC figures: {len(qc_set)}; up to {a.workers} scans within {MEM_BUDGET_GB} GB')

    rows, verts = [], []
    pending = sorted(jobs, key=lambda j: -j['est_gb'])
    running = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool, tqdm(total=len(jobs), desc='scans') as bar:
        while pending or running:
            i = 0
            while i < len(pending) and len(running) < a.workers:
                if not running or sum(running.values()) + pending[i]['est_gb'] <= MEM_BUDGET_GB:
                    j = pending.pop(i)
                    running[pool.submit(process_scan, j)] = j['est_gb']
                else:
                    i += 1
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                running.pop(f)
                r, v = f.result()
                rows.append(r)
                verts.extend(v)
                bar.update(1)
                if r['status'] != 'success':
                    tqdm.write(f'FAILED {r["scan"]}: {r["error"]}')

    rows.sort(key=lambda r: r['scan'])
    verts.sort(key=lambda r: (r['scan'], r['label']))
    suffix = '_only' if a.only else ''
    write_csv(os.path.join(paths['out'], f'components_log{suffix}.csv'), LOG_FIELDS, rows)
    write_csv(os.path.join(paths['out'], f'vertebrae{suffix}.csv'), VERT_FIELDS, verts)
    st = {}
    for v in verts:
        st[v['status']] = st.get(v['status'], 0) + 1
    print(f'scans: {sum(r["status"] == "success" for r in rows)}/{len(rows)} ok; vertebrae: '
          + ', '.join(f'{k} {n}' for k, n in sorted(st.items(), key=lambda t: -t[1])))


if __name__ == '__main__':
    main()
