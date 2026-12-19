"""SLoRD's shape geometry (You et al., IEEE JBHI 2025, Sec. III-B): spherical centroids (Eq. 6), contour
descriptors rho on a 5-degree angle grid (Eq. 1-2), the low-rank basis (Eq. 3-5), and the filled volume of a
predicted contour (Sec. III-D, "mesh & volume filling").

Coordinates: voxel indices of the (I, P, L) arrays (axis 0 superior -> inferior, axis 1 anterior -> posterior, axis 2
right -> left); the paper's (z, y, x) = (axis 0, axis 1, axis 2). Angles as the paper: phi = angle between the radial
vector and z+ (0 .. 180 degrees, J = 37 values), theta = angle of its projection in the x-y plane from x+ (0 .. 355
degrees, I = 72 values); rho = [rho(theta_1, phi_1 .. phi_J), ..., rho(theta_I, ...)], N = I * J = 2664.
The SLoRD grid is 1 mm isotropic, so voxel units = mm there.

Choices the paper leaves open (README):
  - rho(direction) = the farthest point of the mask along the ray from the centroid (the paper: "the maximum distance
    at the same angle"), found by ray casting in RAY_STEP steps (+ half a voxel: the surface), instead of the code's
    binning of boundary voxels by angle (that leaves empty bins it then fills by search),
  - the filled volume of a contour: every voxel whose distance from the centre is at most the contour radius in its
    direction (bilinear in theta, phi). The contour is star-shaped around its centre, so this is the volume the
    paper's marching cubes + voxelisation of the contour mesh encloses.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist

STEP_DEG = 5
N_THETA = 360 // STEP_DEG                   # I = 72
N_PHI = 180 // STEP_DEG + 1                 # J = 37
N_DIR = N_THETA * N_PHI                     # N = 2664
LAMBDA = 0.005                              # Eq. 6
R0 = float(np.sqrt(3 * 10.0 ** 2))          # the code's descriptor scale (max_dist of a 20 mm cube) before the SVD
RAY_STEP = 0.25                             # voxels
R_MAX = 90.0                                # voxels (= mm at 1 mm): longer than any vertebra radius


def directions():
    """(N_DIR, 3) unit vectors (axis 0, 1, 2) of the angle grid, theta-major as Eq. 1."""
    th = np.deg2rad(np.arange(N_THETA) * STEP_DEG)
    ph = np.deg2rad(np.arange(N_PHI) * STEP_DEG)
    T, P = np.meshgrid(th, ph, indexing='ij')
    return np.stack([np.cos(P), np.sin(P) * np.sin(T), np.sin(P) * np.cos(T)], -1).reshape(-1, 3)


DIRS = directions()


def outer_boundary(mask):
    """B = F(M) \\ M (Eq. 6): dilation with the 6-neighbourhood minus the mask -> (n, 3) int coordinates."""
    return np.argwhere(ndimage.binary_dilation(mask) & ~mask)


def spherical_centroid(mask, lam=LAMBDA, n_boundary=3000, seed=0):
    """Eq. 6: the mask voxel c minimising mean_b |c - b| + lam * |c - delta| over the outer boundary B, delta = the
    boundary point with the largest axis-1 index (the most posterior one: the spinous process). Searched on every
    second voxel of the mask, then on every voxel within 2 voxels of that optimum (the mean distance is convex);
    the mean over B is estimated on n_boundary random boundary points. -> float (3,) in mask coordinates."""
    b = outer_boundary(mask).astype(np.float64)
    delta = b[np.argmax(b[:, 1])]
    if len(b) > n_boundary:
        b = b[np.random.default_rng(seed).choice(len(b), n_boundary, replace=False)]

    def best(cand):
        f = np.concatenate([cdist(c, b).mean(1) + lam * np.linalg.norm(c - delta, axis=1)
                            for c in np.array_split(cand, max(1, len(cand) // 4096))])
        return cand[np.argmin(f)]

    pts = np.argwhere(mask)
    coarse = pts[(pts % 2 == 0).all(1)]
    c0 = best((coarse if len(coarse) else pts).astype(np.float64))
    near = pts[(np.abs(pts - c0) <= 2).all(1)].astype(np.float64)
    return best(near)


def descriptor(mask, center, r_max=R_MAX, step=RAY_STEP):
    """rho (N_DIR,) of Eq. 1: per direction the farthest distance from center at which the ray is inside the mask
    (nearest-voxel lookups every `step` voxels) + 0.5 voxel (the surface of that voxel)."""
    t = np.arange(0.0, r_max + step, step)
    pts = np.rint(center[None, None, :] + DIRS[:, None, :] * t[None, :, None]).astype(np.int64)   # (N, T, 3)
    ok = np.ones(pts.shape[:2], bool)
    for a in range(3):
        ok &= (pts[..., a] >= 0) & (pts[..., a] < mask.shape[a])
    inside = np.zeros(pts.shape[:2], bool)
    p = pts[ok]
    inside[ok] = mask[p[:, 0], p[:, 1], p[:, 2]]
    any_in = inside.any(1)
    last = inside.shape[1] - 1 - np.argmax(inside[:, ::-1], axis=1)
    return np.where(any_in, t[last] + 0.5, 0.5).astype(np.float32)


def vertebra_geometry(labels, value, box, seed=0, n_points=4000):
    """Everything SLoRD needs of the vertebra labels == value (1 mm grid; box = its ndimage.find_objects slices):
    centre of mass, extents (bounding box size, voxels = mm), spherical centroid, rho, and n_points outer boundary
    points (random, without replacement; repeated when there are fewer). Coordinates in the labels array."""
    ext = np.array([s.stop - s.start for s in box], np.float64)
    sl = tuple(slice(max(0, s.start - 2), min(n, s.stop + 2)) for s, n in zip(box, labels.shape))
    off = np.array([s.start for s in sl], np.float64)
    m = labels[sl] == value
    com = np.array(ndimage.center_of_mass(m)) + off
    cs_local = spherical_centroid(m, seed=seed)
    rho = descriptor(m, cs_local)
    b = outer_boundary(m)
    if len(b) > n_points:
        b = b[np.random.default_rng(seed + 1).choice(len(b), n_points, replace=False)]
    elif len(b) < n_points:          # tiny masks: repeat points (the loss takes a minimum over them)
        b = b[np.resize(np.arange(len(b)), n_points)]
    return dict(com=com.astype(np.float32), ext=ext.astype(np.float32), cs=(cs_local + off).astype(np.float32),
                rho=rho, bnd=(b + off).astype(np.float32))


# ----------------------------------------------------------------------------------------------- low-rank basis
def fit_basis(rhos, k):
    """SVD of M = [rho_1 .. rho_L] / R0 (N x L; Eq. 3): -> U(k) (N x k), the singular values, and the mean and
    standard deviation of the coefficients C = U(k)^T M of the training vertebrae (the network predicts
    (C - mean) / std: the coefficient dimensions differ in magnitude by orders, Sec. III-C)."""
    M = (np.asarray(rhos, np.float64) / R0).T
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    Uk = U[:, :k]
    Cf = Uk.T @ M
    return dict(U=Uk.astype(np.float32), S=S.astype(np.float32), coef_mean=Cf.mean(1).astype(np.float32),
                coef_std=np.maximum(Cf.std(1), 1e-6).astype(np.float32))


def rho_from_coef(coef_n, basis):
    """Normalised coefficients (..., k) -> rho (..., N) in voxels (numpy)."""
    c = coef_n * basis['coef_std'] + basis['coef_mean']
    return (c @ basis['U'].T) * R0


# ----------------------------------------------------------------------------------------------- filled volume
def fill(center, rho, shape, spacing):
    """The filled volume of a contour on a grid with voxel size `spacing` (mm): center in that grid's voxel
    coordinates, rho (N_DIR,) in mm. -> (slices, inside (bool), normalised radius r / rho (float32)) within the
    bounding box of the contour, or None when the box is outside the grid."""
    rho = np.maximum(np.asarray(rho, np.float64), 0.0)
    rmax = rho.max() / spacing + 1
    lo = np.maximum(np.floor(center - rmax).astype(int), 0)
    hi = np.minimum(np.ceil(center + rmax).astype(int) + 1, shape)
    if (hi <= lo).any():
        return None
    g = np.meshgrid(*[np.arange(a, b, dtype=np.float32) for a, b in zip(lo, hi)], indexing='ij')
    v = [(g[a] - np.float32(center[a])) * np.float32(spacing) for a in range(3)]
    r = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    ph = np.degrees(np.arccos(np.clip(v[0] / np.maximum(r, 1e-6), -1, 1))) / STEP_DEG      # 0 .. 36
    th = (np.degrees(np.arctan2(v[1], v[2])) % 360.0) / STEP_DEG                          # 0 .. 72
    del v, g
    grid = rho.reshape(N_THETA, N_PHI).astype(np.float32)
    t0 = np.floor(th).astype(np.int32) % N_THETA
    t1 = (t0 + 1) % N_THETA
    wt = (th - np.floor(th)).astype(np.float32)
    p0 = np.clip(np.floor(ph).astype(np.int32), 0, N_PHI - 1)
    p1 = np.minimum(p0 + 1, N_PHI - 1)
    wp = np.clip(ph - p0, 0, 1).astype(np.float32)
    rad = ((grid[t0, p0] * (1 - wt) + grid[t1, p0] * wt) * (1 - wp) +
           (grid[t0, p1] * (1 - wt) + grid[t1, p1] * wt) * wp)
    nr = r / np.maximum(rad, 1e-3)
    return tuple(slice(a, b) for a, b in zip(lo, hi)), nr <= 1.0, nr.astype(np.float32)
