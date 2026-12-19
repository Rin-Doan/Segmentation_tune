"""Sagittal + coronal views of the lower spine (GT vertebrae + TotalSegmentator S1 / sacrum) for chosen VerSe scans.
Layout of the arrays: (I, P, L) = axis 0 superior -> inferior, axis 1 anterior -> posterior, axis 2 right -> left."""
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

D = '/home/rindoan/Documents/PhD/Data'
OUT = sys.argv[1]
SCANS = sys.argv[2:]
os.makedirs(OUT, exist_ok=True)
TS_L5, TS_S1, TS_SAC = 24, 26, 27


def name(l):
    return {28: 'T13'}.get(l, f'C{l}' if l <= 7 else f'T{l - 7}' if l <= 19 else f'L{l - 19}' if l <= 24 else 'L6')


def load(p):
    a = np.asarray(nib.load(p).dataobj)
    return np.rint(a).astype(np.int16) if a.dtype.kind == 'f' else a.astype(np.int16)


def colour(l):
    return plt.cm.tab20(((l if l != 28 else 19) % 20) / 20)


def mid(mask_axis_vals):
    return int(np.median(mask_axis_vals))


for scan in SCANS:
    img_nii = nib.load(f'{D}/Verse/images_nii/{scan}.nii.gz')
    zooms = [float(z) for z in img_nii.header.get_zooms()[:3]]
    gt = load(f'{D}/Verse/segmentations_nii/{scan}.nii.gz')
    ts = load(f'{D}/segmentation/validation/zero_shot/predictions/{scan}.nii.gz')
    assert gt.shape == ts.shape == img_nii.shape
    lum = [l for l in np.unique(gt) if 20 <= l <= 25]
    z_idx = lambda m: np.nonzero(m.any(axis=(1, 2)))[0]
    zc = {l: np.argwhere(gt == l)[:, 0].mean() for l in (20, max(lum)) if l in lum}
    assert zc[20] < zc[max(lum)] or len(zc) == 1, 'axis 0 is not superior -> inferior'
    sac = (ts == TS_S1) | (ts == TS_SAC)
    last = max(lum)
    # view window (voxels): top of the highest lumbar vertebra present - 12 mm, bottom of the TS sacrum + 8 mm
    zl = z_idx(gt >= 20) if any(gt.max() >= 20 for _ in [0]) else z_idx(gt > 0)
    zs = z_idx(sac)
    z0 = max(0, int(zl[0] - 12 / zooms[0]))
    z1 = min(gt.shape[0], int(zs[-1] + 8 / zooms[0]))
    # sagittal plane through the vertebral bodies' left-right centre (L4 + sacrum), coronal through the body centre
    ref = (gt == last)
    xs = np.argwhere(ref)[:, 2]
    x_mid = mid(xs)
    ys = np.argwhere(ref)[:, 1]
    y_body = int(ys[ys < np.mean(ys)].mean())
    # crop in y (sagittal) and x (coronal)
    pts = np.argwhere(gt[z0:z1] > 0)
    pad = lambda mm, ax: int(mm / zooms[ax])
    y0 = max(0, int(pts[:, 1].min() - pad(15, 1)))
    y1 = min(gt.shape[1], int(np.argwhere(sac)[:, 1].max() + pad(15, 1)))
    x0 = max(0, int(min(pts[:, 2].min(), np.argwhere(sac)[:, 2].min()) - pad(15, 2)))
    x1 = min(gt.shape[2], int(max(pts[:, 2].max(), np.argwhere(sac)[:, 2].max()) + pad(15, 2)))
    thick_s, thick_c = max(1, pad(3, 2)), max(1, pad(6, 1))
    ct_sag = img_nii.dataobj[z0:z1, y0:y1, x_mid - thick_s:x_mid + thick_s + 1].mean(axis=2)
    ct_cor = img_nii.dataobj[z0:z1, y_body - thick_c:y_body + thick_c + 1, x0:x1].mean(axis=1)
    g_sag, t_sag = gt[z0:z1, y0:y1, x_mid], ts[z0:z1, y0:y1, x_mid]
    g_cor, t_cor = gt[z0:z1, y_body, x0:x1], ts[z0:z1, y_body, x0:x1]
    ts_on_last = int(np.bincount(ts[gt == last]).argmax())

    def overlay(ax, ct, g, t, aspect, title):
        ax.imshow(ct, cmap='gray', vmin=-200, vmax=1000, aspect=aspect, interpolation='bilinear')
        rgba = np.zeros(g.shape + (4,))
        for l in np.unique(g):
            if l > 0:
                rgba[g == l] = (*colour(int(l))[:3], 0.45)
        rgba[t == TS_S1] = (1.0, 0.0, 1.0, 0.55)      # TS S1 magenta
        rgba[t == TS_SAC] = (1.0, 0.15, 0.1, 0.55)    # TS sacrum red
        ax.imshow(rgba, aspect=aspect, interpolation='nearest')
        for l in np.unique(g):
            if l > 0:
                r, c = np.argwhere(g == l).mean(0)
                ax.text(c, r, name(int(l)), color='white', fontsize=9, ha='center', va='center', weight='bold',
                        bbox=dict(boxstyle='round,pad=0.1', fc='black', alpha=0.55, lw=0))
        for lab, col, txt in ((TS_S1, 'magenta', 'TS S1'), (TS_SAC, 'red', 'TS sacrum')):
            if (t == lab).any():
                r, c = np.argwhere(t == lab).mean(0)
                ax.text(c, r, txt, color=col, fontsize=8, ha='center', va='center', weight='bold',
                        bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.7, lw=0))
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    h = (z1 - z0) * zooms[0]
    wsag, wcor = (y1 - y0) * zooms[1], (x1 - x0) * zooms[2]
    fig, axs = plt.subplots(1, 4, figsize=(2 * (wsag + wcor) / 40 + 0.6, h / 40 + 0.9),
                            gridspec_kw={'width_ratios': [wsag, wsag, wcor, wcor]})
    asp_s, asp_c = zooms[0] / zooms[1], zooms[0] / zooms[2]
    axs[0].imshow(ct_sag, cmap='gray', vmin=-200, vmax=1000, aspect=asp_s, interpolation='bilinear')
    axs[0].set_title('sagittal  (anterior left)', fontsize=10); axs[0].axis('off')
    overlay(axs[1], ct_sag, g_sag, t_sag, asp_s, 'sagittal + labels')
    axs[2].imshow(ct_cor, cmap='gray', vmin=-200, vmax=1000, aspect=asp_c, interpolation='bilinear')
    axs[2].set_title('coronal  (patient right left)', fontsize=10); axs[2].axis('off')
    overlay(axs[3], ct_cor, g_cor, t_cor, asp_c, 'coronal + labels')
    fig.suptitle(f'{scan}: ground truth last lumbar = {name(last)}; TS calls it {name(ts_on_last)}  '
                 f'(GT lumbar {", ".join(name(int(l)) for l in lum)}; magenta = TS S1, red = TS sacrum)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f'{OUT}/{scan}.png', dpi=110)
    plt.close(fig)
    print(scan, 'ok', f'z {z0}:{z1} x_mid {x_mid} y_body {y_body}', flush=True)
