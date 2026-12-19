"""Sagittal pictures: the 4-colour model on the ground-truth components, and on the same mask plus the bone that the
ground truth leaves 255 (as stage 1's components model predicts it). Shows how the unseen bone changes the colours.

Panels per scan: kept ground truth | input gt | colours gt | input gt + 255 bone (255 bone grey) | colours gt + 255
bone | pieces >= MIN_INST_ML that are extra (not matched to a kept vertebra), gt + 255 bone.

  uv run analysis/figure.py sub-verse612 sub-verse559 ...   -> analysis/results/figures/<scan>.png
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import ablation as A  # noqa: E402

S, fc_tr, fc_te, comp_tr, comp_te = A.S, A.fc_tr, A.fc_te, A.comp_tr, A.comp_te
OUT = os.path.join(HERE, 'results', 'figures')
COLOURS = ['#000000', '#e6194b', '#3cb44b', '#4363d8', '#f58231']          # 0 + the 4 colours
PARTS = ['#000000', '#4878d0', '#ee854a', '#6acc64', '#9a9a9a']            # 0, body, arch, spinous, 255 bone


@torch.no_grad()
def colours(model, comp, box, device):
    bone = comp > 0
    lo, hi = fc_tr.crop_box(box)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    c = torch.from_numpy(np.ascontiguousarray(comp[sl])).to(device)
    size = fc_tr.net_shape(c.shape)
    x = torch.stack([F.interpolate((c == p).float()[None, None], size=size, mode='area')[0, 0]
                     for p in fc_tr.COMP_PARTS]).half()
    probs, _ = fc_tr.predict_colours(model, x, tta=True)
    crop = tuple(int(b - a) for a, b in zip(lo, hi))
    col = F.interpolate(probs[None, 1:].half(), size=crop, mode='trilinear', align_corners=False)[0]
    col = (col.argmax(0) + 1).to(torch.uint8).cpu().numpy()
    out = np.zeros(comp.shape, np.uint8)
    out[sl] = np.where(bone[sl], col, 0)
    pieces, _ = fc_tr.colour_instances(out[sl], fc_tr.min_vox(S.SRC_SPACING))
    inst = np.zeros(comp.shape, np.int32)
    inst[sl] = pieces
    torch.cuda.empty_cache()
    return out, inst


def extra_mask(inst, gid):
    kept = (gid > 0) & (gid != fc_tr.IGNORE)
    min_vox = fc_tr.min_vox(S.SRC_SPACING)
    npid = int(inst.max()) + 1
    on_kept = np.bincount(inst[kept], minlength=npid)
    main = set()
    for g in np.unique(gid[kept]):
        main.add(int(np.bincount(inst[gid == g], minlength=npid)[1:].argmax()) + 1)
    extra = [i for i in range(1, npid) if on_kept[i] >= min_vox and i not in main]
    return np.isin(inst, extra) * inst


def slab(lab, x0, half=4):
    """Sagittal slab (axis 2 = L-R) around x0: the label nearest to the middle that is not 0."""
    out = np.zeros(lab.shape[:2], lab.dtype)
    for d in sorted(range(-half, half + 1), key=abs)[::-1]:
        s = lab[:, :, int(np.clip(x0 + d, 0, lab.shape[2] - 1))]
        out = np.where(s > 0, s, out)
    return out


def main():
    scans = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    device = torch.device('cuda')
    model = fc_tr.build_unet().to(device)
    model.load_state_dict(torch.load(A.CKPT, map_location='cpu', weights_only=False)['model'])
    model.eval()
    for scan in scans:
        test_set = 'rsna' if scan[0].isdigit() else 'verse_test'
        dataset = S.DATASET[test_set]
        P = np.asarray(nib.load(os.path.join(A.PRED, test_set, 'components', scan + '.nii.gz')).dataobj).astype(np.uint8)
        _, G = comp_tr.load_comp(dataset, scan, A.PATHS)
        g = comp_te.load_gt(dataset, scan, A.PATHS, G.shape)
        ct = np.asarray(nib.load(comp_tr.find_volume(A.PATHS[dataset]['image'], scan)).dataobj, dtype=np.float32)
        sl = comp_te.bbox_slices(G > 0, g > 0, P > 0)
        m = 20
        sl = tuple(slice(max(0, x.start - m), min(n, x.stop + m)) for x, n in zip(sl, G.shape))
        P, G, g, ct = P[sl], G[sl], g[sl], ct[sl]
        gid, _ = fc_te.kept_ground_truth(G, g, dataset)
        V = A.variants(P, G)
        box = (G > 0) | (P > 0)
        col_gt, inst_gt = colours(model, V['gt'], box, device)
        col_255, inst_255 = colours(model, V['gt_plus255'], box, device)
        kept = (gid > 0) & (gid != fc_tr.IGNORE)
        x0 = int(np.median(np.nonzero(kept)[2]))
        inp_255 = np.where((G == comp_tr.IGNORE) & (V['gt_plus255'] > 0), 4, V['gt_plus255'])
        kept_lab = np.where(kept, (gid - 1) % 4 + 1, 0)
        panels = [('kept ground truth (slot colour)', kept_lab, COLOURS),
                  ('input: ground-truth parts', V['gt'], PARTS),
                  ('4-colour on it', col_gt, COLOURS),
                  ('input: + predicted bone on 255 (grey)', inp_255, PARTS),
                  ('4-colour on it', col_255, COLOURS),
                  ('extra pieces (+255 input)', extra_mask(inst_255, gid), None)]
        img = slab(np.clip((ct + 200) / 1200, 0, 1), x0, 0)
        fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.0 * ct.shape[0] / ct.shape[1] + 0.6))
        for ax, (title, lab, cmap) in zip(axes, panels):
            ax.imshow(img, cmap='gray', interpolation='nearest')
            s = slab(lab, x0)
            if cmap is None:
                cm = plt.get_cmap('tab20')
                s = np.where(s > 0, (s % 19) + 1, 0)
                rgba = cm(s / 20.0)
            else:
                rgba = ListedColormap(cmap)(s / (len(cmap) - 1))
            rgba[..., 3] = np.where(s > 0, 0.6, 0)
            ax.imshow(rgba, interpolation='nearest')
            ax.set_title(title, fontsize=8)
            ax.axis('off')
        n_gt = len(np.unique(gid[kept]))
        fig.suptitle(f'{scan}: kept {n_gt}', fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, scan + '.png'), dpi=110)
        plt.close(fig)
        print(scan, 'saved', flush=True)


if __name__ == '__main__':
    main()
