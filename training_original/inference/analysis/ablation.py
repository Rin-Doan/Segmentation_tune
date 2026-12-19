"""Which difference between the predicted and the ground-truth component mask breaks the vertebra count?

The trained 4-colour model (checkpoint best) is run on mixtures of the two masks; everything else is as stage1.py
(crop, 1.5 mm part fractions, predict_colours with mirror tta, colours back to 0.7 mm, connected pieces per colour on
the bone of the input, score_instances on the kept ground-truth part voxels).

  P  = stage 1 component mask (saved by stage1.py), G = ground-truth component mask (255 = ignore), L = levels
  gt            G on its kept parts                          = four_colour/test.py input (reference)
  pred          P                                            = stage 1
  pred_no255    P, minus the voxels that are 255 in G        (no sacrum / C1 / C2 / cut / left-out vertebra bone)
  pred_in_gt    P, only on G's kept bone                     (predicted part labels + missed bone, nothing extra)
  gtlab_infoot  G's labels on P's bone inside G's kept bone  (only the bone the components model missed)
  gt_plus255    G on its kept parts + P on G's 255 voxels    (clean kept vertebrae + the bone 4-colour never saw)

Per scan and variant: the kept scores (n_pred, count_ok, all_clean, ...) and count_ok_fair = the count without
predicted vertebrae that lie mostly (> 50 %) on 255 bone of G (as stage1.py's whole scoring does with free bone).
Every extra (counted, not Hungarian-matched) is described as in extras.py, plus whether it touches another
predicted vertebra (touching = a colour change inside connected bone; not touching = an island of bone).

  uv run analysis/ablation.py [--test-set verse_test|rsna] [--crop union|own] [--shift K] [--merge-ml X] [--limit N]
  -> analysis/results/ablation_<set>_<crop>_s<K>[_m<X>].csv, ablation_extras_<...>.csv  (resumable by scan)
"""
import argparse
import csv
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stage1 as S  # noqa: E402

fc_tr, fc_te, comp_tr, comp_te = S.fc_tr, S.fc_te, S.comp_tr, S.comp_te
PATHS = comp_tr.PATHS['spark']
PRED = '/home/rindoan/Documents/PhD/Data/segmentation/experiment2/inference/stage1'
CKPT = os.path.join(fc_tr.PATHS['spark']['out'], fc_tr.RUN, 'checkpoint_best.pth')
RES = os.path.join(HERE, 'results')
ML = S.SRC_SPACING ** 3 / 1000
VARIANTS = ['gt', 'pred', 'pred_no255', 'pred_in_gt', 'gtlab_infoot', 'gt_plus255']
SCAN_FIELDS = ['scan', 'variant', 'n_gt', 'n_pred', 'count_ok', 'n_pred_fair', 'count_ok_fair', 'clean', 'all_clean',
               'split', 'merged', 'matched_dice', 'n_extra', 'n_extra_kept', 'n_extra_255', 'n_extra_bg', 'n_missing',
               'steps_bad', 'input_bone_ml']
EXTRA_FIELDS = ['scan', 'variant', 'home', 'home_level', 'total_ml', 'kept_ml', 'kept_from', 'kept_from_share',
                'ign_level_ml', 'ign_free_ml', 'background_ml', 'touches_other', 'input_part']
MIN_FREE_GB = 24


def variants(P, G):
    gk = np.isin(G, fc_tr.COMP_PARTS)
    g255 = G == comp_tr.IGNORE
    pb = P > 0
    gtk = np.where(gk, G, 0).astype(np.uint8)
    return {
        'gt': gtk,
        'pred': P,
        'pred_no255': np.where(pb & ~g255, P, 0).astype(np.uint8),
        'pred_in_gt': np.where(pb & gk, P, 0).astype(np.uint8),
        'gtlab_infoot': np.where(pb & gk, G, 0).astype(np.uint8),
        'gt_plus255': np.where(gk, G, np.where(g255 & pb, P, 0)).astype(np.uint8),
    }


@torch.no_grad()
def instances(model, comp, device, box=None, shift=0):
    """stage1.infer step 2 on a part mask (0..3) -> instances (int, 0.7 mm, same shape), colours. The 4-colour crop is
    the bone of `box` (default: the input's bone) + CROP_MARGIN, its start moved `shift` voxels up / back / left."""
    bone = comp > 0
    inst = np.zeros(comp.shape, np.int32)
    if not bone.any():
        return inst, []
    lo, hi = fc_tr.crop_box(bone if box is None else box)
    lo = np.maximum(lo - shift, 0)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    c = torch.from_numpy(np.ascontiguousarray(comp[sl])).to(device)
    size = fc_tr.net_shape(c.shape)
    x = torch.stack([F.interpolate((c == p).float()[None, None], size=size, mode='area')[0, 0]
                     for p in fc_tr.COMP_PARTS]).half()
    del c
    probs, _ = fc_tr.predict_colours(model, x, tta=True)
    crop = tuple(int(b - a) for a, b in zip(lo, hi))
    col = F.interpolate(probs[None, 1:].half(), size=crop, mode='trilinear', align_corners=False)[0]
    del probs
    col = (col.argmax(0) + 1).to(torch.uint8).cpu().numpy()
    pieces, cols = fc_tr.colour_instances(np.where(bone[sl], col, 0).astype(np.uint8), fc_tr.min_vox(S.SRC_SPACING))
    inst[sl] = pieces
    torch.cuda.empty_cache()
    return inst, cols


def describe(scan, name, inst, comp, gid, gc, g, slot, dataset):
    """Kept scores + the extras of one variant."""
    min_vox = fc_tr.min_vox(S.SRC_SPACING)
    s, _ = fc_tr.score_instances(inst, gid, min_vox)
    kept = (gid > 0) & (gid != fc_tr.IGNORE)
    ign = gc == comp_tr.IGNORE
    npid = int(inst.max()) + 1
    on_kept = np.bincount(inst[kept], minlength=npid)
    total = np.bincount(inst.ravel(), minlength=npid)
    on_ign = np.bincount(inst[ign], minlength=npid)
    counted = [i for i in range(1, npid) if on_kept[i] >= min_vox]
    fair = [i for i in counted if on_ign[i] <= 0.5 * total[i]]
    gids = np.unique(gid[kept])
    conf = np.bincount(gid[kept].astype(np.int64) * npid + inst[kept],
                       minlength=(int(gids.max()) + 1) * npid).reshape(-1, npid)[gids]
    size_g = conf.sum(1)
    matched = set()
    if counted:
        dice = 2 * conf[:, counted] / (size_g[:, None] + on_kept[counted][None, :])
        r, c = linear_sum_assignment(-dice)
        matched = {counted[j] for i, j in zip(r, c) if dice[i, j] > 0}
    by_slot = {v: k for k, v in slot.items()}
    rows = []
    s26 = np.ones((3, 3, 3), bool)
    boxes = ndimage.find_objects(inst)
    for p in [q for q in counted if q not in matched]:
        b = tuple(slice(max(0, x.start - 1), x.stop + 1) for x in boxes[p - 1])
        m = inst[b] == p
        ring = ndimage.binary_dilation(m, s26) & ~m
        touches = bool(((inst[b] > 0) & ring).any())
        kv = gid[b][m & kept[b]]
        lv = g[b][m & ign[b] & (g[b] > 0)]
        parts = dict(kept=kv.size, ign_level=lv.size, ign_free=int((m & ign[b] & (g[b] == 0)).sum()),
                     background=int((m & (gc[b] == 0) & (g[b] == 0)).sum()))
        home = max(parts, key=parts.get)
        kept_from, share = '', 0.0
        if kv.size:
            k = np.bincount(kv).argmax()
            kept_from = fc_tr.level_name(by_slot[k - 1], dataset)
            share = float((kv == k).sum() / size_g[list(gids).index(k)])
        home_level = fc_tr.level_name(int(np.bincount(lv).argmax()), dataset) if home == 'ign_level' else ''
        cp = comp[b][m]
        rows.append(dict(scan=scan, variant=name, home=home, home_level=home_level, total_ml=m.sum() * ML,
                         kept_ml=parts['kept'] * ML, kept_from=kept_from, kept_from_share=share,
                         ign_level_ml=parts['ign_level'] * ML, ign_free_ml=parts['ign_free'] * ML,
                         background_ml=parts['background'] * ML, touches_other=touches,
                         input_part=int(np.bincount(cp, minlength=4)[1:].argmax()) + 1 if cp.size else 0))
    homes = [r['home'] for r in rows]
    row = dict(scan=scan, variant=name, n_gt=s['n_gt'], n_pred=s['n_pred'], count_ok=s['count_ok'],
               n_pred_fair=len(fair), count_ok_fair=len(fair) == s['n_gt'], clean=s['clean'],
               all_clean=s['all_clean'], split=s['split'], merged=s['merged'], matched_dice=s['matched_dice'],
               n_extra=len(rows), n_extra_kept=homes.count('kept'),
               n_extra_255=homes.count('ign_level') + homes.count('ign_free'), n_extra_bg=homes.count('background'),
               n_missing=s['n_gt'] - len(matched), input_bone_ml=float((comp > 0).sum() * ML))
    return row, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-set', choices=('verse_test', 'rsna'), default='verse_test')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--variants', nargs='+', default=VARIANTS)
    ap.add_argument('--crop', choices=('own', 'union'), default='union',
                    help='4-colour crop around the input bone (own, as stage1.py) or around G and P together (union: '
                         'the same grid for every variant; G includes its 255 voxels, as four_colour/test.py)')
    ap.add_argument('--shift', type=int, default=0, choices=range(5),
                    help='move the crop start by this many 0.7 mm voxels (moves the 1.5 mm grid)')
    ap.add_argument('--merge-ml', type=float, default=0,
                    help='merge predicted vertebrae smaller than this (ml) into the one they touch most (postproc.py)')
    args = ap.parse_args()
    merge = None
    if args.merge_ml > 0:
        import postproc
        merge = postproc.merge_small
    dataset = S.DATASET[args.test_set]
    os.makedirs(RES, exist_ok=True)
    tag = f'{args.test_set}_{args.crop}_s{args.shift}' + (f'_m{args.merge_ml:g}' if args.merge_ml > 0 else '')
    scan_csv = os.path.join(RES, f'ablation_{tag}.csv')
    extra_csv = os.path.join(RES, f'ablation_extras_{tag}.csv')
    done = {(r['scan'], r['variant']) for r in fc_te.read(scan_csv)}
    pred_dir = os.path.join(PRED, args.test_set, 'components')
    scans = sorted(f[:-7] for f in os.listdir(pred_dir) if f.endswith('.nii.gz') and '.tmp' not in f)
    if args.limit:
        scans = scans[:args.limit]
    device = torch.device('cuda')
    model = fc_tr.build_unet().to(device)
    state = torch.load(CKPT, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    model.eval()
    print(f'{CKPT} epoch {state["epoch"]}; {len(scans)} {args.test_set} scans, variants {args.variants}', flush=True)
    del state
    for k, scan in enumerate(scans):
        todo = [v for v in args.variants if (scan, v) not in done]
        if not todo:
            continue
        if fc_tr.free_gb() < MIN_FREE_GB:
            print(f'only {fc_tr.free_gb():.0f} GB free: stopping (run again to continue)', flush=True)
            sys.exit(75)
        t0 = time.time()
        P = np.asarray(nib.load(os.path.join(pred_dir, scan + '.nii.gz')).dataobj).astype(np.uint8)
        _, G = comp_tr.load_comp(dataset, scan, PATHS)
        g = comp_te.load_gt(dataset, scan, PATHS, G.shape)
        sl = comp_te.bbox_slices(G > 0, g > 0, P > 0)
        m = fc_tr.CROP_MARGIN + 4                       # stage1's zero margin around the bone, + room for --shift
        sl = tuple(slice(max(0, x.start - m), min(n, x.stop + m)) for x, n in zip(sl, G.shape))
        P, G, g = P[sl], G[sl], g[sl]
        gid, slot = fc_te.kept_ground_truth(G, g, dataset)
        V = variants(P, G)
        srows, erows = [], []
        for name in todo:
            box = ((G > 0) | (P > 0)) if args.crop == 'union' else None
            inst, cols = instances(model, V[name], device, box, args.shift)
            if merge is not None:
                inst, _ = merge(inst, 'abs', args.merge_ml, False, inst.shape, (0, 0, 0))
            row, rows = describe(scan, name, inst, V[name], gid, G, g, slot, dataset)
            row['steps_bad'] = fc_tr.colour_steps(cols)
            srows.append(row)
            erows += rows
        fc_te.append(scan_csv, SCAN_FIELDS, srows)
        fc_te.append(extra_csv, EXTRA_FIELDS, erows)
        print(f'[{k + 1}/{len(scans)}] {scan} ({time.time() - t0:.0f} s): ' +
              ', '.join(f'{r["variant"]} {r["n_pred"] - r["n_gt"]:+d}/{r["n_pred_fair"] - r["n_gt"]:+d}'
                        for r in srows), flush=True)


if __name__ == '__main__':
    main()
