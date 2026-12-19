"""Why does stage 1 still mis-separate vertebrae? (2026-12-19, the current pipeline: stage1.py of this tree)

For every VerSe test / RSNA2022 scan with a kept ground-truth vertebra that stage 1 does not get clean, the saved
stage 1 masks (components = the CT-predicted part mask, totalsegmentator = its TS labels) go through stage1.infer's
4-colour step again (TS C1 / C2 / S1 / sacrum masked, four_colour, instances, TS vertebrae added) with one
difference of the part mask changed at a time. Variants (P = predicted part mask, G = ground-truth part mask):

  pred         P                                         (= stage 1; checks the reproduction)
  shift        P, the 4-colour crop started 4 voxels (2.8 mm) higher / further back / further left (stability)
  gt           G's kept parts (body / arch / spinous)    (= four_colour/test.py input, TS mask applied as well)
  no_fp        P without its bone where G has none       (predicted bone off the ground-truth bone removed)
  plus_missed  P + G's kept bone that P missed (G labels) (holes filled)
  gt_labels    P's bone, G's part labels where G has a kept label (only the body / arch / spinous labels fixed)
  gt_bone      G's kept bone, P's labels where P has bone (only the bone shape fixed)

Per kept vertebra (all of them in these scans): clean / split / merged in each variant, plus what the stage 1 input
looks like around it (missed bone, wrong part labels, predicted bone bridging it to the neighbouring ground-truth
vertebra, ground-truth contact with the neighbour) and which predicted vertebrae it shares (partners, TS pieces).

  cd training_original/inference/analysis && uv run python failures.py [--limit N] [--test-set verse_test|rsna]
Outputs: results/failures/<test set>_vertebrae.csv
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stage1 as S  # noqa: E402

fc_tr, fc_te, comp_tr, comp_te = S.fc_tr, S.fc_te, S.comp_tr, S.comp_te
PATHS = comp_tr.PATHS['spark']
PRED = S.OUT['spark']
CKPT = os.path.join(fc_tr.PATHS['spark']['out'], fc_tr.RUN, 'checkpoint_best.pth')
RES = os.path.join(HERE, 'results', 'failures')
ML = S.SRC_SPACING ** 3 / 1000
VARIANTS = ['pred', 'shift', 'gt', 'no_fp', 'plus_missed', 'gt_labels', 'gt_bone']
SHIFT = 4
NEAR = 2                                   # voxels (1.4 mm): "touches" for the bridge measure


def variant(name, P, G):
    gk = np.isin(G, fc_tr.COMP_PARTS)
    pb = P > 0
    if name in ('pred', 'shift'):
        return P
    if name == 'gt':
        return np.where(gk, G, 0).astype(np.uint8)
    if name == 'no_fp':
        return np.where(G != 0, P, 0).astype(np.uint8)
    if name == 'plus_missed':
        return np.where(pb, P, np.where(gk, G, 0)).astype(np.uint8)
    if name == 'gt_labels':
        return np.where(pb, np.where(gk, G, P), 0).astype(np.uint8)
    if name == 'gt_bone':
        return np.where(gk, np.where(pb, P, G), 0).astype(np.uint8)
    raise ValueError(name)


@torch.no_grad()
def fc_step(net, comp, ts, device, shift=0):
    """stage1.infer steps 1-3 on a part mask (unmasked) + TS labels -> (instances int32, ids of TS vertebrae)."""
    shape = comp.shape
    min_vox = fc_tr.min_vox(S.SRC_SPACING)
    n_ts = np.bincount(ts.ravel(), minlength=256)
    use = [l for l in S.MASK_LEVELS if n_ts[l] >= min_vox]
    lut = np.zeros(256, bool)
    lut[use] = True
    mask = lut[ts]
    bone = (comp > 0) & ~mask
    pieces, sl = None, None
    if bone.any():
        lo, hi = fc_tr.crop_box(bone)
        lo = np.maximum(lo - shift, 0)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        c = torch.from_numpy(np.where(bone[sl], comp[sl], 0)).to(device)
        size = fc_tr.net_shape(c.shape)
        x = torch.stack([F.interpolate((c == p).float()[None, None], size=size, mode='area')[0, 0]
                         for p in fc_tr.COMP_PARTS]).half()
        del c
        probs, _ = fc_tr.predict_colours(net, x, tta=True)
        crop = tuple(int(b - a) for a, b in zip(lo, hi))
        col = F.interpolate(probs[None, 1:].half(), size=crop, mode='trilinear', align_corners=False)[0]
        del probs
        col = (col.argmax(0) + 1).to(torch.uint8).cpu().numpy()
        pieces, _ = fc_tr.colour_instances(np.where(bone[sl], col, 0).astype(np.uint8), min_vox)
    ids = np.zeros(256, np.int64)
    n = 0
    for l in S.TOP_LEVELS:
        if l in use:
            n += 1
            ids[l] = n
    n_fc = int(pieces.max()) if pieces is not None and pieces.size else 0
    top = n + n_fc + 1
    inst = np.zeros(shape, np.int32)
    if n_fc:
        inst[sl] = np.where(pieces > 0, pieces.astype(np.int32) + n, 0)
    bottom = [lv for lv in S.BOTTOM_LEVELS if lv in use]
    if bottom:
        ids[bottom] = top
    inst[mask] = ids[ts[mask]]
    ts_ids = [int(ids[l]) for l in use]
    if ts_ids and n_fc:                     # rim pieces < MIN_INST_ML touching a TS vertebra join it (as stage 1)
        size = np.bincount(inst.ravel(), minlength=top + 1)
        small = [i for i in range(n + 1, n + n_fc + 1) if 0 < size[i] < min_vox]
        if small:
            s26 = np.ones((3, 3, 3), bool)
            objs = ndimage.find_objects(inst)
            for i in small:
                b = tuple(slice(max(0, q.start - 1), q.stop + 1) for q in objs[i - 1])
                m = inst[b] == i
                nb = inst[b][ndimage.binary_dilation(m, s26) & ~m]
                nb = nb[np.isin(nb, ts_ids)]
                if len(nb):
                    inst[b][m] = np.bincount(nb).argmax()
    torch.cuda.empty_cache()
    return inst, set(ts_ids)


def load(path):
    return np.asarray(nib.load(path).dataobj).astype(np.uint8)


def features(P, G, gid, gtl, ts_masked, k, level):
    """Stage 1 input around ground-truth vertebra k (kept slot id)."""
    v = gid == k
    idx = np.nonzero(v)
    b = tuple(slice(max(0, int(i.min()) - 8), int(i.max()) + 9) for i in idx)
    vb, Pb, Gb, gidb, gtlb, tsb = v[b], P[b], G[b], gid[b], gtl[b], ts_masked[b]
    n = vb.sum()
    s26 = np.ones((3, 3, 3), bool)
    near_v = ndimage.binary_dilation(vb, s26, iterations=NEAR)
    # every other ground-truth vertebra (all its voxels, kept or not) near this one
    other = (gtlb > 0) & (gtlb != level)
    near_o = ndimage.binary_dilation(other, s26, iterations=NEAR)
    fp = (Pb > 0) & (Gb == 0) & ~tsb
    bridge = fp & near_v & near_o
    contact = vb & ndimage.binary_dilation(other & (gidb != fc_tr.IGNORE) & (gidb > 0), s26)
    return dict(missed_share=float(((Pb == 0) & vb).sum() / n),
                label_err_share=float(((Pb > 0) & vb & (Pb != Gb)).sum() / n),
                fp_near_ml=float((fp & near_v).sum() * ML),
                bridge_ml=float(bridge.sum() * ML),
                gt_contact_ml=float(contact.sum() * ML),
                kept_ml=float(n * ML))


def status(verts, k):
    v = verts.get(k)
    if v is None:
        return ''
    if v['clean']:
        return 'clean'
    if v['split'] and v['merged']:
        return 'split+merged'
    return 'split' if v['split'] else 'merged' if v['merged'] else 'low share'


def partners(inst, gid, k, ts_ids, by_id_name):
    """Predicted ids holding >= 20 % of vertebra k, and for each the other ground-truth vertebrae it holds >= 20 % of."""
    kept = (gid > 0) & (gid != fc_tr.IGNORE)
    g = gid[kept].astype(np.int64)
    p = inst[kept].astype(np.int64)
    npid = int(p.max()) + 1
    conf = np.bincount(g * npid + p, minlength=(int(g.max()) + 1) * npid).reshape(-1, npid)
    size_g = conf.sum(1)
    out, ts_share = [], 0.0
    for pid in np.nonzero(conf[k] >= 0.2 * size_g[k])[0]:
        if pid == 0:
            out.append('none')
            continue
        if pid in ts_ids:
            out.append('TS')
            continue
        with_ = [by_id_name[j] for j in range(1, len(size_g)) if j != k and size_g[j] and conf[j, pid] >= 0.2 * size_g[j]]
        out.append('+'.join(with_) if with_ else 'own')
    for pid in ts_ids:
        if pid < npid:
            ts_share += conf[k, pid] / size_g[k]
    return ' | '.join(out), float(ts_share)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-set', choices=('verse_test', 'rsna', 'both'), default='both')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    device = torch.device('cuda')
    net = fc_tr.build_unet().to(device)
    state = torch.load(CKPT, map_location='cpu', weights_only=False)
    net.load_state_dict(state['model'])
    net.eval()
    print(f'four_colour {CKPT} epoch {state["epoch"]}', flush=True)
    for test_set in (('verse_test', 'rsna') if args.test_set == 'both' else (args.test_set,)):
        dataset = S.DATASET[test_set]
        with open(os.path.join(S.EVAL_DIR, test_set, 'per_vertebra.csv')) as f:
            rows = [r for r in csv.DictReader(f) if r['kept'] in ('True', '1')]
        fail_scans = sorted({r['scan'] for r in rows if r['clean'] not in ('True', '1')})
        if args.limit:
            fail_scans = fail_scans[:args.limit]
        out_rows = []
        t0 = time.time()
        for i, scan in enumerate(fail_scans):
            src = os.path.join(PRED, test_set)
            P = load(os.path.join(src, 'components', scan + '.nii.gz'))
            ts = load(os.path.join(src, 'totalsegmentator', scan + '.nii.gz'))
            _, G = comp_tr.load_comp(dataset, scan, PATHS)
            gtl = comp_te.load_gt(dataset, scan, PATHS, G.shape)
            sl = comp_te.bbox_slices(P > 0, G > 0)
            sl = tuple(slice(max(0, s.start - 40), s.stop + 40) for s in sl)
            P, ts, G, gtl = P[sl], ts[sl], G[sl], gtl[sl]
            gid, slot = fc_te.kept_ground_truth(G, gtl, dataset)
            by_id_name = {s + 1: fc_tr.level_name(l, dataset) for l, s in slot.items()}
            level_of = {s + 1: l for l, s in slot.items()}
            min_vox = fc_tr.min_vox(S.SRC_SPACING)
            n_ts = np.bincount(ts.ravel(), minlength=256)
            lut = np.zeros(256, bool)
            lut[[l for l in S.MASK_LEVELS if n_ts[l] >= min_vox]] = True
            ts_masked = lut[ts]
            res = {}
            for vname in VARIANTS:
                inst, ts_ids = fc_step(net, variant(vname, P, G), ts, device, shift=SHIFT if vname == 'shift' else 0)
                _, verts = fc_tr.score_instances(inst, gid, min_vox)
                res[vname] = verts
                if vname == 'pred':
                    pred_inst, pred_ts = inst, ts_ids
            kept_ids = sorted(res['pred'])
            for k in kept_ids:
                name = by_id_name[k]
                row = dict(scan=scan, name=name, region=fc_tr.region(name))
                for vname in VARIANTS:
                    row[vname] = status(res[vname], k)
                row['cover_main'] = res['pred'][k]['cover_main']
                row['partners'], row['ts_share'] = partners(pred_inst, gid, k, pred_ts, by_id_name)
                row.update(features(P, G, gid, gtl, ts_masked, k, level_of[k]))
                out_rows.append(row)
            n_bad = sum(1 for k in kept_ids if res['pred'][k]['clean'] is False)
            print(f'[{test_set} {i + 1}/{len(fail_scans)}] {scan}: {n_bad} of {len(kept_ids)} not clean '
                  f'({time.time() - t0:.0f} s)', flush=True)
            del P, ts, G, gtl, gid, pred_inst
        path = os.path.join(RES, f'{test_set}_vertebrae.csv')
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        print(f'-> {path}', flush=True)


if __name__ == '__main__':
    main()
