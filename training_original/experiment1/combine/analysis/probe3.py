"""Re-run the trained 'sequential' checkpoint on the val scans (full + cuts) and score variants that need the raw
vertebra probabilities (not saved by combine.evaluate):
  chain         as combine (q >= 0.5 claimed, 1 - best background)            -> must reproduce per_study.csv
  chain_soft    same decision at 1.5 mm, but raw q upsampled (smooth boundary)
  chain_t{t}    raw q upsampled, vertebra where q > t (t = 0.3, 0.4)
  hybrid        bone mask from TotalSegmentator (1 - P(background)), vertebra identity from the chain
                (argmax of the raw q of the chain vertebrae; TotalSegmentator piece label where no chain q > EPS)
Also at 1.5 mm (full scans): volume ratio pred / GT and the raw q of the missed GT voxels.
Writes probe_rows.csv (per scan version and variant) and probe_q.csv (full scans, q histogram of GT voxels)."""
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine')
import combine as C  # noqa: E402

RUN = '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential'
OUT = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine/analysis/'
CACHE = os.path.join(C.SPARK_OUT, 'cache_1.5mm')
EPS = 0.05
PAD_INF = int(sys.argv[1]) if len(sys.argv) > 1 else 64   # AIR slices added below the scan for the chain
THRESH = [0.3, 0.4]


def follow_raw(model, ctp, start):
    """combine.follow, also returning the raw q window of every chain vertebra."""
    pshape = ctp.shape
    dev = ctp.device
    owner = torch.full(pshape, -1, dtype=torch.int16, device=dev)
    best = torch.zeros(pshape, device=dev)
    prev = torch.zeros(pshape, dtype=torch.bool, device=dev)
    chain, raw = [], []
    c = torch.tensor(start, dtype=torch.float32, device=dev)
    for i in range(C.MAX_VERTEBRAE):
        sl, q, nxt = C.vertebra_pass(model, ctp, c, prev)
        m = q >= 0.5
        n = int(m.sum())
        if n < C.MIN_VERT_VOX or int((m & (owner[sl] >= 0)).sum()) > 0.5 * n:
            break
        o, b = owner[sl], best[sl]
        claim = m & (q > b)
        o[claim] = i
        b[claim] = q[claim]
        off = torch.tensor([s.start for s in sl], dtype=torch.float32, device=dev)
        chain.append({'sl': sl, 'centroid': torch.nonzero(m).float().mean(0) + off})
        raw.append((sl, q.clone()))
        prev = torch.zeros_like(prev)
        prev[sl] = m
        if bool(((nxt < 0) | (nxt > torch.tensor(pshape, device=dev) - 1)).any()):
            break
        sl2, q2, _ = C.vertebra_pass(model, ctp, nxt, prev)
        m2 = (q2 >= 0.5) & ~prev[sl2]
        if int(m2.sum()) < C.MIN_VERT_VOX:
            break
        off2 = torch.tensor([s.start for s in sl2], dtype=torch.float32, device=dev)
        c = C.ALPHA * (torch.nonzero(m2).float().mean(0) + off2) + (1 - C.ALPHA) * nxt
    return chain, owner, best, raw


def raw_stack(raw, shape, dev):
    """(n, D, H, W) raw q of each chain vertebra (0 outside its window)."""
    q = torch.zeros((len(raw),) + tuple(shape), device=dev)
    for k, (sl, w) in enumerate(raw):
        q[(k,) + sl] = w
    return q


@torch.no_grad()
def predict_all(model, ct):
    shape = ct.shape
    pad = [max(C.PATCH - s, 0) for s in shape]
    lo = [p // 2 for p in pad]
    ctp = torch.nn.functional.pad(ct.float(), (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]),
                                  value=C.AIR)
    p_ts0 = C.ts_probs(model, ctp)
    zs = C.top_first(p_ts0)
    # axis 0 runs inferior -> superior: the scan bottom is index 0 -> pad there
    ctp = torch.nn.functional.pad(ctp, (0, 0, 0, 0, PAD_INF, 0), value=C.AIR)
    p_ts = torch.nn.functional.pad(p_ts0, (0, 0, 0, 0, PAD_INF, 0), value=0.0)
    p_ts[0, :PAD_INF] = 1.0
    chain, owner, best, raw = [], None, None, []
    for start in C.start_points(p_ts)[:C.START_TRIES]:
        chain, owner, best, raw = follow_raw(model, ctp, start)
        if chain:
            break
    outs = {}
    extra = {}
    if chain:
        n = len(chain)
        outs['chain'] = C.chain_instances(owner, best, n)
        seq = C.sequential_instances(p_ts, owner, best, n)
        outs['sequential'] = seq
        q = raw_stack(raw, ctp.shape, ctp.device)
        qmax = q.max(0).values
        outs['chain_soft'] = C.top_first(torch.cat([(1 - qmax)[None], q], 0))
        for t in THRESH:
            outs[f'chain_t{t}'] = C.top_first(torch.cat([torch.full_like(qmax, t)[None], q], 0))
        # hybrid: TotalSegmentator foreground, chain identity (argmax of the raw chain q where some q > EPS, else the
        # unsorted sequential label: channels 1..n = chain vertebrae, n+1.. = TS vertebrae the chain missed)
        fg = 1 - p_ts[0]
        ident = q.argmax(0)
        use_chain = qmax > EPS
        su = seq_unsorted(p_ts, owner, best, n)
        sarg = su.argmax(0)
        h = torch.zeros_like(su)
        h[0] = 1 - fg
        for k in range(1, su.shape[0]):
            sel = (sarg == k) & ~use_chain
            if k <= n:
                sel = sel | (use_chain & (ident == k - 1))
            h[k] = fg * sel
        outs['hybrid'] = C.top_first(h)
        outs['hybrid_fill'] = C.top_first(fill_nearest(h.clone()))
        extra = {'q': q, 'p_ts': p_ts}
    else:
        zp = C.top_first(p_ts)
        for name in ['chain', 'chain_soft', 'hybrid', 'hybrid_fill', 'sequential'] + [f'chain_t{t}' for t in THRESH]:
            outs[name] = zp
    crop0 = (slice(None),) + tuple(slice(lo[d], lo[d] + shape[d]) for d in range(3))
    crop = (slice(None), slice(PAD_INF + lo[0], PAD_INF + lo[0] + shape[0])) + crop0[2:]
    outs = {k: C.top_first(v[crop]) for k, v in outs.items()}      # re-sort: padding never holds a vertebra
    outs['zero_shot'] = zs[crop0]
    return outs, len(chain), {}


def fill_nearest(h, max_vox=8):
    """TotalSegmentator bone (h[0] < 0.5) left without a vertebra channel -> the channel of the nearest voxel that has
    one (within max_vox voxels)."""
    from scipy import ndimage
    lab = h.argmax(0).cpu().numpy()
    fg = (h[0] < 0.5).cpu().numpy()
    free = fg & (lab == 0)
    if not free.any():
        return h
    d, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    near = lab[tuple(idx)]
    sel = free & (d <= max_vox) & (near > 0)
    z = torch.from_numpy(np.nonzero(sel.ravel())[0]).to(h.device)
    ch = torch.from_numpy(near.ravel()[sel.ravel()]).long().to(h.device)
    flat = h.reshape(h.shape[0], -1)
    flat[ch, z] = 1 - flat[0, z]
    return h


def seq_unsorted(p_ts, owner, best, n_chain):
    """combine.sequential_instances without the final top_first (channel order: chain, then the extra TS vertebra)."""
    orig = C.top_first
    C.top_first = lambda p: p
    try:
        return C.sequential_instances(p_ts, owner, best, n_chain)
    finally:
        C.top_first = orig


def main():
    import pandas as pd
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    tr_ids, _ = C.read_split()
    val_ids = tr_ids[::6]                     # 12 TRAIN studies, full scans only
    model = C.SeqNet(C.SPARK_TS).to(dev)
    model.load_trainable(torch.load(os.path.join(RUN, 'checkpoint_final.pth'), map_location=dev,
                                    weights_only=False)['model'])
    model.eval()
    rows, qrows = [], []
    for i, sid in enumerate(val_ids, 1):
        t0 = time.time()
        st = C.Study(sid, CACHE, dev)
        levels = np.rint(np.asanyarray(nib.load(C.find_volume(os.path.join(C.SPARK_AGG, 'segmentations_nii'), sid)).dataobj)).astype(np.uint8)
        for j, top in C.scan_versions(st)[:1]:
            outs, nchain, extra = predict_all(model, st.ct if top is None else st.ct[:top + 1])
            first = 0 if top is None else C.native_first_kept(top, st.ct.shape[0], st.native_shape[0])
            gt, optional = C.native_truth(st, levels, top)
            for name, p in outs.items():
                pred = C.to_native(p, st.native_shape, st.ct.shape[0])
                pred[:first] = 0
                rows.append({'study_id': sid, 'cut': j, 'output': name, 'chain': nchain, **C.score(pred, gt, optional)})
                if j == 0:
                    rows[-1]['vol_ratio_07'] = float((pred > 0).sum() / max((gt > 0).sum(), 1))
        msg = ' '.join(f"{o} {np.mean([r['dice_ordered'] for r in rows if r['study_id'] == sid and r['output'] == o and r['cut'] == 0]):.3f}"
                       for o in ['zero_shot', 'chain', 'sequential', 'chain_t0.4', 'hybrid', 'hybrid_fill'])
        print(f'[{i}/{len(val_ids)}] {sid} {msg} ({time.time() - t0:.0f} s)', flush=True)
        del st
        torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'probe3_train_pad{PAD_INF}.csv'), index=False)


if __name__ == '__main__':
    main()
