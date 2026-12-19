"""Chain step log for one study: full scan vs cut versions. Per step: query point, window start, mask size, predicted
next centroid, provisional size, stop reason; plus, for the vertebra lowest in the scan, how much of its GT the step's
mask covers in the lowest 10 mm."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine')
import combine as C  # noqa: E402

RUN = '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential'
CACHE = os.path.join(C.SPARK_OUT, 'cache_1.5mm')
SUFFIXES = sys.argv[1:] or ['10633']


@torch.no_grad()
def run(model, st, top):
    ct = st.ct if top is None else st.ct[:top + 1]
    shape = ct.shape
    pad = [max(C.PATCH - n, 0) for n in shape]
    lo = [p // 2 for p in pad]
    F = torch.nn.functional
    ctp = F.pad(ct.float(), (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]), value=C.AIR)
    print(f'   scan {tuple(shape)} at 1.5 mm -> AIR padding below the scan: {lo[0]} slices, above: {pad[0] - lo[0]}')
    p_ts = C.ts_probs(model, ctp)
    start = C.start_points(p_ts)[0]
    pshape = ctp.shape
    dev = ctp.device
    owner = torch.full(pshape, -1, dtype=torch.int16, device=dev)
    best = torch.zeros(pshape, device=dev)
    prev = torch.zeros(pshape, dtype=torch.bool, device=dev)
    c = torch.tensor(start, dtype=torch.float32, device=dev)
    gt = st.lab if top is None else st.lab[:top + 1]
    gt = F.pad(gt[None, None].float(), (lo[2], pad[2] - lo[2], lo[1], pad[1] - lo[1], lo[0], pad[0] - lo[0]))[0, 0].long()
    b0 = lo[0]                                          # first real slice
    bottom_k = int(gt[b0:b0 + 7].max())                # GT vertebra in the lowest 7 real slices (~10 mm)
    gbot = (gt == bottom_k)
    gbot[b0 + 7:] = False
    log = []
    for i in range(C.MAX_VERTEBRAE):
        sl, q, nxt = C.vertebra_pass(model, ctp, c, prev)
        m = q >= 0.5
        n = int(m.sum())
        full_m = torch.zeros(pshape, dtype=torch.bool, device=dev)
        full_m[sl] = m
        cov = int((full_m & gbot).sum()) / max(int(gbot.sum()), 1)
        rec = {'i': i, 'query_z': round(float(c[0]), 1), 'win_z0': sl[0].start, 'n': n,
               'mask_z': (int(torch.nonzero(m)[:, 0].min()) + sl[0].start, int(torch.nonzero(m)[:, 0].max()) + sl[0].start) if n else None,
               'nxt_z': round(float(nxt[0]), 1), 'cov_bottom10mm': round(cov, 2)}
        if n < C.MIN_VERT_VOX or int((m & (owner[sl] >= 0)).sum()) > 0.5 * n:
            rec['stop'] = 'small/duplicate'
            log.append(rec)
            break
        o, b = owner[sl], best[sl]
        claim = m & (q > b)
        o[claim] = i
        b[claim] = q[claim]
        prev = torch.zeros_like(prev)
        prev[sl] = m
        if bool(((nxt < 0) | (nxt > torch.tensor(pshape, device=dev) - 1)).any()):
            rec['stop'] = 'next outside scan'
            log.append(rec)
            break
        sl2, q2, _ = C.vertebra_pass(model, ctp, nxt, prev)
        m2 = (q2 >= 0.5) & ~prev[sl2]
        rec['prov_n'] = int(m2.sum())
        if int(m2.sum()) < C.MIN_VERT_VOX:
            rec['stop'] = 'provisional small'
            log.append(rec)
            break
        off2 = torch.tensor([s.start for s in sl2], dtype=torch.float32, device=dev)
        c = C.ALPHA * (torch.nonzero(m2).float().mean(0) + off2) + (1 - C.ALPHA) * nxt
        log.append(rec)
    own_bot = owner[gbot]
    return log, bottom_k, {int(a): int(b) for a, b in zip(*torch.unique(own_bot, return_counts=True))}


def main():
    dev = torch.device('cuda')
    model = C.SeqNet(C.SPARK_TS).to(dev)
    model.load_trainable(torch.load(os.path.join(RUN, 'checkpoint_final.pth'), map_location=dev,
                                    weights_only=False)['model'])
    model.eval()
    _, val = C.read_split()
    for suf in SUFFIXES:
        sid = [s for s in val if s.endswith('.' + suf)][0]
        st = C.Study(sid, CACHE, dev)
        for j, top in C.scan_versions(st)[:3]:
            print()
            log, bk, own = run(model, st, top)
            print(f'=== {suf} cut {j}  (D = {st.ct.shape[0] if top is None else top + 1}); GT vertebra in the lowest 10 mm: '
                  f'{bk}; owner of its voxels there (-1 none): {own}')
            for r in log:
                print('  ', r)


if __name__ == '__main__':
    main()
