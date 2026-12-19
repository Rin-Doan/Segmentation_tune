"""CPU re-run of the level model (best checkpoint) on cached scans: raw heads, landmarks, Viterbi under grammar
variants. Saves one npz per scan to OUT/<set>__<mode>/<scan>.npz. Usage: run_model_cpu.py <set> <mode> [scan ...]
set: verse_test | rsna | val | train_trans."""
import csv, json, math, os, sys, time
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get('THREADS', '6')))
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level')
import training as tr
tr.amp = lambda: torch.float32
DATA = '/home/rindoan/Documents/PhD/Data/segmentation/experiment3/level'
OUT = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/model_out'
dev = torch.device('cpu')

def variants():
    base = tr.grammar()
    S = len(tr.STATES)
    I = tr.STATE_INDEX
    # one-step-only grammar (no skips): rebuild like grammar() without the P_SKIP term
    no_skip = np.full((S, S), tr.NEG, np.float32)
    one = {('C%d' % k, 'C%d' % (k + 1)): 1.0 for k in range(1, 7)}
    one[('C7', 'T1')] = 1.0
    for k in range(1, 10):
        one[('T%d' % k, 'T%d' % (k + 1))] = 1.0
    one.update({('T10', 'T11'): 1 - tr.P_11T, ('T10', 'T11*'): tr.P_11T, ('T11', 'T12'): 1 - tr.P_T13,
                ('T11', 'T12*'): tr.P_T13, ('T11*', 'L1'): 1.0, ('T12', 'L1'): 1.0, ('T12*', 'T13'): 1.0,
                ('T13', 'L1'): 1.0, ('L1', 'L2'): 1.0, ('L2', 'L3'): 1.0, ('L3', 'L4'): 1.0,
                ('L4', 'L5'): 1 - tr.P_L6, ('L4', 'L5*'): tr.P_L6, ('L5', 'S1'): 1.0, ('L5*', 'L6'): 1.0,
                ('L6', 'S1'): 1.0})
    for (a, b), p in one.items():
        no_skip[I[a], I[b]] = math.log(p)
    four = base.copy()
    four[I['L4'], I['S1']] = np.logaddexp(four[I['L4'], I['S1']], math.log(0.03))
    four_ns = no_skip.copy()
    four_ns[I['L4'], I['S1']] = math.log(0.03)
    return {'base': base, 'no_skip': no_skip, 'four_lumbar': four, 'no_skip_four_lumbar': four_ns}

def main():
    which, mode = sys.argv[1], sys.argv[2]
    only = set(sys.argv[3:])
    rows = {r['scan']: r for r in csv.DictReader(open(tr.SPLIT_CSV))}
    if which == 'verse_test':
        dataset, scans = 'verse', [s for s, r in rows.items() if r['split'] == 'test']
    elif which == 'val':
        dataset, scans = 'verse', [s for s, r in rows.items() if r['split'] == 'val']
    elif which == 'train_trans':
        dataset, scans = 'verse', [s for s, r in rows.items() if r['split'] == 'train' and r['anatomy'] != 'normal']
    else:
        dataset = 'rsna'
        scans = sorted(f[len('rsna__'):-4] for f in os.listdir(f'{DATA}/cache_1.5mm/{mode}')
                       if f.startswith('rsna__') and f.endswith('.npz') and not f.endswith('.tokens.npz'))
    if only:
        scans = [s for s in scans if s in only]
    ck = torch.load(f'{DATA}/level/checkpoint_best.pth', map_location=dev, weights_only=True)
    model = tr.LevelModel().to(dev)
    model.load_state_dict(ck['model'])
    model.eval()
    grams = {k: torch.from_numpy(v) for k, v in variants().items()}
    od = f'{OUT}/{which}__{mode}' + ('_droptiny' if os.environ.get('DROP_TINY') else '')
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    for i, s in enumerate(scans):
        p = tr.cache_path(f'{DATA}/cache_1.5mm', mode, dataset, s)
        if not os.path.exists(p):
            print('missing', s, flush=True)
            continue
        st = tr.Scan(p, dev, rows.get(s))
        if not st.n:
            continue
        views = tr.val_views(st) if (which == 'val' or mode == 'gt') else [tr.sample_view(st, None, full=True)]
        if os.environ.get('DROP_TINY'):
            v0, view0, h0 = views[0]
            keep = [ids for j, ids in enumerate(v0) if not (0 < j < len(v0) - 1 and st.source[ids[0]]
                    and st.voxels07[ids[0]] * 0.343 / 1000 < 3.0)]
            views = [(keep, view0, h0)]
        res = {}
        for vi, (verts, view, hidden) in enumerate(views):
            with torch.no_grad():
                inp = tr.batch_inputs([(st, verts, view, list(hidden), False, None)], dev)
                level, region, junction, mask, em = tr.forward_batch(model, inp)
                for g, T in grams.items():
                    path, marg = tr.crf_decode(em, mask, T)
                    res[f'v{vi}_{g}_states'] = path[0].numpy()
                    res[f'v{vi}_{g}_probs'] = tr.out_probs(marg[0]).numpy()
            res[f'v{vi}_level'] = level[0].float().numpy()
            res[f'v{vi}_region'] = region[0].float().numpy()
            res[f'v{vi}_junction'] = junction[0].float().numpy()
            res[f'v{vi}_em'] = em[0].float().numpy()
            res[f'v{vi}_lm'] = inp['lm'].numpy()
            res[f'v{vi}_ids'] = np.array([ids[0] for ids in verts])
            res[f'v{vi}_labels'] = np.array([st.labels[ids[0]] for ids in verts])
            res[f'v{vi}_allowed'] = np.array([st.allowed[ids[0]] for ids in verts])
        np.savez(f'{od}/{s}.npz', n_views=len(views), source=st.source[st.idx], ts_label=st.ts_label[st.idx],
                 zlo=st.zlo[st.idx], zhi=st.zhi[st.idx], voxels07=st.voxels07[st.idx], size=st.size[st.idx],
                 fov=np.array(st.fov), anatomy=st.anatomy, **res)
        if (i + 1) % 10 == 0:
            print(f'{which} {mode}: {i + 1}/{len(scans)} ({time.time() - t0:.0f} s)', flush=True)
    print(f'done {which} {mode}: {len(scans)} scans ({time.time() - t0:.0f} s)', flush=True)

main()
