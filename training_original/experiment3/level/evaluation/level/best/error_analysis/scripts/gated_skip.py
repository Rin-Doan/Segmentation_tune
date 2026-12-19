"""What-if decode: the skip transition only where geometry suggests a missing / merged vertebra.
Uses saved emissions; gate_j = gap(j, j+1) > G * median gap, or token j or j+1 taller than H * median height."""
import csv, glob, os, sys, collections
import numpy as np
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level')
import training as tr
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/scripts')
OUT = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/model_out'
EV = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best'
LM = tr.LM
import importlib.util
spec = importlib.util.spec_from_file_location('rm', '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/scripts/run_model_cpu.py')
src = open('/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/scripts/run_model_cpu.py').read().split('def main')[0]
ns = {}
exec(src, ns)
V = ns['variants']()
FULL, ONE = V['base'], V['no_skip']

def viterbi(em, gates):
    L, S = em.shape
    score = em[0].copy(); back = []
    for t in range(1, L):
        T = FULL if gates[t - 1] else ONE
        cand = score[:, None] + T
        back.append(cand.argmax(0)); score = cand.max(0) + em[t]
    path = [int(score.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    return path[::-1]

def gates_for(lm, G, H):
    L = len(lm)
    gap = lm[:, LM['gap_down']] * 40
    h = lm[:, LM['height']] * 50
    full_h = h[(lm[:, LM['cut_top']] == 0) & (lm[:, LM['cut_bottom']] == 0)]
    mh = np.median(full_h) if len(full_h) else np.median(h)
    g = gap[:-1]
    mg = np.median(g) if len(g) else 1.0
    out = []
    for j in range(L - 1):
        out.append(g[j] > G * mg or h[j] > H * mh or h[j + 1] > H * mh)
    return out

def score_set(which, mode, G, H, tag=''):
    files = {os.path.basename(f)[:-4]: f for f in glob.glob(f'{OUT}/{which}__{mode}{tag}/*.npz')}
    res = {}
    for s, f in files.items():
        d = dict(np.load(f, allow_pickle=True))
        out = []
        for vi in range(int(d['n_views'])):
            em = d[f'v{vi}_em']; lm = d[f'v{vi}_lm']
            p = viterbi(em, gates_for(lm, G, H)) if G else list(d[f'v{vi}_base_states'])
            out.append((d[f'v{vi}_ids'], np.array([tr.STATES[x][1] for x in p]), d[f'v{vi}_labels']))
        res[s] = out
    return res

def evaluate(which, mode, res):
    if which in ('val',):
        full = [0, 0]; sub = [0, 0]; sac = [0, 0]
        for s, views in res.items():
            for vi, (ids, pred, lab) in enumerate(views):
                m = (lab > 0) & (lab != tr.SACRUM)
                t = full if vi == 0 else sub
                t[0] += int((pred[m] == lab[m]).sum()); t[1] += int(m.sum())
                sm = lab == tr.SACRUM
                sac[0] += int((pred[sm] == tr.SACRUM).sum()); sac[1] += int(sm.sum())
        return f'full {100*full[0]/full[1]:.1f} %  sub {100*sub[0]/sub[1]:.1f} %  sacrum token S1 {sac[0]}/{sac[1]}'
    vrows = list(csv.DictReader(open(f'{EV}/{which}/{mode}/per_vertebra.csv')))
    right = 0; per = collections.defaultdict(list)
    for v in vrows:
        ids, pred, lab = res[v['scan']][0]
        ids = list(ids); t = int(v['token']); p = 0
        if float(v['token_share']) >= 0.5 and t in ids:
            p = pred[ids.index(t)]
        ok = p == int(v['number']); right += ok; per[v['scan']].append(ok)
    sac = [0, 0]; sub = [0, 0]
    for s, views in res.items():
        for vi, (ids, pred, lab) in enumerate(views):
            sm = lab == tr.SACRUM
            if vi == 0:
                sac[0] += int((pred[sm] == tr.SACRUM).sum()); sac[1] += int(sm.sum())
            else:
                m = (lab > 0) & (lab != tr.SACRUM)
                sub[0] += int((pred[m] == lab[m]).sum()); sub[1] += int(m.sum())
    return (f'{right}/{len(vrows)} ({100*right/len(vrows):.1f} %), scans {sum(all(x) for x in per.values())}/{len(per)}'
            + (f', sub-columns {100*sub[0]/sub[1]:.1f} %' if sub[1] else '') + f', sacrum token S1 {sac[0]}/{sac[1]}')

for G, H in ((None, None), (1.45, 1.6), (1.3, 1.5)):
    name = 'base CRF (skip anywhere)' if G is None else f'skip only if gap > {G}x or height > {H}x median'
    print(f'--- {name}')
    for which, mode in (('val', 'gt'), ('verse_test', 'gt'), ('verse_test', 'stage1'), ('rsna', 'gt'), ('rsna', 'stage1')):
        print(f'   {which:<10} {mode:<6} {evaluate(which, mode, score_set(which, mode, G, H))}')
# no-skip reference with sacrum-token check
