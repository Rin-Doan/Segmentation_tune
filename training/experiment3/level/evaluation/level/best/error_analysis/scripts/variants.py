"""Sanity check vs test.py + vertebra accuracy under CRF grammar variants (diagnostic only)."""
import csv, glob, os, sys, collections
import numpy as np
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level')
import training as tr
OUT = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/model_out'
EV = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best'
G = ['base', 'no_skip', 'four_lumbar', 'no_skip_four_lumbar']
NAME = lambda v: tr.VERSE_NAME.get(int(v), '?')

def load(which, mode):
    return {os.path.basename(p)[:-4]: dict(np.load(p, allow_pickle=True)) for p in glob.glob(f'{OUT}/{which}__{mode}/*.npz')}

for which, mode in [('verse_test', 'gt'), ('verse_test', 'stage1'), ('rsna', 'gt'), ('rsna', 'stage1')]:
    R = load(which, mode)
    toks = collections.defaultdict(dict)
    for r in csv.DictReader(open(f'{EV}/{which}/{mode}/per_token.csv')):
        toks[r['scan']][int(r['token'])] = r['pred']
    mism = 0
    for s, d in R.items():
        lab = [NAME(tr.STATES[x][1]) for x in d['v0_base_states']]
        for k, l in zip(d['v0_ids'], lab):
            mism += toks[s].get(int(k)) != l
    vrows = list(csv.DictReader(open(f'{EV}/{which}/{mode}/per_vertebra.csv')))
    acc = {}
    scans_ok = {}
    for g in G:
        right = 0
        per_scan = collections.defaultdict(list)
        for v in vrows:
            d = R[v['scan']]
            ids = list(d['v0_ids'])
            t = int(v['token'])
            p = 0
            if float(v['token_share']) >= 0.5 and t in ids:
                p = tr.STATES[d[f'v0_{g}_states'][ids.index(t)]][1]
            ok = p == int(v['number'])
            right += ok
            per_scan[v['scan']].append(ok)
        acc[g] = right
        scans_ok[g] = sum(all(x) for x in per_scan.values())
    print(f'{which:<10} {mode:<6} mismatches vs test.py: {mism}  | ' + '  '.join(f'{g}: {acc[g]}/{len(vrows)} ({100*acc[g]/len(vrows):.1f} %), scans {scans_ok[g]}/{len(per_scan)}' for g in G))

# val (full column + 3 sub-columns) and transitional train scans: labelled tokens, SACRUM excluded
for which in ('val', 'train_trans'):
    R = load(which, 'gt')
    for g in G:
        full = [0, 0]; sub = [0, 0]; scans = 0
        for s, d in R.items():
            for vi in range(int(d['n_views'])):
                lab = d[f'v{vi}_labels']
                pr = np.array([tr.STATES[x][1] for x in d[f'v{vi}_{g}_states']])
                m = (lab > 0) & (lab != tr.SACRUM)
                tgt = full if vi == 0 else sub
                tgt[0] += int((pr[m] == lab[m]).sum()); tgt[1] += int(m.sum())
                if vi == 0:
                    scans += bool((pr[m] == lab[m]).all())
        print(f'{which:<11} {g:<20} full {full[0]}/{full[1]} ({100*full[0]/full[1]:.1f} %) scans {scans}/{len(R)}' + (f'  sub-columns {sub[0]}/{sub[1]} ({100*sub[0]/sub[1]:.1f} %)' if sub[1] else ''))
