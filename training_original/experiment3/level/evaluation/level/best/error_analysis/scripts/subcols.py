"""Sub-column errors by anchors in view + confidence of wrong vs right predictions (gt mode)."""
import glob, os, sys, collections
import numpy as np
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level')
import training as tr
OUT = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/model_out'
LM = tr.LM
for which in sys.argv[1:]:
    files = glob.glob(f'{OUT}/{which}__gt/*.npz')
    by = collections.defaultdict(lambda: [0, 0])
    conf = {'right': [], 'wrong': []}
    conf_full = {'right': [], 'wrong': []}
    examples = []
    for f in files:
        d = dict(np.load(f, allow_pickle=True))
        for vi in range(int(d['n_views'])):
            lab = d[f'v{vi}_labels']
            st = d[f'v{vi}_base_states']
            probs = d[f'v{vi}_base_probs']
            pred = np.array([tr.STATES[x][1] for x in st])
            lm = d[f'v{vi}_lm']
            labs = set(int(x) for x in lab if x)
            anchors = []
            if 1 in labs or 2 in labs or lm[:, LM['skull_seen']].max() > 0:
                anchors.append('C1/C2')
            if 7 in labs and 8 in labs:
                anchors.append('C7-T1')
            if 20 in labs and (19 in labs or 28 in labs or 18 in labs):
                anchors.append('T-L')
            if tr.SACRUM in labs:
                anchors.append('sacrum')
            key = '+'.join(anchors) if anchors else 'none'
            m = (lab > 0) & (lab != tr.SACRUM)
            pm = probs.max(1)
            for j in np.nonzero(m)[0]:
                ok = pred[j] == lab[j]
                (conf if vi else conf_full)['right' if ok else 'wrong'].append(pm[j])
            if vi == 0:
                continue
            r = int((pred[m] == lab[m]).sum()); n = int(m.sum())
            by[key][0] += r; by[key][1] += n
            if r < n:
                examples.append((os.path.basename(f)[:-4], key, ' '.join(tr.VERSE_NAME[int(x)] for x in lab[m]), ' '.join(tr.VERSE_NAME[int(x)] for x in pred[m]), float(pm[m].mean())))
    print(f'===== {which}: sub-columns by anchors in view (vertebrae right / total)')
    for k, (r, n) in sorted(by.items(), key=lambda x: -x[1][1]):
        print(f'   {k:<28} {r}/{n} ({100*r/n:.1f} %)')
    for nm, c in (('whole columns', conf_full), ('sub-columns', conf)):
        w, rr = np.array(c['wrong']), np.array(c['right'])
        if len(w):
            print(f'   {nm}: wrong vertebrae {len(w)}, their max probability median {np.median(w):.2f}, > 0.9: {np.mean(w > 0.9)*100:.0f} % | right: median {np.median(rr):.2f}, < 0.9: {np.mean(rr < 0.9)*100:.1f} %')
    print('   wrong sub-columns:')
    for e in sorted(examples, key=lambda x: x[1])[:40]:
        print(f'     {e[0]:<28} [{e[1]}] gt {e[2]} | pred {e[3]} | mean p {e[4]:.2f}')
