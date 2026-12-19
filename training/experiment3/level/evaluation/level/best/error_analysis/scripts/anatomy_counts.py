"""Count column patterns (GT labels of the token sequence) per split from the gt-mode caches."""
import csv, glob, json, os, sys, collections
import numpy as np
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level')
import training as tr
CACHE = '/home/rindoan/Documents/PhD/Data/segmentation/experiment3/level/cache_1.5mm/gt'
rows = {r['scan']: r for r in csv.DictReader(open(tr.SPLIT_CSV))}
out = collections.defaultdict(collections.Counter)
lists = collections.defaultdict(list)
for p in sorted(q for q in glob.glob(f'{CACHE}/verse__*.npz') if not q.endswith('.tokens.npz')):
    d = np.load(p)
    meta = json.loads(str(d['meta']))
    s = meta['scan']
    r = rows.get(s)
    if r is None:
        continue
    idx = np.nonzero(d['keep'])[0]
    lab = d['labels'][idx]
    seq = [int(x) for x in lab]
    names = [tr.VERSE_NAME.get(x, '?') if x else '-' for x in seq]
    levels = set(meta['levels'])
    sac = [j for j, x in enumerate(seq) if x == tr.SACRUM]
    pat = []
    # last labelled token above the sacrum token
    if sac:
        j = sac[0]
        prev = [x for x in seq[:j] if x and x != tr.SACRUM]
        above = prev[-1] if prev else 0
        pat.append('above_sacrum=' + (tr.VERSE_NAME.get(above, '-') if above else 'none'))
        if above == 23 and seq[j - 1] == 23:
            pat.append('4L')
    if 18 in levels and 19 not in levels and 20 in levels:
        pat.append('11T')
    if 28 in levels:
        pat.append('T13')
    if 25 in levels:
        pat.append('L6')
    key = r['split']
    out[key]['scans'] += 1
    for q in pat:
        out[key][q] += 1
    if '4L' in pat:
        lists[key].append((s, r['anatomy'], ' '.join(names)))
for k in ('train', 'val', 'test'):
    c = out[k]
    print(k, dict(sorted(c.items())))
for k in ('train', 'val', 'test'):
    print('==', k, '4 lumbar above the sacrum:', len(lists[k]))
    for s, a, n in lists[k]:
        print('  ', s, a, '|', n)
