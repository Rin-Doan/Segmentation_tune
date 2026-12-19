"""Frequency of rib-feature failures and tiny tokens per split (gt-mode caches, whole-column view)."""
import csv, glob, json, os, sys, collections
import numpy as np
import torch
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level')
import training as tr
CACHE = '/home/rindoan/Documents/PhD/Data/segmentation/experiment3/level/cache_1.5mm'
rows = {r['scan']: r for r in csv.DictReader(open(tr.SPLIT_CSV))}
LM = tr.LM
mode = sys.argv[1] if len(sys.argv) > 1 else 'gt'
C = collections.defaultdict(collections.Counter)
tiny = collections.defaultdict(list)
for p in sorted(q for q in glob.glob(f'{CACHE}/{mode}/verse__*.npz') if not q.endswith('.tokens.npz')):
    s = os.path.basename(p)[len('verse__'):-4]
    r = rows.get(s)
    if r is None:
        continue
    sp = r['split']
    st = tr.Scan(p, torch.device('cpu'), r)
    if not st.n:
        continue
    verts, view, _ = tr.sample_view(st, None, full=True)
    lm = tr.landmark_vectors(st, verts, view, False)
    ids = [v[0] for v in verts]
    lab = [int(st.labels[k]) for k in ids]
    pos = {l: j for j, l in enumerate(lab) if l}
    levels = set(st.levels)
    # C7 flagged rib-bearing, and whether its main rib is the same piece as T1's
    if 7 in pos:
        j = pos[7]
        C[sp]['C7'] += 1
        if lm[j, LM['rib_bearing']]:
            C[sp]['C7_ribbed'] += 1
            if 8 in pos:
                k7, k1 = ids[j], ids[pos[8]]
                same = any(st.contacts[k7, sd, 1] >= 0 and st.contacts[k7, sd, 1] == st.contacts[k1, sd, 1] for sd in (0, 1))
                C[sp]['C7_ribbed_same_rib_as_T1'] += same
    # last thoracic (T12, or T13 / T11 in transitional spines) without a detected rib
    last_t = 28 if 28 in levels else 19 if 19 in levels and 20 in levels else 18 if 18 in levels and 20 in levels and 19 not in levels else None
    if last_t in pos:
        j = pos[last_t]
        C[sp]['last_thoracic'] += 1
        if not lm[j, LM['rib_bearing']]:
            C[sp]['last_thoracic_no_rib'] += 1
            g = min(lm[j, LM['rib_gap_left']], lm[j, LM['rib_gap_right']]) * 20
            C[sp]['last_thoracic_no_rib_gap<=15mm'] += g <= 15
    if 20 in pos:
        C[sp]['L1'] += 1
        C[sp]['L1_ribbed'] += int(lm[pos[20], LM['rib_bearing']])
    # tiny tokens
    for j, k in enumerate(ids):
        ml = st.voxels07[k] * 0.343 / 1000
        if ml < 3:
            edge = 'edge' if j in (0, len(ids) - 1) else 'inner'
            tiny[sp].append((s, j, edge, 'TS' if st.source[k] else 'parts', round(float(ml), 2), tr.VERSE_NAME.get(lab[j], '-') if lab[j] else '-'))
            C[sp][f'tokens<3ml_{edge}'] += 1
    C[sp]['scans'] += 1
    C[sp]['tokens'] += len(ids)
for sp in ('train', 'val', 'test'):
    c = C[sp]
    print(f"{sp:<5} scans {c['scans']}, tokens {c['tokens']} | C7 rib-bearing {c['C7_ribbed']}/{c['C7']} (same rib piece as T1: {c['C7_ribbed_same_rib_as_T1']}) | "
          f"last thoracic without rib {c['last_thoracic_no_rib']}/{c['last_thoracic']} (a rib 8-15 mm away: {c['last_thoracic_no_rib_gap<=15mm']}) | "
          f"L1 rib-bearing {c['L1_ribbed']}/{c['L1']} | tokens < 3 ml: edge {c['tokens<3ml_edge']}, inner {c['tokens<3ml_inner']}")
for sp in ('train', 'val', 'test'):
    inner = [t for t in tiny[sp] if t[2] == 'inner']
    print(sp, 'inner tokens < 3 ml:', inner[:12], '...' if len(inner) > 12 else '')
