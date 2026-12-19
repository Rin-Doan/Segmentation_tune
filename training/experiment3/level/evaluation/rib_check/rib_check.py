"""Rib check for experiment3/level: which ground-truth vertebra touches a rib, which one owns it.

Inputs: the gt-mode level caches (<out>/cache_1.5mm/gt: vertebra masks on the 1.5 mm grid, the rib contacts the model
reads) and TotalSegmentator's rib labels of landmarks.py (1-12 left ribs, 13-24 right ribs, whole scan, 1.5 mm).

  touching  training.py's rule (the model's rib features): >= MIN_CONTACT_VOX rib voxels within CONTACT_MM of the
            vertebra; rib-bearing = a touching rib (the main one per side: most such voxels) >= RIB_MIN_MM long.
            A rib can touch two vertebrae (its head sits on the disc between them).
  owns      exclusive: each rib piece belongs to the ONE vertebra with the most of its voxels within CONTACT_MM.
Expected from the ground truth: T1 .. T12 / T13 bear ribs, C1 .. C7 and L1 .. L6 do not.
Also: the TotalSegmentator rib number of each touching / owned rib (never a model input) vs the vertebra's level.

  uv run python evaluation/rib_check/rib_check.py [--workers 6]     # from experiment3/level, CPU only (~30 s)
  -> evaluation/rib_check/per_vertebra.csv (every labelled vertebra, VerSe all splits + RSNA2022), summary.md
  rib_figure.py: coronal projections of single scans (figures/).
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage

CODE = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level'
DATA = '/home/rindoan/Documents/PhD/Data/segmentation/experiment3'
CACHE = f'{DATA}/level/cache_1.5mm/gt'
LANDMARKS = f'{DATA}/landmarks'
EVAL = f'{CODE}/evaluation/level_no_sacrum/best'        # level model results (gated decoder) to cross-reference
CONTACT_MM, MIN_CONTACT_VOX, RIB_SEARCH_MM, MIN_RIB_VOX, RIB_MIN_MM = 8.0, 3, 30.0, 30, 15.0   # = training.py

NAME = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
        **{i: f'L{i - 19}' for i in range(20, 26)}, 28: 'T13'}
ORDER = list(range(1, 20)) + [28] + list(range(20, 26))
THORACIC = set(range(8, 20)) | {28}
SIDES = ('left', 'right')


def rib_name(lab):
    return f'{lab}L' if lab <= 12 else f'{lab - 12}R'


def rib_pieces(ribs_full):
    """As training.rib_table, same order: (TS label, bounding box, mask) per connected piece >= MIN_RIB_VOX."""
    out = []
    for lab, bb in enumerate(ndimage.find_objects(np.where((ribs_full >= 1) & (ribs_full <= 24), ribs_full, 0)), 1):
        if bb is None:
            continue
        cc, _ = ndimage.label(ribs_full[bb] == lab, structure=np.ones((3, 3, 3), bool))
        for c, cbb in enumerate(ndimage.find_objects(cc), 1):
            m = cc[cbb] == c
            if m.sum() >= MIN_RIB_VOX:
                out.append((lab, tuple(slice(o.start + i.start, o.start + i.stop) for o, i in zip(bb, cbb)), m))
    return out


def scan_rows(job):
    dataset, scan, split, anatomy = job
    d = np.load(f'{CACHE}/{dataset}__{scan}.npz')
    meta = json.loads(str(d['meta']))
    sp = np.array(meta['spacing'], np.float64)
    n = tuple(meta['full_shape'])
    lo, hi = d['lo'], d['hi']
    labels, keep, con = d['labels'], d['keep'], d['contacts']
    zlo, zhi = d['zlo'], d['zhi']
    rib_len, rib_cut, rib_side = d['rib_len'], d['rib_cut'], d['rib_side']
    ribs_full = np.asarray(nib.load(f'{LANDMARKS}/{dataset}/ribs/{scan}.nii.gz').dataobj).astype(np.uint8)
    pcs = rib_pieces(ribs_full)
    R = len(pcs)
    if R != len(rib_side) or any((lab > 12) != bool(s) for (lab, _, _), s in zip(pcs, rib_side)):
        raise RuntimeError(f'{scan}: {R} rib pieces vs {len(rib_side)} in the cache')
    rid = np.zeros(n, np.int16)
    for i, (_, bb, m) in enumerate(pcs):
        rid[bb][m] = i + 1
    del ribs_full
    inst_full = np.zeros(n, np.uint8)
    inst_full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = d['inst']
    n_tok = len(labels)
    C = np.zeros((n_tok, R + 1), np.int64)                 # rib voxels within CONTACT_MM, per vertebra and rib
    D = np.full((n_tok, R + 1), np.inf)                    # nearest voxel of each rib (mm)
    pad = int(math.ceil(RIB_SEARCH_MM / sp.min())) + 1
    for k, bb in enumerate(ndimage.find_objects(inst_full, max_label=n_tok)):
        if bb is None or not keep[k]:
            continue
        box = tuple(slice(max(0, s.start - pad), min(N, s.stop + pad)) for s, N in zip(bb, n))
        r = rid[box]
        if not r.any():
            continue
        dist = ndimage.distance_transform_edt(inst_full[box] != k + 1, sampling=sp)
        m = r > 0
        rr, dd = r[m].astype(np.int64), dist[m]
        C[k] = np.bincount(rr[dd <= CONTACT_MM], minlength=R + 1)
        np.minimum.at(D[k], rr, dd)
    C[:, 0] = 0
    # exclusive owner of each rib: the vertebra with the most of its voxels within CONTACT_MM (>= MIN_CONTACT_VOX)
    owner = np.full(R + 1, -1)
    for r in range(1, R + 1):
        if C[:, r].max() >= MIN_CONTACT_VOX:
            owner[r] = int(C[:, r].argmax())
    # check: training.py's contact numbers (count, main rib) are reproduced
    mism = 0
    for k in range(n_tok):
        if not keep[k]:
            continue
        for s in (0, 1):
            cs = np.where(rib_side == s, C[k, 1:], 0)
            cand = np.nonzero(cs >= MIN_CONTACT_VOX)[0]
            n_c = len(cand)
            main = int(cand[cs[cand].argmax()]) if n_c else -1
            if n_c != int(con[k, s, 0]) or main != int(con[k, s, 1]):
                mism += 1
    edge_top = zlo + lo[0] <= 0
    edge_bot = zhi + lo[0] >= n[0] - 1
    rows = []
    for k in range(n_tok):
        lab = int(labels[k])
        if not keep[k] or lab not in NAME:
            continue
        row = dict(dataset=dataset, split=split, scan=scan, anatomy=anatomy, token=k, level=NAME[lab], number=lab,
                   expected='rib' if lab in THORACIC else 'none',
                   at_edge='top' if edge_top[k] else 'bottom' if edge_bot[k] else '')
        bearing = owns = False
        for s, sn in enumerate(SIDES):
            n_c, main, dz, dmin, _ = con[k, s]
            main = int(main)
            row[f'{sn}_touching'] = int(n_c)
            touch = [r for r in range(R) if rib_side[r] == s and C[k, r + 1] >= MIN_CONTACT_VOX]
            row[f'{sn}_touching_ribs'] = ' '.join(f'{rib_name(pcs[r][0])}:{rib_len[r]:.0f}mm/{C[k, r + 1]}v'
                                                  for r in sorted(touch, key=lambda r: -C[k, r + 1]))
            row[f'{sn}_main'] = rib_name(pcs[main][0]) if main >= 0 else ''
            row[f'{sn}_main_mm'] = round(float(rib_len[main]), 1) if main >= 0 else ''
            row[f'{sn}_main_cut'] = int(rib_cut[main]) if main >= 0 else ''
            row[f'{sn}_main_dz'] = round(float(dz), 1) if main >= 0 else ''
            # owner of the main touching rib (exclusive rule): this vertebra or a neighbour
            if main >= 0:
                o = owner[main + 1]
                other = NAME.get(int(labels[o]), f'token{o}') if o >= 0 else ''
                row[f'{sn}_main_owner'] = 'self' if o == k else other
            else:
                row[f'{sn}_main_owner'] = ''
            row[f'{sn}_nearest_mm'] = round(float(dmin), 1) if dmin < RIB_SEARCH_MM else ''
            own = [r for r in range(R) if rib_side[r] == s and owner[r + 1] == k]
            row[f'{sn}_owned'] = ' '.join(f'{rib_name(pcs[r][0])}:{rib_len[r]:.0f}mm' for r in own)
            b = main >= 0 and rib_len[main] >= RIB_MIN_MM
            o_ = any(rib_len[r] >= RIB_MIN_MM for r in own)
            row[f'{sn}_bearing'], row[f'{sn}_owns'] = int(b), int(o_)
            bearing |= b
            owns |= o_
        row['bearing'], row['owns'] = int(bearing), int(owns)
        rows.append(row)
    return scan, rows, mism, R


def reason(row):
    """Why a vertebra disagrees with the expected anatomy under training.py's rule ('' = agrees)."""
    exp = row['expected'] == 'rib'
    if exp == bool(row['bearing']):
        return ''
    if exp:                                                   # thoracic, not rib-bearing
        near = [row[f'{s}_nearest_mm'] for s in SIDES if row[f'{s}_nearest_mm'] != '']
        if row['left_touching'] or row['right_touching']:
            why = f'touching rib < {RIB_MIN_MM:.0f} mm'
        elif near:
            why = f'nearest rib {min(near):.0f} mm away (> {CONTACT_MM:.0f})'
        else:
            why = f'no rib within {RIB_SEARCH_MM:.0f} mm'
        return why + (f' (vertebra at the scan {row["at_edge"]})' if row['at_edge'] else '')
    owners = {row[f'{s}_main_owner'] for s in SIDES if row[f'{s}_bearing']}
    if 'self' in owners:
        return 'owns the rib (more of it within 8 mm than any other vertebra)'
    return f'touches the rib of {"/".join(sorted(owners))}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = []
    with open(f'{CODE}/split.csv') as f:
        for r in csv.DictReader(f):
            jobs.append(('verse', r['scan'], r['split'], r['anatomy']))
    rsna_anat = {}
    with open(f'{EVAL}/rsna/gt/per_scan.csv') as f:
        for r in csv.DictReader(f):
            rsna_anat[r['scan']] = r['anatomy']
    for fn in sorted(os.listdir(CACHE)):
        if fn.startswith('rsna__') and fn.endswith('.npz') and not fn.endswith('.tokens.npz'):
            s = fn[len('rsna__'):-4]
            jobs.append(('rsna', s, 'rsna', rsna_anat.get(s, 'normal')))
    jobs = [j for j in jobs if os.path.exists(f'{CACHE}/{j[0]}__{j[1]}.npz')]
    print(f'{len(jobs)} scans', flush=True)
    rows, mism, n_ribs = [], 0, 0
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (scan, rr, mm, R) in enumerate(ex.map(scan_rows, jobs, chunksize=2)):
            rows.extend(rr)
            mism += mm
            n_ribs += R
            if (i + 1) % 50 == 0:
                print(f'  {i + 1}/{len(jobs)}', flush=True)
    print(f'{len(rows)} labelled vertebrae, {n_ribs} rib pieces; contact numbers differing from the cache: {mism}')
    # level model results (gated decoder): right / wrong per test vertebra
    right = {}
    for key in ('verse_test', 'rsna'):
        with open(f'{EVAL}/{key}/gt/per_vertebra.csv') as f:
            for r in csv.DictReader(f):
                right[(r['scan'], r['level'])] = r['right']
    for r in rows:
        r['reason'] = reason(r)
        r['level_model_right'] = right.get((r['scan'], r['level']), '')
    keys = list(rows[0].keys())
    with open(f'{args.out}/per_vertebra.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(f'{args.out}/summary.md', 'w') as f:
        f.write(summary(rows))
    print(f'-> {args.out}/per_vertebra.csv, summary.md')


GROUPS = [('VerSe train+val', ('train', 'val')), ('VerSe test', ('test',)), ('RSNA2022', ('rsna',))]


def pct(a, b):
    return f'{100 * a / b:.0f} %' if b else '-'


def summary(rows):
    L = []
    L.append('# Rib check: which vertebra touches a rib\n')
    L.append('Ground-truth vertebrae (gt caches of experiment3/level) and TotalSegmentator\'s ribs (landmarks.py). '
             f'**touching** = training.py\'s rule, what the model reads: >= {MIN_CONTACT_VOX} rib voxels within '
             f'{CONTACT_MM:.0f} mm; **rib-bearing** = the touching rib (the main one per side) is >= '
             f'{RIB_MIN_MM:.0f} mm '
             'long (whole column in view). **owns** = each rib piece belongs to the one vertebra with the most of its '
             f'voxels within {CONTACT_MM:.0f} mm. Expected: T1-T12 / T13 rib-bearing, C1-C7 and L1-L6 not. '
             'Script: rib_check.py; every vertebra: per_vertebra.csv.\n')
    L.append('## Rib-bearing vertebrae per level (training.py rule)\n')
    present = [NAME[n] for n in ORDER if any(r['number'] == n for r in rows)]
    L.append('| level | ' + ' | '.join(g for g, _ in GROUPS) + ' |')
    L.append('|---|' + '---|' * len(GROUPS))
    for lev in present:
        cells = []
        for _, sp in GROUPS:
            s = [r for r in rows if r['level'] == lev and r['split'] in sp]
            cells.append(f'{sum(r["bearing"] for r in s)}/{len(s)} ({pct(sum(r["bearing"] for r in s), len(s))})'
                         if s else '')
        L.append(f'| {lev} | ' + ' | '.join(cells) + ' |')
    L.append('')
    L.append('Per side (all groups), thoracic vertebrae whose rib on that side is not counted:\n')
    L.append('| level | left | right |')
    L.append('|---|---|---|')
    for lev in [NAME[n] for n in ORDER if n in THORACIC] :
        s = [r for r in rows if r['level'] == lev]
        if s:
            L.append(f'| {lev} | ' + ' | '.join(f'{sum(1 - r[f"{sd}_bearing"] for r in s)}/{len(s)}' for sd in SIDES)
                     + ' |')
    L.append('')
    L.append('## Disagreements with the anatomy (training.py rule), by reason\n')
    L.append('| group | level | reason | vertebrae |')
    L.append('|---|---|---|---|')
    for g, sp in GROUPS:
        cnt = defaultdict(int)
        for r in rows:
            if r['split'] in sp and r['reason']:
                why = r['reason']
                if why.startswith('nearest rib'):
                    edge = ' (scan edge)' if 'scan' in why else ''
                    why = f'nearest rib {CONTACT_MM:.0f}-{RIB_SEARCH_MM:.0f} mm away{edge}'
                cnt[(r['number'], why)] += 1
        for (n, why), c in sorted(cnt.items(), key=lambda x: (ORDER.index(x[0][0]), x[0][1])):
            L.append(f'| {g} | {NAME[n]} | {why} | {c} |')
    L.append('')
    L.append('## Test sets: every disagreeing vertebra and the level model (level_no_sacrum best, gated decoder, gt '
             'vertebrae)\n')
    L.append('| set | scan | level | level model | left: touching ribs (TS number:length/voxels) / nearest | right | '
             'reason |')
    L.append('|---|---|---|---|---|---|---|')
    for r in rows:
        if r['split'] in ('test', 'rsna') and r['reason']:
            near = {sd: '>30' if r[f'{sd}_nearest_mm'] == '' else r[f'{sd}_nearest_mm'] for sd in SIDES}
            side = [f'{r[f"{sd}_touching_ribs"] or "-"} / {near[sd]} mm' for sd in SIDES]
            res = {'1': 'right', '0': '**wrong**'}.get(str(r['level_model_right']), '')
            L.append(f'| {r["split"]} | {r["scan"]} | {r["level"]} | {res} | {side[0]} | {side[1]} | {r["reason"]} |')
    L.append('')
    # TotalSegmentator rib numbers vs levels (owned ribs >= RIB_MIN_MM)
    off = defaultdict(lambda: defaultdict(int))
    for r in rows:
        lev = r['level']
        t = int(lev[1:]) if lev.startswith('T') else 0 if lev == 'C7' else 13 if lev == 'L1' else None
        if t is None:
            continue
        g = next(g for g, sp in GROUPS if r['split'] in sp)
        for sd in SIDES:
            for it in r[f'{sd}_owned'].split():
                name, ln = it.split(':')
                if float(ln[:-2]) >= RIB_MIN_MM:
                    off[g][int(name[:-1]) - t] += 1
    L.append('## TotalSegmentator\'s rib number vs the level of the vertebra owning the rib (never a model input)\n')
    L.append('| group | number = level | one higher | one lower |')
    L.append('|---|---|---|---|')
    for g, _ in GROUPS:
        o = off[g]
        tot = sum(o.values())
        L.append(f'| {g} | {o[0]} ({pct(o[0], tot)}) | {o[1]} | {o[-1]} |')
    L.append('')
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
