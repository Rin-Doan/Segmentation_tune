"""One row per wrong ground-truth vertebra (best checkpoint) with its cause -> ../causes.csv and counts."""
import csv, collections, os
HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.dirname(os.path.dirname(HERE))
SCAN_CAUSE = {}
for s in ('sub-verse252', 'sub-verse503_dir-ax', 'sub-verse524_dir-iso', 'sub-verse552_dir-ax', 'sub-verse591_dir-iso',
          'sub-verse594_dir-ax', 'sub-verse601', 'sub-verse627', 'sub-verse803_dir-iso'):
    SCAN_CAUSE[s] = 'four lumbar vertebrae on the sacrum (none in train/val): last one called L5'
for s in ('sub-verse544_dir-ax', 'sub-verse559', 'sub-verse636', 'sub-verse642_dir-sag'):
    SCAN_CAUSE[s] = '11 thoracic vertebrae (3 in train): last rib-bearing called T12, a mid-thoracic level skipped'
for s in ('sub-verse067', 'sub-verse507_dir-ax', 'sub-verse531', 'sub-verse582_dir-iso', 'sub-verse596_dir-ax'):
    SCAN_CAUSE[s] = 'last thoracic rib not found (> 8 mm from the vertebra): last thoracic called L1'
SCAN_CAUSE['sub-verse088'] = 'rib found on L1: L1 called T12'
SCAN_CAUSE['sub-verse646_dir-iso'] = 'first rib counted on C7: thoracic count one too high'
SCAN_CAUSE['sub-verse635'] = 'tiny TotalSegmentator fragment (0.9 ml) taken as a vertebra'
SCAN_CAUSE['sub-verse024'] = 'top of the scan: partial vertebrae, skipped level'
SCAN_CAUSE['sub-verse616_dir-iso'] = 'top of the scan: partial vertebrae + 0.9 ml fragment'
out = []
for which in ('verse_test', 'rsna'):
    for mode in ('gt', 'stage1'):
        toks = collections.defaultdict(dict)
        for r in csv.DictReader(open(f'{EV}/{which}/{mode}/per_token.csv')):
            toks[r['scan']][int(r['token'])] = r
        vrows = list(csv.DictReader(open(f'{EV}/{which}/{mode}/per_vertebra.csv')))
        by = collections.defaultdict(list)
        for v in vrows:
            by[v['scan']].append(v)
        for s, vs in by.items():
            for i, v in enumerate(vs):
                if v['right'] == '1':
                    continue
                kind = 'level model'
                if v['pred'] == 'missed':
                    kind, cause = 'segmentation', 'stage 1: no instance holds >= 50 % of the vertebra'
                else:
                    t = toks[s][int(v['token'])]
                    if t['label'] == 'S1':
                        kind, cause = 'segmentation', 'stage 1: vertebra replaced by the TotalSegmentator sacrum (TS calls it S1)'
                    elif t['label'] != v['level']:
                        kind = 'segmentation'
                        cause = ('stage 1: bottom vertebra of the scan absorbed by the instance above' if which == 'rsna' and i >= len(vs) - 2
                                 else 'stage 1: merged with / leaked into a neighbour')
                    elif mode == 'stage1' and s not in SCAN_CAUSE:
                        kind, cause = 'segmentation', 'stage 1: count shifted by a merged / split / extra instance'
                    else:
                        cause = SCAN_CAUSE.get(s, 'other')
                out.append(dict(test_set=which, mode=mode, scan=s, level=v['level'], pred=v['pred'],
                                p_pred=v['p_pred'], kind=kind, cause=cause))
with open(f'{os.path.dirname(HERE)}/causes.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)
for which in ('verse_test', 'rsna'):
    for mode in ('gt', 'stage1'):
        rows = [r for r in out if r['test_set'] == which and r['mode'] == mode]
        print(f'== {which} {mode}: {len(rows)} wrong vertebrae in {len(set(r["scan"] for r in rows))} scans')
        c = collections.Counter((r['kind'], r['cause']) for r in rows)
        for (k, cause), n in c.most_common():
            print(f'   {n:3d} vertebrae, {len(set(r["scan"] for r in rows if r["cause"] == cause)):2d} scans  [{k}] {cause}')
