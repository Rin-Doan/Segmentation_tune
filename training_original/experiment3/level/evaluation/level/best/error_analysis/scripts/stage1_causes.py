"""Wrong ground-truth vertebrae in stage-1 mode -> segmentation (token) vs level-model causes."""
import csv, collections, sys
EV = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best'
for which in ('verse_test', 'rsna'):
    for mode in ('gt', 'stage1'):
        toks = collections.defaultdict(dict)
        seqs = collections.defaultdict(list)
        for r in csv.DictReader(open(f'{EV}/{which}/{mode}/per_token.csv')):
            toks[r['scan']][int(r['token'])] = r
            seqs[r['scan']].append(r)
        gt_wrong = collections.Counter()
        tok_acc = [0, 0]
        per_scan = collections.defaultdict(collections.Counter)
        for s, L in seqs.items():
            for t in L:
                if t['label'] and t['label'] != 'S1':
                    tok_acc[0] += t['right'] == '1'; tok_acc[1] += 1
        vrows = list(csv.DictReader(open(f'{EV}/{which}/{mode}/per_vertebra.csv')))
        gt_tok = collections.defaultdict(set)
        for v in vrows:
            if float(v['token_share']) >= 0.5:
                gt_tok[v['scan']].add(int(v['token']))
        for v in vrows:
            if v['right'] == '1':
                continue
            s = v['scan']
            if v['pred'] == 'missed':
                c = 'missed (no token holds >= 50 %)'
            else:
                t = toks[s][int(v['token'])]
                if t['label'] == 'S1':
                    c = 'merged into the TS sacrum token (TS calls it S1)'
                elif t['label'] != v['level']:
                    c = 'token is mostly another vertebra (merge / leak)' if t['label'] else 'token holds no vertebra majority (mixed)'
                else:
                    # does the scan have token problems (unlabelled inner tokens, a GT vertebra split / merged)?
                    labs = [x['label'] for x in seqs[s]]
                    inner = labs[1:-1]
                    n_unl_inner = sum(1 for i, x in enumerate(labs) if not x and 0 < i < len(labs) - 1 and any(labs[:i]) and any(labs[i + 1:]))
                    dup = len([x for x in labs if x]) != len(set(x for x in labs if x))
                    bad = n_unl_inner > 0 or dup or any(r2['right'] == '0' and r2['pred'] == 'missed' for r2 in vrows if r2['scan'] == s)
                    other_seg = any(toks[s][int(r2['token'])]['label'] != r2['level'] for r2 in vrows if r2['scan'] == s and r2['pred'] != 'missed' and float(r2['token_share']) >= 0.5)
                    c = 'token right, count shifted by a token error elsewhere' if (bad or other_seg) else 'token right, level model wrong'
            gt_wrong[c] += 1
            per_scan[s][c] += 1
        n_wrong = sum(gt_wrong.values())
        print(f'== {which} {mode}: {n_wrong} wrong GT vertebrae in {len(per_scan)} scans; tokens labelled right (own majority label, sacrum excluded): {tok_acc[0]}/{tok_acc[1]} ({100*tok_acc[0]/tok_acc[1]:.1f} %)')
        for c, n in gt_wrong.most_common():
            sc = sum(1 for x in per_scan.values() if c in x)
            print(f'   {n:3d} vertebrae / {sc:2d} scans  {c}')
