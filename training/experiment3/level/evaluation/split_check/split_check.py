"""Does training the level model on transitional anatomy help it name abnormal levels? (2026-12-17)

experiment3's split.csv (make_split.py) moved about half of experiment 2's transitional test subjects (L6, T13, 11
thoracic vertebrae) into train / val, so that the level model sees examples of them. This compares two level models
trained with the same recipe, on the same test scans:
  with     run level_no_sacrum:  split column 'split'      (train 245: 22 L6, 2 T13, 3 11T; val 62: 8 L6, 1 T13, 1 11T)
  without  run level_exp2_split: split column 'exp2_split' (= experiment 2's split; train 222: 6 L6, no T13 / 11T;
           val 56: 4 L6), training.py --split-column exp2_split --stop-epoch 50
Both read the same 37 landmark features, use the same 100-epoch schedule (without: stopped after epoch 50; with: the
user stopped it at 76) and checkpoint best = the best quick validation on its own val set (with: epoch 45). Decoder:
skip only at a geometric gap (SKIP_GAP 1.3).
Test scans: experiment3's VerSe test (67; all of them in experiment 2's test set too, so neither model saw them) and
RSNA2022 (87), in two modes:
  gt        the ground-truth vertebrae (experiment3 test.py --mode gt): the level model alone
  pipeline  stage 1's vertebrae from the CT (training/inference/stage2.py)
Groups: the anatomy column of split.csv, and 4L = a 'normal' scan whose ground truth ends with L4 directly above the
sacrum (TotalSegmentator calls that vertebra L5; neither split has one in train / val). Key vertebrae = the ones that
make the anatomy abnormal: L6, T13, T11 + L1 of an 11T spine, L4 of a 4L spine.

    uv run python evaluation/split_check/split_check.py       # from experiment3/level -> report.md, per_scan.csv
"""
import csv
import os
from collections import defaultdict

from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
LEVEL = os.path.dirname(os.path.dirname(HERE))                      # experiment3/level
INFERENCE = os.path.join(os.path.dirname(os.path.dirname(LEVEL)), 'inference')
RUNS = {'with': 'level_no_sacrum', 'without': 'level_exp2_split'}
SETS = ('verse_test', 'rsna')
MODES = ('gt', 'pipeline')
GROUPS = ('normal', '4L', 'L6', 'T13', '11T', 'L6+11T')
KEY_LEVELS = {'L6': ('L6',), 'T13': ('T13',), '11T': ('T11', 'L1'), 'L6+11T': ('L6', 'T11', 'L1'), '4L': ('L4',)}
TRANSITIONAL = ('L6', 'T13', '11T', 'L6+11T')


def read(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def result_dir(run, test_set, mode):
    if mode == 'gt':
        return os.path.join(LEVEL, 'evaluation', run, 'best', test_set, 'gt')
    return os.path.join(INFERENCE, 'evaluation', 'pipeline', 'stage2', run, 'best', test_set)


def four_lumbar(vrows):
    """Scans whose ground truth has L4 but no L5 / L6 and whose L4 TotalSegmentator calls L5 (L4 on the sacrum)."""
    by = defaultdict(dict)
    for r in vrows:
        by[r['scan']][r['level']] = r
    return {s for s, lv in by.items()
            if 'L4' in lv and 'L5' not in lv and 'L6' not in lv and lv['L4']['ts_pred'] == 'L5'}


def pct(a, b):
    return f'{a}/{b} ({100 * a / b:.0f} %)' if b else '-'


def main():
    data = {}                                       # (run key, set, mode) -> (scan rows, vertebra rows)
    for key, run in RUNS.items():
        for t in SETS:
            for m in MODES:
                d = result_dir(run, t, m)
                sc, vt = read(os.path.join(d, 'per_scan.csv')), read(os.path.join(d, 'per_vertebra.csv'))
                if sc:
                    data[key, t, m] = (sc, vt)
    if ('with', 'verse_test', 'gt') not in data:
        raise SystemExit('no results of the reference run (experiment3 test.py)')
    fourl = four_lumbar(data['with', 'verse_test', 'gt'][1])

    def group(r):                                   # 4L only for otherwise normal scans (601 = T13 + 4 lumbar: T13)
        anatomy = r['anatomy'] or 'normal'
        return '4L' if anatomy == 'normal' and r['scan'] in fourl else anatomy

    L = ['# Do transitional examples in training help the level model? (split check, 2026-12-17)', '',
         "with = trained on experiment 3's split (transitional scans in train / val); without = trained on experiment "
         "2's split (6 L6 in train, no T13 / 11T). Same recipe, same 37 landmark features, same test scans (see "
         f'split_check.py). 4L = ground truth ends with L4 on the sacrum ({len(fourl)} VerSe test scans, 1 is T13; '
         'no train / val scan of either split). Key vertebrae = L6, T13, T11 + L1 of 11T, L4 of 4L.', '']
    table = {}                                      # (set, scan) -> per_scan.csv row
    for t in SETS:
        for m in MODES:
            have = [k for k in RUNS if (k, t, m) in data]
            if not have:
                continue
            common = set.intersection(*({r['scan'] for r in data[k, t, m][0]} for k in have))
            scans = {k: {r['scan']: r for r in data[k, t, m][0] if r['scan'] in common} for k in have}
            verts = {k: [r for r in data[k, t, m][1] if r['scan'] in common] for k in have}
            for k in have:
                for s, r in scans[k].items():
                    table.setdefault((t, s), dict(set=t, scan=s, group=group(r)))[f'{m}_{k}'] = r['all_right']
            L += [f'## {t}, {m} vertebrae ({len(common)} scans)', '',
                  '| group | scans | ' + ' | '.join(f'{k}: scans all right' for k in have) + ' | '
                  + ' | '.join(f'{k}: key vertebrae right' for k in have) + ' | '
                  + ' | '.join(f'{k}: vertebrae right' for k in have) + ' |',
                  '|---|---|' + '---|' * (3 * len(have))]
            present = {group(r) for r in scans[have[0]].values()}
            order = [g for g in GROUPS if g in present] + sorted(present - set(GROUPS))
            for g in order + ['transitional', 'all']:
                members = (TRANSITIONAL if g == 'transitional' else order if g == 'all' else (g,))
                c_scan, c_key, c_vert = [], [], []
                n = 0
                for k in have:
                    sc = [r for r in scans[k].values() if group(r) in members]
                    vt = [r for r in verts[k] if group(r) in members]
                    kv = [r for r in vt if r['level'] in KEY_LEVELS.get(group(r), ())]
                    n = len(sc)
                    c_scan.append(pct(sum(r['all_right'] == '1' for r in sc), len(sc)))
                    c_key.append(pct(sum(r['right'] == '1' for r in kv), len(kv)) if kv else '-')
                    c_vert.append(pct(sum(r['right'] == '1' for r in vt), len(vt)))
                if n:
                    name = f'**{g}**' if g in ('transitional', 'all') else g
                    L.append(f'| {name} | {n} | ' + ' | '.join(c_scan + c_key + c_vert) + ' |')
            if len(have) == 2:
                a = {s: r['all_right'] == '1' for s, r in scans['with'].items()}
                b = {s: r['all_right'] == '1' for s, r in scans['without'].items()}
                only_with = sorted(s for s in common if a[s] and not b[s])
                only_without = sorted(s for s in common if b[s] and not a[s])
                n_disc = len(only_with) + len(only_without)
                p = binomtest(len(only_with), n_disc).pvalue if n_disc else 1.0
                L += ['', f'Paired: right only with {len(only_with)}, right only without {len(only_without)} (exact '
                      f'McNemar p = {p:.3f}); both right {sum(a[s] and b[s] for s in common)}, both wrong '
                      f'{sum(not a[s] and not b[s] for s in common)}.']
                for title, ss in (('right only with', only_with), ('right only without', only_without)):
                    if ss:
                        L.append(f'- {title}: ' + ', '.join(f'{s} ({table[t, s]["group"]})' for s in ss))
            L.append('')
    with open(os.path.join(HERE, 'report.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    cols = ['set', 'scan', 'group'] + [f'{m}_{k}' for m in MODES for k in RUNS]
    with open(os.path.join(HERE, 'per_scan.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(sorted(table.values(), key=lambda r: (r['set'], GROUPS.index(r['group'])
                                                          if r['group'] in GROUPS else 99, r['scan'])))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
