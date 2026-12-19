"""Level-aware Dice of the pipeline's level maps (stage 2 output) and of zero-shot TotalSegmentator (stage 1's TS decoder
output, the same network as released TotalSegmentator) against the ground-truth vertebrae.

Dice of ground-truth vertebra L = Dice(gt == L, prediction == L) on the whole scan (0.7 mm grid of prepare.py): a
vertebra given the wrong level scores ~0 (and its bone counts against the vertebra that owns that level). The ground-truth
vertebrae are the ones stage 2 scores (its per_vertebra.csv: VerSe test 905, RSNA2022 829). The level maps hold only the
bone where stage 1's components mask has a part (body / arch / spinous) plus TS's C1 / C2, as the level model sees them.
VerSe numbers: 1-7 C1-C7, 8-19 T1-T12, 20-24 L1-L5, 25 L6, 28 T13 (TotalSegmentator never predicts L6 / T13).

    uv run python analysis/level_dice.py [--run level_no_sacrum] [--checkpoint best] [--workers 3]   # from inference/
    -> evaluation/pipeline/level_dice/<run>_<checkpoint>/{per_vertebra.csv, summary.md}
CPU only; the largest scans need ~10 GB per worker.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

DATA = '/home/rindoan/Documents/PhD/Data'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = {'verse_test': f'{DATA}/Verse/segmentations_nii', 'rsna': f'{DATA}/segmentation/agg_data/segmentations_nii'}
SET_NAMES = {'verse_test': 'VerSe test', 'rsna': 'RSNA2022'}
NAMES = {**{i: f'C{i}' for i in range(1, 8)}, **{i: f'T{i - 7}' for i in range(8, 20)},
         **{i: f'L{i - 19}' for i in range(20, 26)}, 28: 'T13'}
NUM = {v: k for k, v in NAMES.items()}


def region(lv):
    return 'cervical' if lv <= 7 else 'thoracic' if lv <= 19 or lv == 28 else 'lumbar'


def load(path):
    return np.asarray(nib.load(path).dataobj).astype(np.uint8)


def dice_by_label(g, p):
    """Per label 0..255: (2 |g = p = L|, |g = L| + |p = L|)."""
    ng = np.bincount(g.ravel(), minlength=256)
    npred = np.bincount(p.ravel(), minlength=256)
    inter = np.bincount(g[g == p].ravel(), minlength=256)
    return 2 * inter, ng + npred


def score_scan(job):
    test_set, scan, levels, lv_path, ts_path = job
    gp = next((q for q in (os.path.join(GT[test_set], scan + e) for e in ('.nii.gz', '.nii')) if os.path.exists(q)),
              None)
    if gp is None:
        raise FileNotFoundError(f'{scan}: no ground truth in {GT[test_set]}')
    g = load(gp)
    out = []
    preds = {'pipeline': load(lv_path), 'ts': load(ts_path)}
    for k, p in preds.items():
        if p.shape != g.shape:
            raise RuntimeError(f'{scan}: {k} shape {p.shape} vs gt {g.shape}')
    num = {k: dice_by_label(g, p) for k, p in preds.items()}
    for lv in levels:
        row = dict(set=test_set, scan=scan, level=NAMES[lv], region=region(lv),
                   gt_ml=round(float((g == lv).sum()) * 0.343 / 1000, 2))
        for k in preds:
            a, b = num[k]
            row[f'dice_{k}'] = round(float(a[lv] / b[lv]), 4) if b[lv] else 0.0
        out.append(row)
    return out


def summary(rows, run, ckpt, right):
    L = [f'# Level-aware Dice: pipeline level maps ({run}, {ckpt}) vs zero-shot TotalSegmentator', '',
         'Dice of ground-truth vertebra L = Dice(gt == L, prediction == L), whole scan at 0.7 mm. A vertebra with the '
         'wrong level scores ~0. Pipeline = stage 2 level maps (stage 1 vertebrae where the components mask has a part, '
         'TS C1 / C2; C1 / C2 / S1 / sacrum masked from the 4-colour input). TotalSegmentator = stage 1\'s TS decoder '
         '(released weights). Mean over vertebrae; per-scan = mean of each scan\'s vertebra mean. Script: '
         'analysis/level_dice.py; every vertebra: per_vertebra.csv.', '']
    L += ['| set | vertebrae | pipeline: mean Dice | TS: mean Dice | pipeline: median | TS: median | '
          'pipeline: per-scan mean | TS: per-scan mean | pipeline: Dice >= 0.5 | TS: Dice >= 0.5 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for s in ('verse_test', 'rsna'):
        rs = [r for r in rows if r['set'] == s]
        if not rs:
            continue
        cells = []
        for stat in ('mean', 'median', 'scan', 'hit'):
            for k in ('pipeline', 'ts'):
                d = np.array([r[f'dice_{k}'] for r in rs])
                if stat == 'mean':
                    cells.append(f'{d.mean():.3f}')
                elif stat == 'median':
                    cells.append(f'{np.median(d):.3f}')
                elif stat == 'scan':
                    by = {}
                    for r in rs:
                        by.setdefault(r['scan'], []).append(r[f'dice_{k}'])
                    cells.append(f'{np.mean([np.mean(v) for v in by.values()]):.3f}')
                else:
                    cells.append(f'{(d >= 0.5).sum()}/{len(d)}')
        L.append(f'| {SET_NAMES[s]} | {len(rs)} | ' + ' | '.join(cells) + ' |')
    L += ['', '## By region and by whether the pipeline named the vertebra right', '',
          '| set | group | vertebrae | pipeline: mean Dice | TS: mean Dice |', '|---|---|---|---|---|']
    for s in ('verse_test', 'rsna'):
        rs = [r for r in rows if r['set'] == s]
        groups = [(g, [r for r in rs if r['region'] == g]) for g in ('cervical', 'thoracic', 'lumbar')]
        groups += [('level right (stage 2)', [r for r in rs if right.get((s, r['scan'], r['level'])) == 1]),
                   ('level wrong or missed (stage 2)', [r for r in rs if right.get((s, r['scan'], r['level'])) == 0])]
        for g, sub in groups:
            if sub:
                L.append(f'| {SET_NAMES[s]} | {g} | {len(sub)} | {np.mean([r["dice_pipeline"] for r in sub]):.3f} | '
                         f'{np.mean([r["dice_ts"] for r in sub]):.3f} |')
    L += ['', '## By level', '', '| set | level | n | pipeline | TS |', '|---|---|---|---|---|']
    for s in ('verse_test', 'rsna'):
        rs = [r for r in rows if r['set'] == s]
        for lv in sorted({NUM[r['level']] for r in rs}, key=lambda v: (v if v != 28 else 19.5)):
            sub = [r for r in rs if r['level'] == NAMES[lv]]
            L.append(f'| {SET_NAMES[s]} | {NAMES[lv]} | {len(sub)} | {np.mean([r["dice_pipeline"] for r in sub]):.3f} | '
                     f'{np.mean([r["dice_ts"] for r in sub]):.3f} |')
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', default='level_no_sacrum')
    p.add_argument('--checkpoint', default='best')
    p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    jobs, right = [], {}
    for s in ('verse_test', 'rsna'):
        ev = os.path.join(HERE, 'evaluation', 'pipeline', 'stage2', args.run, args.checkpoint, s, 'per_vertebra.csv')
        levels = {}
        with open(ev) as f:
            for r in csv.DictReader(f):
                levels.setdefault(r['scan'], []).append(NUM[r['level']])
                right[(s, r['scan'], r['level'])] = int(r['right'])
        for scan, lvs in levels.items():
            lv_path = f'{DATA}/segmentation/inference/pipeline/stage2/levels/{args.run}/{args.checkpoint}/{s}/{scan}.nii.gz'
            ts_path = f'{DATA}/segmentation/inference/pipeline/stage1/{s}/totalsegmentator/{scan}.nii.gz'
            jobs.append((s, scan, lvs, lv_path, ts_path))
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, out in enumerate(ex.map(score_scan, jobs), 1):
            rows += out
            if i % 20 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} scans', flush=True)
    od = os.path.join(HERE, 'evaluation', 'pipeline', 'level_dice', f'{args.run}_{args.checkpoint}')
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, 'per_vertebra.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = summary(rows, args.run, args.checkpoint, right)
    with open(os.path.join(od, 'summary.md'), 'w') as f:
        f.write(md)
    print(md)


if __name__ == '__main__':
    main()
