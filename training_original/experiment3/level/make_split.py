"""split.csv for experiment 3 (vertebra level model): experiment 2's split -- the official VerSe split, VerSe 2019 and
VerSe 2020 combined (../../experiment2/make_split.py; user's choice, 2026-12-18) -- with the anatomy of every scan.
Nothing is moved: all three models of the pipeline (components, four_colour, level) train on VerSe train, choose their
checkpoint on VerSe val and are tested on VerSe test (+ RSNA2022, the external test set, not in this file).

Anatomy of a scan (from its VerSe ground-truth levels, Data/VerSe_components/vertebrae.csv = every GT vertebra):
  L6      an L6 is annotated
  T13     a T13 is annotated
  11T     T11 and L1 are annotated, T12 is not (11 thoracic vertebrae)
  normal  none of these (several can apply: e.g. L6+11T)
training.py draws the transitional scans TRANS_WEIGHT times as often; test.py and inference/stage2.py report by it.

Columns: scan, subject, release, fov, anatomy, split, exp2_split, exp2_test_reason, moved. The last three keep the
format of the split this replaces (training/experiment3/level/make_split.py, 2026-12-15: experiment 2's split with
about half of its transitional-anatomy test subjects moved to train / val), which test.py, vis.py, inference/stage1.py
and training.py --split-column read: exp2_split = split, exp2_test_reason = experiment 2's test_reason (the release of
a test scan: test19 | test20), moved = 0.

    uv run make_split.py          # -> split.csv next to this file (after ../../experiment2/make_split.py)
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = '/home/rindoan/Documents/PhD/Data'
EXP2_SPLIT = os.path.join(HERE, '..', '..', 'experiment2', 'split.csv')
VERTEBRAE = os.path.join(DATA, 'VerSe_components', 'vertebrae.csv')
OUT = os.path.join(HERE, 'split.csv')


def anatomy(levels):
    a = []
    if 'L6' in levels:
        a.append('L6')
    if 'T13' in levels:
        a.append('T13')
    if 'T11' in levels and 'L1' in levels and 'T12' not in levels:
        a.append('11T')
    return '+'.join(a) or 'normal'


def main():
    sp = pd.read_csv(EXP2_SPLIT, dtype=str).fillna('')
    if 'exp2_split' in sp:
        raise SystemExit(f'{EXP2_SPLIT} is in this file\'s format: run ../../experiment2/make_split.py first')
    levels = pd.read_csv(VERTEBRAE, dtype=str).groupby('scan')['level'].apply(set)
    missing = sorted(set(sp['scan']) - set(levels.index))
    if missing:
        raise SystemExit(f'no ground-truth vertebrae in {VERTEBRAE} for {len(missing)} scans, e.g. {missing[:3]}')
    sp['anatomy'] = sp['scan'].map(lambda s: anatomy(levels[s]))
    sp['exp2_split'] = sp['split']
    sp['exp2_test_reason'] = sp['test_reason']
    sp['moved'] = 0

    cols = ['scan', 'subject', 'release', 'fov', 'anatomy', 'split', 'exp2_split', 'exp2_test_reason', 'moved']
    sides = sp.groupby('subject')['split'].nunique()
    assert (sides == 1).all(), f'subjects on two sides: {sides[sides > 1].index.tolist()}'
    sp[cols].to_csv(OUT, index=False)
    print(pd.crosstab(sp['split'], sp['anatomy'], margins=True))
    print(f'-> {OUT}')


if __name__ == '__main__':
    main()
