"""split.csv for experiment 3 (vertebra level model): experiment 2's split with part of the transitional anatomy moved
from test into train / val.

Why: experiment 2's test set is every VerSe scan where zero-shot TotalSegmentator named a vertebra wrong (+ the other
scans of those subjects). TotalSegmentator has no T13 / L6 class, so every scan with transitional anatomy landed in
test: experiment 2 has 6 L6 scans in train, 4 in val and no T13 or 11-thoracic (T11 -> L1, no T12) scan outside test.
A level model cannot learn those namings from that. User's choice (2026-12-15): move about half of them.

Anatomy of a scan (from its VerSe ground-truth levels, Data/VerSe_components/vertebrae.csv = every GT vertebra):
  L6      an L6 is annotated
  T13     a T13 is annotated
  11T     T11 and L1 are annotated, T12 is not (11 thoracic vertebrae)
  normal  none of these (several can apply: e.g. L6+11T)
A subject's stratum = its transitional type (L6+11T counts as 11T, the rarer one).

Rule: experiment 2's train / val stay as they are. Of the experiment 2 TEST subjects with transitional anatomy, per
stratum (shuffled with SEED): round(TRAIN_FRAC * n) subjects -> train, round(VAL_FRAC * n) -> val, the rest stay test.
All scans of a moved subject move together (so no subject is on two sides). Only test -> train / val moves: the
experiment 2 models (components, four_colour) never saw any scan that is still in test, so stage 1 stays clean on it.
RSNA2022 is not in this file: it stays the external test set.

Columns: scan, subject, release, fov, anatomy, split (this experiment), exp2_split, exp2_test_reason, moved (1 when the
scan moved from experiment 2's test).

Base: experiment 2's split as it was made by experiment2/make_split.py (2026-12-14). When experiment2/split.csv is a
copy of this file (the whole pipeline on this split), that old split is read from its exp2_split / exp2_test_reason
columns, so the output stays the same.

    uv run make_split.py          # -> split.csv next to this file
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = '/home/rindoan/Documents/PhD/Data'
EXP2_SPLIT = os.path.join(HERE, '..', '..', 'experiment2', 'split.csv')
VERTEBRAE = os.path.join(DATA, 'VerSe_components', 'vertebrae.csv')
OUT = os.path.join(HERE, 'split.csv')
TRAIN_FRAC = 0.4
VAL_FRAC = 0.1
SEED = 42
STRATUM_ORDER = ('11T', 'T13', 'L6')          # a subject with several types goes to the first (rarest) one


def anatomy(levels):
    a = []
    if 'L6' in levels:
        a.append('L6')
    if 'T13' in levels:
        a.append('T13')
    if 'T11' in levels and 'L1' in levels and 'T12' not in levels:
        a.append('11T')
    return '+'.join(a) or 'normal'


def base_split():
    """Experiment 2's original split: scan, subject, release, fov, split, test_reason (module docstring, Base)."""
    sp = pd.read_csv(EXP2_SPLIT, dtype=str).fillna('')
    if 'exp2_split' in sp:                      # experiment2/split.csv = a copy of this file
        sp = sp.assign(split=sp['exp2_split'], test_reason=sp['exp2_test_reason'])
    return sp[['scan', 'subject', 'release', 'fov', 'split', 'test_reason']].copy()


def main():
    sp = base_split()
    levels = pd.read_csv(VERTEBRAE, dtype=str).groupby('scan')['level'].apply(set)
    sp['anatomy'] = sp['scan'].map(lambda s: anatomy(levels.get(s, set())))
    sp['exp2_split'] = sp['split']
    sp['exp2_test_reason'] = sp['test_reason']
    sp['moved'] = 0

    test = sp[sp['exp2_split'] == 'test']
    trans = test[test['anatomy'] != 'normal']
    types = trans.groupby('subject')['anatomy'].agg(lambda a: set('+'.join(a).split('+')))
    stratum = types.map(lambda t: next(s for s in STRATUM_ORDER if s in t))
    rng = np.random.default_rng(SEED)
    for name in STRATUM_ORDER:
        subjects = sorted(stratum[stratum == name].index)
        rng.shuffle(subjects)
        n_train = int(round(TRAIN_FRAC * len(subjects)))
        n_val = int(round(VAL_FRAC * len(subjects)))
        for subj, new in [(s, 'train') for s in subjects[:n_train]] + \
                         [(s, 'val') for s in subjects[n_train:n_train + n_val]]:
            m = sp['subject'] == subj
            sp.loc[m, 'split'] = new
            sp.loc[m, 'moved'] = 1
        print(f'{name}: {len(subjects)} test subjects -> train {n_train}, val {n_val}, '
              f'test {len(subjects) - n_train - n_val}')

    cols = ['scan', 'subject', 'release', 'fov', 'anatomy', 'split', 'exp2_split', 'exp2_test_reason', 'moved']
    sp[cols].to_csv(OUT, index=False)
    print(pd.crosstab(sp['split'], sp['anatomy'], margins=True))
    sides = sp.groupby('subject')['split'].nunique()
    assert (sides == 1).all(), f'subjects on two sides: {sides[sides > 1].index.tolist()}'
    print(f'-> {OUT}')


if __name__ == '__main__':
    main()
