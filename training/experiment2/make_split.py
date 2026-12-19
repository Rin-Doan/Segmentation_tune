"""split.csv for experiment 2: train / val on VerSe (body / arch / spinous targets from
../prepare/components.py), external validation on RSNA2022 (all of it, not in this file).

test   the 92 VerSe scans in which zero-shot TotalSegmentator named a vertebra wrong or missed one
       (validation/evaluate/results/per_scan.csv: n_shifted + n_missed > 0 -- the "only scans with
       naming errors / misses" list of validation/evaluate/vis.py), plus every other scan of the same
       subjects (VerSe20 split-scans of one patient: they must not be in training)
train / val
       the remaining scans, 80 / 20 by SUBJECT (all scans of a subject on one side), stratified by the
       subject's field of view (C, C+T, T, T+L, L, C+T+L) so both sides get cervical scans; seed SEED

Columns: scan, subject, release, fov, split, test_reason (zs_naming_error | same_subject), and, when
Data/VerSe_components/components_log.csv exists, n_kept (vertebrae with the 3 parts; 0 = the scan
has no target bone, only background and ignore).

    python make_split.py          # -> split.csv next to this file
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = '/home/rindoan/Documents/PhD/Data'
PREPARE_LOG = os.path.join(DATA, 'Verse', 'prepare_log.csv')
PER_SCAN = os.path.join(HERE, '..', '..', 'validation', 'evaluate', 'results', 'per_scan.csv')
COMPONENTS_LOG = os.path.join(DATA, 'VerSe_components', 'components_log.csv')
OUT = os.path.join(HERE, 'split.csv')
N_TEST_EXPECTED = 92
VAL_FRAC = 0.2
SEED = 42


def main():
    log = pd.read_csv(PREPARE_LOG, dtype=str)[['scan', 'subject', 'release']]
    sc = (pd.read_csv(PER_SCAN, dtype={'scan': str}).drop_duplicates('scan', keep='last')
          [['scan', 'fov', 'n_shifted', 'n_missed']])
    df = log.merge(sc, on='scan', how='left', validate='one_to_one')
    if df['fov'].isna().any():
        raise SystemExit(f'not scored in per_scan.csv: {df.loc[df.fov.isna(), "scan"].tolist()}')

    err = (df['n_shifted'].fillna(0) + df['n_missed'].fillna(0)) > 0
    if err.sum() != N_TEST_EXPECTED:
        raise SystemExit(f'{err.sum()} scans with naming errors / misses, expected {N_TEST_EXPECTED}')
    test_subjects = set(df.loc[err, 'subject'])
    df['split'] = ''
    df['test_reason'] = ''
    df.loc[err, ['split', 'test_reason']] = ['test', 'zs_naming_error']
    same = ~err & df['subject'].isin(test_subjects)
    df.loc[same, ['split', 'test_reason']] = ['test', 'same_subject']

    # train / val by subject, stratified by the subject's field of view (its scans' FOVs joined)
    rest = df[df['split'] == '']
    subj = rest.groupby('subject')['fov'].agg(lambda f: '|'.join(sorted(set(f)))).rename('stratum')
    rng = np.random.default_rng(SEED)
    val_subjects = set()
    for _, group in subj.groupby(subj):
        names = sorted(group.index)
        rng.shuffle(names)
        val_subjects.update(names[:int(round(VAL_FRAC * len(names)))])
    df.loc[df['split'] == '', 'split'] = np.where(df.loc[df['split'] == '', 'subject'].isin(val_subjects),
                                                  'val', 'train')

    if os.path.exists(COMPONENTS_LOG):
        comp = pd.read_csv(COMPONENTS_LOG, dtype={'scan': str})[['scan', 'n_kept']]
        df = df.merge(comp, on='scan', how='left')

    # no subject on two sides
    sides = df.groupby('subject')['split'].nunique()
    assert (sides == 1).all(), sides[sides > 1]
    df = df.drop(columns=['n_shifted', 'n_missed']).sort_values(['split', 'scan'])
    df.to_csv(OUT, index=False)

    print(f'-> {OUT}')
    print(df.groupby('split').agg(scans=('scan', 'size'), subjects=('subject', 'nunique')).to_string())
    print(pd.crosstab(df['fov'], df['split']).to_string())
    if 'n_kept' in df:
        print(df.groupby('split')['n_kept'].agg(['sum', lambda x: (x == 0).sum()])
              .rename(columns={'sum': 'vertebrae kept', '<lambda_0>': 'scans with none'}).to_string())


if __name__ == '__main__':
    main()
