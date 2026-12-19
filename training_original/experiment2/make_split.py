"""split.csv for experiment 2 (components, four_colour) and, through experiment3/level/make_split.py, for experiment 3
(level model): the official VerSe split, VerSe 2019 and VerSe 2020 combined (user's choice, 2026-12-18).

  train  VerSe 2019 training   + VerSe 2020 training     releases train19 + train20
  val    VerSe 2019 validation + VerSe 2020 validation   releases val19 + val20
  test   VerSe 2019 test       + VerSe 2020 test         releases test19 + test20

The release of a scan is the VerSe folder it was prepared from (Data/Verse/prepare_log.csv, column release; the
folders of /home/rindoan/validation/VerSe: dataset-verse19training / -verse19validation / -verse19test and
dataset-01training / -02validation / -03test). The VerSe 2020 folders there hold only scans that are not in VerSe 2019,
so every scan has one release, and no subject has scans in two releases (checked): no subject is on two sides.
RSNA2022 is not in this file: it stays the external test set (all 87 studies).

The split this replaces (training/experiment2/make_split.py, 2026-12-14): test = the 92 scans in which zero-shot
TotalSegmentator named a vertebra wrong + 4 other scans of those subjects, train / val 80 / 20 by subject.

Columns: scan, subject, release, fov (the regions in view, from the zero-shot TotalSegmentator evaluation
validation/evaluate/results/per_scan.csv), split, test_reason (the release of a test scan: test19 | test20, so the test
reports can show VerSe 2019 and VerSe 2020 apart; empty for train / val), and, when
Data/VerSe_components/components_log.csv exists, n_kept (vertebrae with the 3 parts; 0 = the scan has no target bone).

    uv run make_split.py          # -> split.csv next to this file; then experiment3/level/make_split.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = '/home/rindoan/Documents/PhD/Data'
PREPARE_LOG = os.path.join(DATA, 'Verse', 'prepare_log.csv')
PER_SCAN = os.path.join(HERE, '..', '..', 'validation', 'evaluate', 'results', 'per_scan.csv')
COMPONENTS_LOG = os.path.join(DATA, 'VerSe_components', 'components_log.csv')
OUT = os.path.join(HERE, 'split.csv')
SPLIT_OF_RELEASE = {'train19': 'train', 'train20': 'train', 'val19': 'val', 'val20': 'val',
                    'test19': 'test', 'test20': 'test'}
N_SCANS = 374                           # VerSe 2019 (160) + VerSe 2020 without the 2019 scans (214)


def main():
    df = pd.read_csv(PREPARE_LOG, dtype=str)[['scan', 'subject', 'release']]
    if len(df) != N_SCANS or df['scan'].duplicated().any():
        raise SystemExit(f'{PREPARE_LOG}: {len(df)} rows, {df["scan"].duplicated().sum()} repeated scans; '
                         f'expected {N_SCANS} scans')
    unknown = sorted(set(df['release']) - set(SPLIT_OF_RELEASE))
    if unknown:
        raise SystemExit(f'unknown releases in {PREPARE_LOG}: {unknown}')
    releases = df.groupby('subject')['release'].nunique()
    if (releases > 1).any():                    # would put a subject on two sides
        raise SystemExit(f'subjects in two releases: {releases[releases > 1].index.tolist()}')

    fov = pd.read_csv(PER_SCAN, dtype={'scan': str}).drop_duplicates('scan', keep='last')[['scan', 'fov']]
    df = df.merge(fov, on='scan', how='left', validate='one_to_one')
    if df['fov'].isna().any():
        raise SystemExit(f'not scored in per_scan.csv: {df.loc[df.fov.isna(), "scan"].tolist()}')
    df['split'] = df['release'].map(SPLIT_OF_RELEASE)
    df['test_reason'] = df['release'].where(df['split'] == 'test', '')

    if os.path.exists(COMPONENTS_LOG):
        comp = pd.read_csv(COMPONENTS_LOG, dtype={'scan': str})[['scan', 'n_kept']]
        df = df.merge(comp, on='scan', how='left', validate='one_to_one')

    sides = df.groupby('subject')['split'].nunique()
    assert (sides == 1).all(), sides[sides > 1]
    df = df.sort_values(['split', 'scan'])
    df.to_csv(OUT, index=False)

    print(f'-> {OUT}')
    print(df.groupby('split').agg(scans=('scan', 'size'), subjects=('subject', 'nunique')).to_string())
    print(pd.crosstab(df['release'], df['split']).to_string())
    print(pd.crosstab(df['fov'], df['split']).to_string())
    if 'n_kept' in df:
        print(df.groupby('split')['n_kept'].agg(['sum', lambda x: (x == 0).sum()])
              .rename(columns={'sum': 'vertebrae kept', '<lambda_0>': 'scans with none'}).to_string())


if __name__ == '__main__':
    main()
