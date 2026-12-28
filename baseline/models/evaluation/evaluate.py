"""Scores of any method's level maps with common/evaluate.py (the pipeline's rules + the VerSe metrics), and the
comparison tables of all methods.

Methods (level maps = uint8 VerSe numbers on the prepared 0.7 mm grid, one file per scan):
  pipeline              training_original's pipeline (stage 1 + level model): <pipeline>/<level run>/<checkpoint>/<set>
                        (common/config.py PATHS 'pipeline'; default run level_no_sacrum_official, checkpoint best)
  <baseline>            <out>/predictions/<baseline>/<checkpoint>/<set> (each baseline's test.py scores its own sets
                        right after predicting; this script scores them again, e.g. after a change of the rules)

Outputs: evaluation/results/<method>/<checkpoint>/<set>/{per_vertebra.csv, per_scan.csv, summary.md};
--compare: evaluation/comparison_<set>.md (every method with results for that set; methods on fewer scans are
marked).

Run
  uv run evaluate.py -s --method pipeline                     # the pipeline's VerSe test + RSNA level maps
  uv run evaluate.py -c --method mednext_l_k3 --checkpoint final
  uv run evaluate.py -s --compare                             # tables only
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import config as C            # noqa: E402
from common import evaluate as E          # noqa: E402

TITLES = {'pipeline': 'pipeline (stage 1 + level model, training_original)',
          'totalsegmentator_zs': 'TotalSegmentator, zero-shot',
          'totalsegmentator_ft': 'TotalSegmentator, fine-tuned',
          'nnunet_resenc_l': 'nnU-Net ResEnc L', 'mednext_l_k3': 'MedNeXt L (kernel 3)', 'swin_unetr': 'Swin UNETR',
          'slord': 'SLoRD (MedNeXt L coarse)', 'payer': 'Payer et al. 2020'}
ROW_ORDER = list(TITLES)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    C.add_location_args(p)
    p.add_argument('--method', help='pipeline or a baseline name (folder in <out>/predictions)')
    p.add_argument('--checkpoint', default=None, help='default: best for the pipeline, final for the baselines')
    p.add_argument('--level-run', default='level_no_sacrum_official', help='pipeline: level model run')
    p.add_argument('--sets', nargs='+', default=['verse_test', 'rsna'], choices=list(C.SETS))
    p.add_argument('--compare', action='store_true', help='write the comparison tables (after scoring, if --method)')
    return p.parse_args()


def compare(test_set, paths=None):
    rows = []
    roots = [E.results_root(paths)]
    if E.RESULTS_DIR not in roots:
        roots.append(E.RESULTS_DIR)          # pipeline rows already scored in the code tree
    seen, found = set(), []
    for root in roots:
        found += sorted(glob.glob(os.path.join(root, '*', '*', test_set)))
    for d in found:
        key = tuple(d.split(os.sep)[-3:])
        if key in seen:
            continue
        seen.add(key)
        method, checkpoint = d.split(os.sep)[-3], d.split(os.sep)[-2]
        if not os.path.exists(os.path.join(d, 'per_scan.csv')):
            continue
        vr, sr = E.read_csv(os.path.join(d, 'per_vertebra.csv')), E.read_csv(os.path.join(d, 'per_scan.csv'))
        info = json.load(open(os.path.join(d, 'run.json'))) if os.path.exists(os.path.join(d, 'run.json')) else {}
        rows.append((ROW_ORDER.index(method) if method in ROW_ORDER else 99, method, checkpoint, vr, sr, info))
    if not rows:
        return None
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    n_max = max(len(r[4]) for r in rows)
    keys = list(E.headline(rows[0][3], rows[0][4]))
    L = [f'# Baselines vs the pipeline: {test_set}', '',
         'Every method scored by common/evaluate.py from its level maps (uint8 VerSe numbers, 0.7 mm). Right = the '
         f'predicted label on >= {E.MIN_SHARE:.0%} of a ground-truth vertebra is its level; whole = label-blind '
         'Hungarian Dice (detected >= 0.5); Dice / Hausdorff / id rate = VerSe metrics of the same label. '
         'Trained on the official VerSe split (train 141 / val 120), tested on the '
         f'{n_max} scans of this set.'
         + (' RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.'
            if test_set == 'rsna' else ''), '',
         '| method | checkpoint | scans | ' + ' | '.join(keys) + ' |', '|---|---|---|' + '---|' * len(keys)]
    for _, method, checkpoint, vr, sr, info in rows:
        h = E.headline(vr, sr)
        flag = '' if len(sr) == n_max else ' (incomplete)'
        L.append(f'| {TITLES.get(method, method)} | {checkpoint} | {len(sr)}{flag} | ' +
                 ' | '.join(h[k] for k in keys) + ' |')
    text = '\n'.join(L) + '\n'
    outs = []
    if paths and paths.get('eval'):
        outs.append(os.path.join(paths['eval'], f'comparison_{test_set}.md'))
    code_out = os.path.join(C.MODELS_DIR, 'evaluation', f'comparison_{test_set}.md')
    if code_out not in outs:
        outs.append(code_out)
    written = None
    for out in outs:
        try:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, 'w') as f:
                f.write(text)
            print(f'comparison -> {out}', flush=True)
            written = out
        except OSError as e:
            print(f'comparison not written to {out}: {e}', flush=True)
    return written


def main():
    args = parse_args()
    C.check_split()
    paths = C.paths_of(args)
    if args.method:
        checkpoint = args.checkpoint or ('best' if args.method == 'pipeline' else 'final')
        for test_set in args.sets:
            dataset, scans = C.set_scans(test_set, paths)
            if args.method == 'pipeline':
                pred_dir = os.path.join(paths['pipeline'], args.level_run, checkpoint, test_set)
            else:
                pred_dir = os.path.join(paths['out'], 'predictions', args.method, checkpoint, test_set)
            if not os.path.isdir(pred_dir):
                print(f'{args.method} {test_set}: no level maps in {pred_dir}', flush=True)
                continue
            E.evaluate_set(paths, args.method, TITLES.get(args.method, args.method), checkpoint, test_set, dataset,
                           scans, pred_dir)
    if args.compare or not args.method:
        for test_set in args.sets:
            compare(test_set, paths)


if __name__ == '__main__':
    main()
