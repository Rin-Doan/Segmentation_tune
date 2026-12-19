"""Stage 2 of the vertebra pipeline: the level (C1 .. C7, T1 .. T12, L1 .. L5, T13, L6) of every vertebra stage 1
found, by experiment 3's level model. Runs on stage1.py's outputs, scores the levels against the ground truth and times
every study. run_pipeline.sh runs stage1.py and then this script.

Pipeline (per study; the CT and stage 1's masks are the inputs, the ground truth is read only for the scoring)
  0 landmarks  the frozen TotalSegmentator ribs (Dataset295) and muscles (Dataset294) models on the CT, run as
               experiment3/level/landmarks.py does (nnU-Net resampling to 1.5 mm, each model's CT normalisation, no
               mirroring): ribs, sternum, hip bones and skull for the level model's landmark features. Not in the design
               diagram, but the level model cannot run without them. Kept on disk and reused when stage 2 runs again
               (e.g. with another level model). --landmarks precomputed reads experiment 3's instead (the same models,
               run by landmarks.py on every scan).
  1 vertebrae  experiment 3's training.cache_scan in stage 1 mode. The vertebrae are stage 1's instances where the
               components mask has a part (body / arch / spinous). A stage 1 vertebra lying mostly (>= 50 %) on
               TotalSegmentator's C1, C2, S1 or sacrum is replaced by TotalSegmentator's (TS_ONLY). Those
               TotalSegmentator labels are stage 1's TS decoder output (the 27 classes): C1, C2, the sacrum, and any
               vertebra stage 1 left out (at least half of it not covered). The sacrum leaves the sequence: the level
               model has no sacrum token. Then the rib contacts, landmark points and 1.5 mm crops go into the level
               cache (<out>/level_cache).
  2 levels     the level model (experiment3/level: shape CNN + landmark features + transformer + CRF; a vertebra is
               skipped only at a geometric gap, training.SKIP_GAP) on the whole column: one level per vertebra (Viterbi
               path) -> the level map.

Scores (experiment 3's test.py evaluate_scan): each ground-truth vertebra gets the level of the stage 2 vertebra that
holds >= 50 % of it (else it is missed, which counts as wrong). A scan is right when all its ground-truth vertebrae are.
Reference rows on the same scans (when experiment 3's test.py has run for this level run):
  - the level model on the ground-truth vertebrae (test.py --mode gt): the level model alone;
  - the level model on stage 1's vertebrae with zero-shot TotalSegmentator's C1 / C2 / sacrum and experiment 3's
    precomputed landmarks (test.py --mode stage1, when it has run; ../run_all.sh runs --mode gt only);
  - TotalSegmentator: the label of stage 1's TS decoder on most of each ground-truth vertebra.
Transitional = the anatomy column of experiment3/level/split.csv (L6, T13, 11T: 11 thoracic vertebrae).
Time: seconds per study by step, the GPU synchronised at each step: the CT to 1.5 mm for the landmark models (CPU), both
landmark models (with saving their 1.5 mm label maps, the input of step 1), the level cache (reads stage 1's masks
and the CT; also reads the ground truth for the scoring), the level model. Writing the level map is timed apart.
Steps that a rerun reuses from disk (landmarks, cache) are not timed again: their times then come from the earlier
run (landmarks: landmarks_log.csv), or are left empty (cache).

Test sets: stage1.py's (verse_test = 'test' in experiment 2's and experiment 3's split = the official VerSe 2019 +
2020 test sets: 113 scans; rsna = 87 studies). VerSe val is not a test set here: the level model chose its checkpoint
on it.

Outputs
  evaluation/pipeline/stage2/<level run>/<checkpoint>/<set>/per_scan.csv, per_vertebra.csv, per_token.csv,
      summary.md, run.json
  evaluation/pipeline/summary.md          stage 1 + stage 2 on each set (time per study, vertebrae, levels); another
                                          level run or checkpoint: summary_<level run>_<checkpoint>.md
  <out>/landmarks/<dataset>/{ribs,muscles}/<scan>.nii.gz, landmarks_log.csv   (step 0; format of landmarks.py)
  <out>/level_cache/<landmarks>/stage1/<dataset>__<scan>.npz (+ .tokens.npz)  (step 1)
  <out>/levels/<level run>/<checkpoint>/<set>/<scan>.nii.gz   uint8 VerSe level numbers at 0.7 mm, CT header (the
                                                                 sacrum is not labelled)
  <out> = Data/segmentation/training_original/inference/pipeline/stage2 on the Spark (-s): this code tree's own data
        folder (training/inference writes Data/segmentation/inference/pipeline: the models of the earlier split)
Resumable: scans already in per_scan.csv are skipped. A set's results start again when the level checkpoint, the
decoder or stage 1's run changed (run.json), and with --overwrite; the level cache of a set is rebuilt when stage 1's
run changed.

  uv run stage2.py -s                                          # both test sets, level run level_no_sacrum_official,
                                                               # best
  uv run stage2.py -s --test-set rsna --limit 2                # quick check
  uv run stage2.py -s --level-run x                            # another level model on the same stage 1 output
  uv run stage2.py -s --summary-only
  ./run_pipeline.sh                                            # Spark: stage1.py, then this script
  ../run_all.sh                                                # trains the three models, tests, stage1.py, this
"""
import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
import types
from collections import Counter

import numpy as np
import torch

import stage1 as s1         # experiment 2's models, the test sets, stage 1's output folders and CSV helpers

HERE = s1.HERE
EXP3 = s1.EXP3


def load_level_code():
    """experiment3/level training.py, test.py and landmarks.py -> modules. test.py imports `training`: experiment 3's is
    registered under that name while test.py loads, then put back (stage1 loads experiment 2's the same way)."""
    shared = ('training', 'wandb_logger')
    saved = {n: sys.modules.pop(n) for n in shared if n in sys.modules}
    sys.path.insert(0, EXP3)
    mods = {}
    try:
        for name, alias in (('training', 'training'), ('test', 'level_test'), ('landmarks', 'level_landmarks')):
            spec = importlib.util.spec_from_file_location(alias, os.path.join(EXP3, name + '.py'))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[alias] = mod
            spec.loader.exec_module(mod)
            mods[name] = mod
    finally:
        sys.path.remove(EXP3)
        for n in shared:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    sys.modules['level_training'] = mods['training']
    return mods['training'], mods['test'], mods['landmarks']


ltr, lte, llm = load_level_code()

EVAL_DIR = os.path.join(HERE, 'evaluation', 'pipeline')
OUT = {'spark': '/home/rindoan/Documents/PhD/Data/segmentation/training_original/inference/pipeline/stage2',
       'cluster': '/vast/s222440401/segmentation/training_original/inference/pipeline/stage2'}
TEST_SETS = s1.TEST_SETS
MODE = 'stage1'                         # experiment 3's cache / Scan mode: vertebrae from stage 1, no ground truth used
MIN_FREE_GB = 40                        # the largest VerSe scans: ~31 GB resampling the CT, then the level cache
EXIT_LOW_RAM = 75
STEPS = [('t_lm_pre', 'landmarks: CT to 1.5 mm (CPU)'),
         ('t_lm_net', 'landmarks: ribs + muscles models (+ their 1.5 mm maps)'),
         ('t_tokens', 'vertebrae -> level cache (CPU)'),
         ('t_level', 'level model'),
         ('t_total', '**total stage 2**')]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    loc = p.add_mutually_exclusive_group()
    loc.add_argument('-c', '--cluster', action='store_true', help='cluster paths; also the default')
    loc.add_argument('-s', '--spark', action='store_true', help='DGX Spark paths')
    p.add_argument('--test-set', choices=TEST_SETS + ('both',), default='both')
    p.add_argument('--level-run', default=ltr.RUN, help=f'experiment 3 level run folder (default {ltr.RUN})')
    p.add_argument('--level-checkpoint', choices=('best', 'final', 'latest'), default='best')
    p.add_argument('--skip-anywhere', action='store_true',
                   help='decode with a skip between any two vertebrae (the level decoder before 2026-12-17)')
    p.add_argument('--landmarks', choices=('run', 'precomputed'), default='run',
                   help="run: the two landmark models run here on the CT (step 0); precomputed: experiment 3's maps")
    p.add_argument('--stage1-out', default=None, help="stage 1's mask folder (default: stage1.py's)")
    p.add_argument('--stage1-eval', default=s1.EVAL_DIR, help=f"stage 1's results (default {s1.EVAL_DIR})")
    p.add_argument('--overwrite', action='store_true', help='run every scan again (the landmark maps are kept)')
    p.add_argument('--limit', type=int, default=0, help='only the first N scans of each test set (tests)')
    p.add_argument('--no-save', action='store_true', help='no level-map NIfTIs')
    p.add_argument('--summary-only', action='store_true', help='only rewrite the summaries from the CSV files')
    p.add_argument('--out', default=None, help='output folder instead of the default of -s / -c (tests)')
    p.add_argument('--eval-dir', default=EVAL_DIR, help=f'results folder (default {EVAL_DIR})')
    args = p.parse_args()
    args.where = 'spark' if args.spark else 'cluster'
    args.out = args.out or OUT[args.where]
    args.stage1_out = args.stage1_out or s1.OUT[args.where]
    args.landmarks_dir = (os.path.join(args.out, 'landmarks') if args.landmarks == 'run'
                          else ltr.PATHS[args.where]['landmarks'])
    args.cache = os.path.join(args.out, 'level_cache', args.landmarks)
    args.sets = TEST_SETS if args.test_set == 'both' else (args.test_set,)
    args.tag = args.level_checkpoint + ('_skip_anywhere' if args.skip_anywhere else '')
    args.run_dir = os.path.join(ltr.PATHS[args.where]['out'], args.level_run)
    if args.skip_anywhere:
        ltr.SKIP_GAP = None
    return args


# ----------------------------------------------------------------------------------------------- helpers
def set_scans(args, test_set):
    """stage1.py's test sets ([scan, ...])."""
    ns = types.SimpleNamespace(paths=s1.comp_tr.PATHS[args.where], limit=args.limit)
    return [s for s, _ in s1.set_scans(ns, test_set)]


def result_dir(args, test_set):
    return os.path.join(args.eval_dir, 'stage2', args.level_run, args.tag, test_set)


def level_paths(args, test_set):
    """experiment 3's path table, pointed at stage 1's outputs: vertebrae (stage1/<set>/{instances,components}),
    TotalSegmentator labels (stage 1's TS decoder) and the landmark maps of step 0."""
    p = copy.deepcopy(ltr.PATHS[args.where])
    p[s1.DATASET[test_set]]['ts'] = os.path.join(args.stage1_out, test_set, 'totalsegmentator')
    p['stage1'] = args.stage1_out
    p['landmarks'] = args.landmarks_dir
    return p


def stage1_run(args, test_set):
    """stage1.py's run.json of a set (the models behind its masks), None when stage 1 has not run there."""
    path = os.path.join(args.stage1_eval, test_set, 'run.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        info = json.load(f)
    return {k: info.get(k) for k in ('components', 'four_colour', 'totalsegmentator', 'tta', 'design', 'mask_levels',
                                     'gpu')}


def same(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def fresh_cache(args, test_set, scans, s1_info):
    """The level cache of a set belongs to one stage 1 run: rebuilt (its files removed) when stage 1 changed."""
    meta = os.path.join(args.cache, f'{test_set}.stage1.json')
    old = None
    if os.path.exists(meta):
        with open(meta) as f:
            old = json.load(f)
    if old is not None and not same(old, s1_info) or args.overwrite:
        dataset = s1.DATASET[test_set]
        n = 0
        for s in scans:
            for path in (ltr.cache_path(args.cache, MODE, dataset, s), ltr.tokens_path(args.cache, MODE, dataset, s)):
                if os.path.exists(path):
                    os.remove(path)
                    n += 1
        if n:
            print(f'{test_set}: stage 1 changed (or --overwrite): {n} level cache files removed', flush=True)
    os.makedirs(args.cache, exist_ok=True)
    with open(meta, 'w') as f:
        json.dump(s1_info, f, indent=1)


def fresh_results(out_dir, info, overwrite, files):
    """Results of another level checkpoint / decoder / stage 1 run (or --overwrite) are removed; run.json records
    what these results are from."""
    meta = os.path.join(out_dir, 'run.json')

    def key(i):
        return {k: i.get(k) for k in ('level_run', 'checkpoint', 'epoch', 'checkpoint_mtime', 'decoder', 'landmarks',
                                      'stage1')}
    if os.path.exists(meta):
        with open(meta) as f:
            old = json.load(f)
        if not same(key(old), key(info)) and not overwrite:
            print(f'{out_dir}: the level model, the decoder or stage 1 changed since these results: starting again',
                  flush=True)
            overwrite = True
    if overwrite:
        s1.remove(*files)
    with open(meta, 'w') as f:
        json.dump(info, f, indent=1)


def landmark_log(args, dataset):
    """Rows of <landmarks>/<dataset>/landmarks_log.csv by scan (the last one of a scan)."""
    return {r['scan']: r for r in s1.read(os.path.join(args.landmarks_dir, dataset, 'landmarks_log.csv'))}


# ----------------------------------------------------------------------------------------------- per study
def run_landmarks(lm_models, args, dataset, scan, ct_path, clock, amp, device):
    """Step 0: both landmark models on the CT -> their 1.5 mm maps (landmarks.py's run_models) -> its log row; None when
    the maps exist (reused)."""
    if all(os.path.exists(os.path.join(args.landmarks_dir, dataset, n, f'{scan}.nii.gz')) for n in llm.MODEL_DIRS):
        return None
    for n in llm.MODEL_DIRS:
        os.makedirs(os.path.join(args.landmarks_dir, dataset, n), exist_ok=True)
    item = llm.resample_ct((dataset, scan, ct_path))
    clock.lap('t_lm_pre')
    row = llm.run_models(lm_models, item, args.landmarks_dir, device, amp)
    clock.lap('t_lm_net')
    llm.append_row(os.path.join(args.landmarks_dir, dataset, 'landmarks_log.csv'), row)
    return row


def run_scan(model, lm_models, args, test_set, scan, rows, paths, device, amp):
    """One study -> (per-vertebra rows, per-token rows, per-scan row)."""
    dataset = s1.DATASET[test_set]
    ct_path = ltr.find_volume(paths[dataset]['image'], scan)
    if ct_path is None:
        raise FileNotFoundError(f'{dataset} {scan}: no CT in {paths[dataset]["image"]}')
    for k in ('instances', 'components', 'totalsegmentator'):
        if ltr.find_volume(os.path.join(args.stage1_out, test_set, k), scan) is None:
            raise FileNotFoundError(f'{scan}: no stage 1 {k} mask (run stage1.py first)')
    clock = s1.Clock()
    times = {}
    lm_row = None
    if args.landmarks == 'run':
        lm_row = run_landmarks(lm_models, args, dataset, scan, ct_path, clock, amp, device)
    if lm_row is None:                                      # reused: the times of the run that made them
        old = landmark_log(args, dataset).get(scan, {}) if args.landmarks == 'run' else {}
        lm_row = old
        clock.t.pop('t_lm_pre', None)
        clock.t.pop('t_lm_net', None)
        clock.lap('t_reuse')
        for key, col in (('t_lm_pre', 's_resample'), ('t_lm_net', 's_gpu')):
            times[key] = float(old[col]) if old.get(col) not in (None, '') else float('nan')
        landmarks = 'reused' if args.landmarks == 'run' else 'precomputed'
    else:
        landmarks = 'run'
    n_threads = torch.get_num_threads()
    _, status = ltr.cache_scan((dataset, scan, MODE, paths, args.cache, test_set, True))
    torch.set_num_threads(n_threads)                        # cache_scan limits torch to 2 threads (worker setting)
    clock.lap('t_tokens')
    if status not in ('built', 'cached'):
        raise ValueError(f'{scan}: level cache {status}')
    st = ltr.Scan(ltr.cache_path(args.cache, MODE, dataset, scan), device, rows.get(scan))
    if not st.n:
        raise ValueError(f'{scan}: no vertebra for the level model')
    vrows, trows, srow, _, lut = lte.evaluate_scan(model, st, test_set, MODE, rows)
    clock.lap('t_level')
    times.update({k: v for k, v in clock.t.items() if k != 't_reuse'})
    if status == 'cached':
        times['t_tokens'] = float('nan')
    times['t_total'] = sum(times.get(k, float('nan')) for k, _ in STEPS[:-1])
    t0 = time.perf_counter()
    if not args.no_save:
        out = os.path.join(args.out, 'levels', args.level_run, args.tag, test_set, f'{scan}.nii.gz')
        lte.save_level_map(st, lut, args.cache, MODE, dataset, ct_path, out)
    times['t_save'] = time.perf_counter() - t0
    del st
    srow.update(landmarks=landmarks, lr_ok_ribs=lm_row.get('lr_ok_ribs', ''),
                lr_ok_muscles=lm_row.get('lr_ok_muscles', ''), cache=status, **times)
    return vrows, trows, srow


def run_set(model, lm_models, args, test_set, info, rows, device, amp):
    scans = set_scans(args, test_set)
    out_dir = result_dir(args, test_set)
    os.makedirs(out_dir, exist_ok=True)
    files = {k: os.path.join(out_dir, f'per_{k}.csv') for k in ('scan', 'vertebra', 'token')}
    s1_info = stage1_run(args, test_set)
    fresh_cache(args, test_set, scans, s1_info)
    info = dict(info, stage1=s1_info, scans=len(scans))
    fresh_results(out_dir, info, args.overwrite, list(files.values()))
    done = {r['scan'] for r in s1.read(files['scan'])}
    todo = [s for s in scans if s not in done]
    paths = level_paths(args, test_set)
    print(f'=== {s1.TITLE[test_set]}: {len(todo)} of {len(scans)} studies to run -> {out_dir}', flush=True)
    failed, spent = [], []
    fields = {}
    for i, scan in enumerate(todo):
        if ltr.free_gb() < MIN_FREE_GB:
            print(f'only {ltr.free_gb():.0f} GB RAM free: stopping (run again to continue)', flush=True)
            sys.exit(EXIT_LOW_RAM)
        t_scan = time.perf_counter()
        try:
            vrows, trows, srow = run_scan(model, lm_models, args, test_set, scan, rows, paths, device, amp)
        except Exception as e:  # noqa: BLE001 -- one bad study must not stop the others
            print(f'{scan}: FAILED {e!r}', flush=True)
            failed.append(scan)
            torch.cuda.empty_cache()
            continue
        for key, rws in (('scan', [srow]), ('vertebra', vrows), ('token', trows)):
            if key not in fields:                              # the header of an existing file, else these rows'
                old = s1.read(files[key])
                fields[key] = list(old[0]) if old else list(rws[0]) if rws else []
            if rws:
                s1.append(files[key], fields[key], rws)
        spent.append(time.perf_counter() - t_scan)
        eta = np.mean(spent) * (len(todo) - i - 1) / 60
        wrong = [f'{v["level"]}->{v["pred"]}' for v in vrows if not v['right']]
        print(f'[{i + 1}/{len(todo)}] {scan} ({srow["anatomy"]}): {srow["right"]}/{srow["n_gt"]} vertebrae right'
              f'{" (" + " ".join(wrong[:6]) + ")" if wrong else ""}, TS {srow["ts_right"]}/{srow["n_gt"]} | '
              f'{srow["n_tokens"]} vertebrae in the sequence | stage 2 {num(srow["t_total"]):.1f} s (landmarks '
              f'{srow["landmarks"]}, cache {srow["cache"]}) | ~{eta:.0f} min left', flush=True)
    write_summary(args, test_set, info)
    return failed


# ----------------------------------------------------------------------------------------------- reports
def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def pct(a, b):
    return f'{a}/{b} ({100 * a / b:.1f} %)' if b else '-'


def is_trans(anatomy):
    return anatomy not in ('normal', '')


def level_refs(args, test_set):
    """experiment 3's test.py results of this level run: {title: (scan rows, vertebra rows)}."""
    out = {}
    for mode, title in (('gt', 'level model on the ground-truth vertebrae (test.py gt)'),
                        ('stage1', 'level model on stage 1 vertebrae, zero-shot TS (test.py stage1)')):
        d = os.path.join(lte.EVAL_DIR, args.level_run, args.tag, test_set, mode)
        sc = s1.read(os.path.join(d, 'per_scan.csv'))
        if sc:
            out[title] = (sc, s1.read(os.path.join(d, 'per_vertebra.csv')))
    return out


def entries(args, test_set, sc, vt):
    """[(title, scan rows, vertebra rows, right key, all-right key)] on the scans all of them scored."""
    refs = level_refs(args, test_set)
    common = {r['scan'] for r in sc}
    for rsc, _ in refs.values():
        common &= {r['scan'] for r in rsc}
    out = [('**pipeline: stage 1 + level model (CT only)**', sc, vt, 'right', 'all_right')]
    out += [(t, rsc, rvt, 'right', 'all_right') for t, (rsc, rvt) in refs.items()]
    out += [("TotalSegmentator (stage 1's TS decoder)", sc, vt, 'ts_right', 'ts_all_right')]
    return [(t, [r for r in a if r['scan'] in common], [r for r in b if r['scan'] in common], rk, sk)
            for t, a, b, rk, sk in out], common


def flag(rows, key):
    return sum(int(num(r[key]) == 1) for r in rows)


def time_lines(sc):
    lines = ['| step | studies timed | mean | sd | median | p90 | max |', '|---|---|---|---|---|---|---|']
    for key, label in STEPS:
        v = np.array([num(r.get(key)) for r in sc])
        v = v[~np.isnan(v)]
        if len(v):
            lines.append(f'| {label} | {len(v)} | {v.mean():.1f} | {v.std():.1f} | {np.median(v):.1f} '
                         f'| {np.percentile(v, 90):.1f} | {v.max():.1f} |')
    return lines


def write_summary(args, test_set, info):
    out_dir = result_dir(args, test_set)
    sc, vt = s1.read(os.path.join(out_dir, 'per_scan.csv')), s1.read(os.path.join(out_dir, 'per_vertebra.csv'))
    if not sc:
        return
    ents, common = entries(args, test_set, sc, vt)
    L = [f'# Stage 2, levels of the pipeline (CT -> stage 1 vertebrae -> level model): {s1.TITLE[test_set]}', '',
         f'{len(sc)} of {info.get("scans", "?")} studies, {len(vt)} ground-truth vertebrae. Level model: run '
         f'{info["level_run"]}, checkpoint {info["checkpoint"]} (epoch {info["epoch"]}), decoder: {info["decoder"]}; '
         f'landmarks {info["landmarks"]}. Stage 1: {s1.models_line(info["stage1"]) if info.get("stage1") else "?"}',
         '', f'A ground-truth vertebra is right when the vertebra holding >= {lte.MIN_SHARE:.0%} of it gets its level '
         '(missed = wrong); a scan is right when all its vertebrae are. Reference rows on the same '
         f'{len(common)} scans.', '',
         '| | vertebrae right | scans all right | transitional scans right | normal scans right | vertebrae missed |',
         '|---|---|---|---|---|---|']
    for title, rsc, rvt, rk, sk in ents:
        tr_s = [r for r in rsc if is_trans(r['anatomy'])]
        no_s = [r for r in rsc if not is_trans(r['anatomy'])]
        miss = 'ts_pred' if rk == 'ts_right' else 'pred'
        L.append(f'| {title} | {pct(flag(rvt, rk), len(rvt))} | {pct(flag(rsc, sk), len(rsc))} | '
                 f'{pct(flag(tr_s, sk), len(tr_s))} | {pct(flag(no_s, sk), len(no_s))} | '
                 f'{pct(sum(r[miss] == "missed" for r in rvt), len(rvt))} |')

    for key, title in (('anatomy', 'anatomy (scans all right)'), ('region', 'region (vertebrae right)')):
        groups = sorted({r[key] for r in (sc if key == 'anatomy' else vt)},
                        key=lambda g: (lte.ANATOMY_ORDER.index(g) if g in lte.ANATOMY_ORDER else 99, g))
        if len(groups) < 2:
            continue
        L += ['', f'## By {title}', '', '| | ' + ' | '.join(t.strip('*') for t, *_ in ents) + ' |',
              '|---|' + '---|' * len(ents)]
        for g in groups:
            cells = []
            for _, rsc, rvt, rk, sk in ents:
                if key == 'anatomy':
                    rr = [r for r in rsc if r['anatomy'] == g]
                    cells.append(pct(flag(rr, sk), len(rr)))
                else:
                    rr = [r for r in rvt if r['region'] == g]
                    cells.append(pct(flag(rr, rk), len(rr)))
            L.append(f'| {g} | ' + ' | '.join(cells) + ' |')

    wrong = Counter((r['level'], r['pred']) for r in vt if r['right'] != '1')
    if wrong:
        L += ['', '## Most frequent pipeline errors (true -> predicted)', '']
        L += [f'- {a} -> {b}: {c}' for (a, b), c in wrong.most_common(15)]
    ref_gt = next((rsc for t, rsc, *_ in ents if 'ground-truth' in t), [])
    gt_ok = {r['scan']: r['all_right'] == '1' for r in ref_gt}
    bad = [r for r in sc if r['all_right'] != '1']
    if bad:
        L += ['', '## Scans the pipeline gets wrong', '',
              'GT = the ground-truth levels top to bottom; pipeline = the level each of them got. "level model on GT '
              'right" = the level model names this scan right on the ground-truth vertebrae (so the pipeline error '
              'comes from stage 1\'s vertebrae).', '',
              '| scan | anatomy | vertebrae right | level model on GT right | GT | pipeline |',
              '|---|---|---|---|---|---|']
        for r in sorted(bad, key=lambda r: (r['anatomy'], r['scan'])):
            ok = gt_ok.get(r['scan'])
            L.append(f'| {r["scan"]} | {r["anatomy"]} | {r["right"]}/{r["n_gt"]} | '
                     f'{"" if ok is None else "yes" if ok else "no"} | {r["gt"]} | {r["pred"]} |')
    L += ['', '## Time per study (seconds), stage 2', ''] + time_lines(sc)
    L += ['', 'Steps reused from disk in a rerun are not timed again (landmarks: the times of the run that made them; '
          'level cache: left out). Not in the total: writing the level map '
          f'({np.nanmean([num(r.get("t_save")) for r in sc]):.1f} s per study).']
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


def pipeline_summary_path(args):
    """summary.md for the default level model (best checkpoint), summary_<run>_<checkpoint>.md for any other."""
    default = (args.level_run, args.tag) == (ltr.RUN, 'best')
    name = 'summary.md' if default else f'summary_{args.level_run}_{args.tag}.md'
    return os.path.join(args.eval_dir, name)


def write_pipeline_summary(args):
    """pipeline_summary_path: stage 1 and stage 2 of every set run, per study time of both."""
    L = ['# Vertebra pipeline: CT -> stage 1 (vertebrae) -> stage 2 (levels)', '',
         'Stage 1 = stage1.py (shared frozen TotalSegmentator encoder, TS decoder + components decoder, 4 colours); '
         f'stage 2 = stage2.py (landmark models, level model run {args.level_run}, checkpoint {args.tag}). Details: '
         'stage1/<set>/summary.md, stage2/<run>/<checkpoint>/<set>/summary.md.', '',
         '| set | studies | stage 1: count ok | stage 1: clean kept vertebrae | stage 1: GT vertebrae detected '
         '| levels: vertebrae right | levels: scans all right | levels: transitional scans right '
         '| level model on GT vertebrae: scans all right | TotalSegmentator: scans all right |',
         '|---|---|---|---|---|---|---|---|---|---|']
    times = []
    for test_set in TEST_SETS:
        s1d = os.path.join(args.stage1_eval, test_set)
        sc1 = s1.read(os.path.join(s1d, 'per_scan.csv'))
        vt1 = [r for r in s1.read(os.path.join(s1d, 'per_vertebra.csv')) if r.get('kept') == 'True']
        sc2 = s1.read(os.path.join(result_dir(args, test_set), 'per_scan.csv'))
        vt2 = s1.read(os.path.join(result_dir(args, test_set), 'per_vertebra.csv'))
        if not sc2:
            continue
        ref = level_refs(args, test_set)
        gt_s = next((v[0] for t, v in ref.items() if 'ground-truth' in t), [])
        scans2 = {r['scan'] for r in sc2}
        sc1 = [r for r in sc1 if r['scan'] in scans2]
        kept = [r for r in vt1 if r['scan'] in scans2]
        whole = [r for r in s1.read(os.path.join(s1d, 'per_vertebra.csv')) if r['scan'] in scans2]
        tr_s = [r for r in sc2 if is_trans(r['anatomy'])]
        gt_s = [r for r in gt_s if r['scan'] in scans2]
        L.append(f'| {s1.TITLE[test_set]} | {len(sc2)} | {s1.rate(sc1, "count_ok")} | {s1.rate(kept, "clean")} '
                 f'| {s1.rate(whole, "detected")} | {pct(flag(vt2, "right"), len(vt2))} '
                 f'| {pct(flag(sc2, "all_right"), len(sc2))} | {pct(flag(tr_s, "all_right"), len(tr_s))} '
                 f'| {pct(flag(gt_s, "all_right"), len(gt_s)) if gt_s else "-"} '
                 f'| {pct(flag(sc2, "ts_all_right"), len(sc2))} |')
        t1 = {r['scan']: num(r.get('t_total')) for r in sc1}
        for r in sc2:
            times.append((test_set, t1.get(r['scan'], float('nan')), num(r.get('t_total'))))
    if not times:
        return
    rows = []
    for test_set in TEST_SETS:
        t = np.array([(a, b) for s, a, b in times if s == test_set and not (math.isnan(a) or math.isnan(b))])
        if not len(t):
            continue
        tot = t.sum(1)
        rows.append(f'| {s1.TITLE[test_set]} | {len(t)} | {t[:, 0].mean():.1f} | {t[:, 1].mean():.1f} '
                    f'| {tot.mean():.1f} | {np.median(tot):.1f} | {np.percentile(tot, 90):.1f} | {tot.max():.1f} |')
    if rows:
        L += ['', '## Time per study (seconds, CT file to level map in memory; stage 1 and stage 2 each time their own '
              'steps)', '', '| set | studies | stage 1 mean | stage 2 mean | total mean | total median | total p90 | '
              'total max |', '|---|---|---|---|---|---|---|---|'] + rows
        L += ['', 'Stage 2 resamples the CT to 1.5 mm again for the landmark models (stage 1 already does it for the '
              'TotalSegmentator encoder): sharing it would save the "landmarks: CT to 1.5 mm" step.']
    else:
        L += ['', 'Time: not measured in this run (stage 2 reused the landmark maps and level caches of an earlier '
              'run, whose summary has the times).']
    text = '\n'.join(L) + '\n'
    with open(pipeline_summary_path(args), 'w') as f:
        f.write(text)
    print(text, flush=True)


# ----------------------------------------------------------------------------------------------- main
def main():
    args = parse_args()
    os.makedirs(args.eval_dir, exist_ok=True)
    _, rows = ltr.read_split()
    if args.summary_only:
        for t in args.sets:
            meta = os.path.join(result_dir(args, t), 'run.json')
            if os.path.exists(meta):
                with open(meta) as f:
                    write_summary(args, t, json.load(f))
        write_pipeline_summary(args)
        return
    for t in args.sets:
        if stage1_run(args, t) is None:
            print(f'no stage 1 results for {t} in {args.stage1_eval} (run stage1.py first)', flush=True)
            sys.exit(2)                                     # run_pipeline.sh does not retry exit code 2
    if args.landmarks == 'precomputed' and not os.path.isdir(os.path.join(args.landmarks_dir, 'verse', 'ribs')):
        print(f'no precomputed landmarks in {args.landmarks_dir}', flush=True)
        sys.exit(2)
    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    model, epoch, ck_path = lte.load_model(args.run_dir, args.level_checkpoint, device)     # exits 2 when missing
    amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    lm_models = {}
    if args.landmarks == 'run':
        root = llm.PATHS[args.where]['ts']
        lm_models = {n: llm.load_ts(os.path.join(root, d), device) for n, d in llm.MODEL_DIRS.items()}
    info = dict(level_run=args.level_run, checkpoint=args.level_checkpoint, epoch=epoch, checkpoint_path=ck_path,
                checkpoint_mtime=os.path.getmtime(ck_path), landmark_features=len(ltr.LANDMARK_NAMES),
                decoder='skip anywhere' if ltr.SKIP_GAP is None else f'skip only at a gap (SKIP_GAP {ltr.SKIP_GAP})',
                landmarks=args.landmarks, gpu=torch.cuda.get_device_name(device))
    print(f'level model {ck_path} (epoch {epoch}, {info["decoder"]}); landmarks {args.landmarks} '
          f'({args.landmarks_dir}); stage 1 masks {args.stage1_out}', flush=True)
    failed = []
    for t in args.sets:
        failed += run_set(model, lm_models, args, t, info, rows, device, amp)
    write_pipeline_summary(args)
    if failed:
        print(f'{len(failed)} studies failed: {failed}', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
