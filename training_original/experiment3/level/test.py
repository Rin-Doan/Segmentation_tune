"""Experiment 3, vertebra levels: tests the level model of training.py on the two test sets, VerSe test (split.csv: the
official VerSe 2019 + 2020 test sets, 113 scans; summaries also by release, test19 / test20) and RSNA2022 (87 scans,
C1 .. T4), in two modes:
  gt      the vertebrae of the ground truth, as in training (where each vertebra is + its components; C1, C2 and
          vertebrae without parts get TotalSegmentator's mask): the level model alone
  stage1  the vertebrae of this tree's stage 1 (../../inference/stage1.py: CT -> components -> 4 colours -> vertebrae;
          training.PATHS stage1), the same zero-shot TotalSegmentator masks for C1 / C2: the whole pipeline from the CT.
          Needs stage 1's masks of the test set; inference/stage2.py does the same with stage 1's own TotalSegmentator
          decoder and checks that its caches belong to the current stage 1 run (this script does not: delete
          <out>/cache_1.5mm/stage1 when stage 1 has run again). ../../run_all.sh runs --mode gt only.
  Both: the sacrum is not an input vertebra (training.py, Scan): stage 1 pieces mostly on TotalSegmentator's S1 +
  sacrum are left out with it (an L5 that TotalSegmentator calls S1 is then missed).
Baseline: zero-shot TotalSegmentator (the saved Dataset292 predictions): the TotalSegmentator label on most of each
ground-truth vertebra.

Scoring, per ground-truth vertebra (0.7 mm): the level given to the vertebra (token) that holds most of it, if it holds
>= MIN_SHARE of it, else 'missed' (wrong); TotalSegmentator: its label on most of the vertebra if that label covers
>= MIN_SHARE of it, else missed. Right = the same VerSe number (L6 = 25, T13 = 28: TotalSegmentator has neither). A
scan is right when all its ground-truth vertebrae are. gt mode also: VAL_SUBCOLUMNS fixed sub-columns per scan (cut
as in training; the model only, TotalSegmentator would need the cut CT).

Decoding (training.predict_view): the Viterbi path, a skipped vertebra only where the geometry shows one missing or two
in one token (training.skip_gate, SKIP_GAP; since 2026-12-17). --skip-anywhere: the decoder before that (a skip between
any two vertebrae), written to <checkpoint>_skip_anywhere folders instead of <checkpoint>.

Outputs
  evaluation/<run>/<checkpoint>/<test set>/<mode>/per_vertebra.csv, per_token.csv, per_scan.csv, summary.md
  evaluation/<run>/<checkpoint>/<test set>/comparison.md      both modes and TotalSegmentator in one table
  <out>/<run>/predictions/<checkpoint>/<test set>/<mode>/<scan>.nii.gz   level map (uint8 VerSe numbers; the
                                                                         sacrum is not labelled), CT header
Run
  uv run test.py -s                                   # best checkpoint, both test sets, both modes
  uv run test.py -s --checkpoint final --test-set rsna --mode gt
  uv run test.py -s --limit 3 --no-save               # quick check
  uv run test.py -s --skip-anywhere --no-save         # decoder before 2026-12-17 -> <run>/best_skip_anywhere
The caches of the test scans (<out>/cache_1.5mm/<mode>/) are built on first use.
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict

import nibabel as nib
import numpy as np
import torch

import training as tr

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, 'evaluation')
MIN_SHARE = 0.5
TEST_SETS = ('verse_test', 'rsna')
MODES = ('gt', 'stage1')
ANATOMY_ORDER = ('normal', 'L6', 'T13', '11T', 'L6+11T')


def region(v):
    return 'C' if v <= 7 else 'T' if v <= 19 or v == 28 else 'L' if v <= 25 else 'S'


def name(v):
    return tr.VERSE_NAME.get(int(v), str(int(v))) if v else 'missed'


def test_scans(test_set, rows, paths):
    if test_set == 'verse_test':
        return 'verse', [s for s, r in rows.items() if r['split'] == 'test']
    return 'rsna', tr.list_scans(paths['rsna']['gt'])


def load_model(run_dir, checkpoint, device):
    path = os.path.join(run_dir, f'checkpoint_{checkpoint}.pth')
    if not os.path.exists(path):
        print(f'no checkpoint {path}', flush=True)
        sys.exit(2)
    ck = torch.load(path, map_location=device, weights_only=True)
    # the landmark features this run reads (checkpoints since 2026-12-17 carry them; older runs: config.json = all 40)
    tr.set_landmarks(ck.get('landmarks') or tr.stored_landmarks(run_dir) or tr.ALL_LANDMARKS)
    model = tr.LevelModel().to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck.get('epoch'), path


def scan_info(st, test_set, rows):
    if test_set == 'verse_test':
        r = rows[st.name]
        return r['anatomy'], r['fov'], r.get('exp2_test_reason', '')
    top = max(st.levels)
    return 'normal', 'C' if top <= 7 else 'C+T', ''


@torch.no_grad()
def evaluate_scan(model, st, test_set, mode, rows):
    """-> per-vertebra rows, per-token rows, per-scan row, sub-column results [(right, total)], level map lut."""
    anatomy, fov, reason = scan_info(st, test_set, rows)
    verts, view, _ = tr.sample_view(st, None, full=True)
    pred, probs, states = tr.predict_view(model, st, verts, view)
    tok = {int(ids[0]): j for j, ids in enumerate(verts)}
    lut = np.zeros(256, np.uint8)
    tok_rows = []
    for j, ids in enumerate(verts):
        k = int(ids[0])
        lut[k + 1] = pred[j]
        top3 = np.argsort(probs[j])[::-1][:3]
        tok_rows.append(dict(scan=st.name, token=k, source='TotalSegmentator' if st.source[k] else 'parts',
                             ts_label=name(st.ts_label[k]) if st.source[k] else '',
                             label=name(st.labels[k]) if st.labels[k] else '', pred=name(pred[j]),
                             state=tr.STATES[states[j]][0],
                             right='' if not st.labels[k] else int(pred[j] == st.labels[k]),
                             top3=' '.join(f'{name(tr.OUT_LABELS[i])}:{probs[j, i]:.2f}' for i in top3)))
    vrows = []
    for g, cnt, main, share, ts_lab, ts_share, _ in st.gt_tab:
        g, main = int(g), int(main)
        p, p_true, p_pred = 0, np.nan, np.nan
        if main >= 0 and share >= MIN_SHARE and main in tok:
            j = tok[main]
            p = int(pred[j])
            p_pred = float(probs[j].max())
            p_true = float(probs[j, tr.OUT_LABELS.index(g)]) if g in tr.OUT_LABELS else 0.0
        t = int(ts_lab) if ts_share >= MIN_SHARE else 0
        vrows.append(dict(scan=st.name, anatomy=anatomy, fov=fov, reason=reason, level=name(g), number=g,
                          region=region(g), voxels=int(cnt), token=main, token_share=round(float(share), 3),
                          pred=name(p), right=int(p == g), off_by=level_offset(p, g), p_true=round(p_true, 4),
                          p_pred=round(p_pred, 4), ts_pred=name(t), ts_right=int(t == g), ts_off_by=level_offset(t, g),
                          ts_share=round(float(ts_share), 3)))
    sub = []
    if mode == 'gt':
        for verts_s, view_s, _ in tr.val_views(st)[1:]:
            pr, _, _ = tr.predict_view(model, st, verts_s, view_s)
            lab = np.array([st.labels[ids[0]] for ids in verts_s])
            m = (lab > 0) & (lab != tr.SACRUM)
            sub.append((int((pr[m] == lab[m]).sum()), int(m.sum())))
    srow = dict(scan=st.name, anatomy=anatomy, fov=fov, reason=reason, n_gt=len(vrows),
                right=sum(r['right'] for r in vrows), all_right=int(all(r['right'] for r in vrows)),
                ts_right=sum(r['ts_right'] for r in vrows), ts_all_right=int(all(r['ts_right'] for r in vrows)),
                n_tokens=len(verts), missed=sum(r['pred'] == 'missed' for r in vrows),
                gt=' '.join(r['level'] for r in vrows), pred=' '.join(r['pred'] for r in vrows),
                ts=' '.join(r['ts_pred'] for r in vrows), tokens=' '.join(name(p) for p in pred))
    return vrows, tok_rows, srow, sub, lut


def level_offset(p, g):
    """Signed distance in levels (predicted - true; '' when missed or not comparable)."""
    order = [1, 2, 3, 4, 5, 6, 7] + list(range(8, 20)) + [28] + list(range(20, 26)) + [26]
    if not p or p not in order or g not in order:
        return ''
    return order.index(p) - order.index(g)


def save_level_map(st, lut, cache, mode, dataset, ct_path, out):
    t = np.load(tr.tokens_path(cache, mode, dataset, st.name))
    tok, start, shape = t['tokens'], t['start'], t['shape']
    full = np.zeros(tuple(shape), np.uint8)
    full[tuple(slice(s, s + n) for s, n in zip(start, tok.shape))] = lut[tok]
    img = nib.load(ct_path)
    hdr = img.header.copy()
    hdr.set_data_dtype(np.uint8)
    hdr['scl_slope'], hdr['scl_inter'] = 1, 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-7] + f'.tmp{os.getpid()}.nii.gz'
    nib.save(nib.Nifti1Image(full, img.affine, hdr), tmp)
    os.replace(tmp, out)


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pct(a, b):
    return f'{a}/{b} ({100 * a / b:.1f} %)' if b else '-'


def summary_md(test_set, mode, vrows, srows, sub, info):
    L = [f'# {test_set}, {mode} vertebrae: level model vs zero-shot TotalSegmentator', '',
         f'Run {info["run"]}, checkpoint {info["checkpoint"]} (epoch {info["epoch"]}), decoder: {info["decoder"]}. '
         f'{len(srows)} scans, '
         f'{len(vrows)} ground-truth vertebrae. Right = the level of the vertebra mask holding >= {MIN_SHARE:.0%} '
         f'of the ground-truth vertebra (TotalSegmentator: its label covering >= {MIN_SHARE:.0%}).', '',
         '| | level model | zero-shot TotalSegmentator |', '|---|---|---|']
    n = len(vrows)
    L.append(f'| vertebrae right | {pct(sum(r["right"] for r in vrows), n)} | '
             f'{pct(sum(r["ts_right"] for r in vrows), n)} |')
    L.append(f'| scans all right | {pct(sum(r["all_right"] for r in srows), len(srows))} | '
             f'{pct(sum(r["ts_all_right"] for r in srows), len(srows))} |')
    L.append(f'| vertebrae missed | {pct(sum(r["pred"] == "missed" for r in vrows), n)} | '
             f'{pct(sum(r["ts_pred"] == "missed" for r in vrows), n)} |')
    for k in (1, 2):
        L.append(f'| off by {k} level{"s" if k > 1 else ""} | '
                 f'{pct(sum(r["off_by"] != "" and abs(r["off_by"]) == k for r in vrows), n)} | '
                 f'{pct(sum(r["ts_off_by"] != "" and abs(r["ts_off_by"]) == k for r in vrows), n)} |')
    pt = [r['p_true'] for r in vrows if not np.isnan(r['p_true'])]
    if pt:
        L.append(f'| mean probability of the true level | {np.mean(pt):.3f} | - |')
    if sub:
        a, b = sum(x for x, _ in sub), sum(y for _, y in sub)
        L.append(f'| sub-columns ({tr.VAL_SUBCOLUMNS} per scan): vertebrae right | {pct(a, b)} | - |')
    for key, title in (('anatomy', 'anatomy'), ('fov', 'field of view'), ('reason', 'VerSe release of the test scan'),
                       ('region', 'region'), ('level', 'level')):
        groups = defaultdict(list)
        for r in vrows:
            groups[r[key]].append(r)
        if len(groups) < 2 and key != 'level':
            continue
        sgroups = defaultdict(list)
        if key in ('anatomy', 'fov', 'reason'):
            for r in srows:
                sgroups[r[key]].append(r)
        order = sorted(groups, key=lambda g: (ANATOMY_ORDER.index(g) if g in ANATOMY_ORDER else 99, g))
        if key == 'level':
            order = sorted(groups, key=lambda g: level_offset(groups[g][0]['number'], 1) or 0)
        L += ['', f'## By {title}', '', '| | vertebrae | model right | TotalSegmentator right |'
              + (' scans | model scans right | TotalSegmentator scans right |' if sgroups else ''),
              '|---|---|---|---|' + ('---|---|---|' if sgroups else '')]
        for g in order:
            v = groups[g]
            line = (f'| {g or "-"} | {len(v)} | {pct(sum(r["right"] for r in v), len(v))} | '
                    f'{pct(sum(r["ts_right"] for r in v), len(v))} |')
            if sgroups:
                s = sgroups[g]
                line += (f' {len(s)} | {pct(sum(r["all_right"] for r in s), len(s))} | '
                         f'{pct(sum(r["ts_all_right"] for r in s), len(s))} |')
            L.append(line)
    wrong = Counter((r['level'], r['pred']) for r in vrows if not r['right'])
    if wrong:
        L += ['', '## Most frequent model errors (true -> predicted)', '']
        L += [f'- {a} -> {b}: {c}' for (a, b), c in wrong.most_common(15)]
    return '\n'.join(L) + '\n'


def comparison_md(test_set, results, info):
    L = [f'# {test_set}: level model vs zero-shot TotalSegmentator', '',
         f'Run {info["run"]}, checkpoint {info["checkpoint"]} (epoch {info["epoch"]}), decoder: {info["decoder"]}.', '',
         '| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |',
         '|---|---|---|---|---|']
    first = next(iter(results.values()))
    vr, sr = first['vrows'], first['srows']
    tr_s = [r for r in sr if r['anatomy'] not in ('normal', '')]
    L.append(f'| zero-shot TotalSegmentator | {pct(sum(r["ts_right"] for r in vr), len(vr))} | '
             f'{pct(sum(r["ts_all_right"] for r in sr), len(sr))} | '
             f'{pct(sum(r["ts_all_right"] for r in tr_s), len(tr_s))} | - |')
    for mode, res in results.items():
        vr, sr, sub = res['vrows'], res['srows'], res['sub']
        tr_s = [r for r in sr if r['anatomy'] not in ('normal', '')]
        a, b = sum(x for x, _ in sub), sum(y for _, y in sub)
        L.append(f'| level model, {mode} vertebrae | {pct(sum(r["right"] for r in vr), len(vr))} | '
                 f'{pct(sum(r["all_right"] for r in sr), len(sr))} | '
                 f'{pct(sum(r["all_right"] for r in tr_s), len(tr_s))} | {pct(a, b) if b else "-"} |')
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tr.add_location_args(p)
    p.add_argument('--checkpoint', default='best', choices=('best', 'final', 'latest'))
    p.add_argument('--test-set', default='all', choices=TEST_SETS + ('all',))
    p.add_argument('--mode', default='all', choices=MODES + ('all',))
    p.add_argument('--limit', type=int, default=0, help='first N scans of each test set (tests)')
    p.add_argument('--no-save', action='store_true', help='no level-map NIfTIs')
    p.add_argument('--skip-anywhere', action='store_true',
                   help='decode with a skip between any two vertebrae (the decoder before 2026-12-17); outputs in '
                        '<checkpoint>_skip_anywhere folders')
    args = tr.resolve_paths(p, p.parse_args())
    if args.skip_anywhere:
        tr.SKIP_GAP = None
    tag = args.checkpoint + ('_skip_anywhere' if args.skip_anywhere else '')     # output folder name
    if not torch.cuda.is_available():
        sys.exit('needs a GPU')
    device = torch.device('cuda')
    _, rows = tr.read_split()
    sets = TEST_SETS if args.test_set == 'all' else (args.test_set,)
    modes = MODES if args.mode == 'all' else (args.mode,)
    # caches first (CPU processes), then the model on the GPU
    todo, bad = {}, {}
    for test_set in sets:
        dataset, scans = test_scans(test_set, rows, args.paths)
        if args.limit:
            scans = scans[:args.limit]
        missing = [s for s in scans if not os.path.exists(os.path.join(args.paths['landmarks'], dataset, 'ribs',
                                                                       f'{s}.nii.gz'))]
        if missing:                               # exit 2: run_training.sh does not retry
            print(f'{len(missing)} {test_set} scans have no landmarks (landmarks.py), e.g. {missing[:3]}', flush=True)
            sys.exit(2)
        todo[test_set] = (dataset, scans)
        for mode in modes:
            bad[test_set, mode] = tr.build_cache([(dataset, s, mode, args.paths, args.cache, test_set, True)
                                                  for s in scans], f'{test_set} {mode}')
    model, epoch, ck_path = load_model(args.run_dir, args.checkpoint, device)
    info = dict(run=args.run_name, checkpoint=args.checkpoint, epoch=epoch,
                decoder='skip anywhere' if tr.SKIP_GAP is None else f'skip only at a gap (SKIP_GAP {tr.SKIP_GAP})')
    print(f'{ck_path} (epoch {epoch})', flush=True)
    for test_set, (dataset, scans) in todo.items():
        results = {}
        for mode in modes:
            t0 = time.time()
            out_dir = os.path.join(EVAL_DIR, args.run_name, tag, test_set, mode)
            pred_dir = os.path.join(args.run_dir, 'predictions', tag, test_set, mode)
            vrows, trows, srows, sub = [], [], [], []
            for i, s in enumerate(scans):
                path = tr.cache_path(args.cache, mode, dataset, s)
                if not os.path.exists(path):
                    print(f'  {s}: no cache ({dict(bad[test_set, mode]).get(s, "?")})', flush=True)
                    continue
                if tr.free_gb() < tr.MIN_FREE_GB:
                    print(f'only {tr.free_gb():.0f} GB RAM free: stopped', flush=True)
                    sys.exit(tr.EXIT_LOW_RAM)
                st = tr.Scan(path, device, rows.get(s))
                if not st.n:
                    continue
                v, t, srow, sb, lut = evaluate_scan(model, st, test_set, mode, rows)
                vrows += v
                trows += t
                srows.append(srow)
                sub += sb
                if not args.no_save:
                    save_level_map(st, lut, args.cache, mode, dataset,
                                   tr.find_volume(args.paths[dataset]['image'], s),
                                   os.path.join(pred_dir, f'{s}.nii.gz'))
                del st
                if (i + 1) % 10 == 0:
                    print(f'  {test_set} {mode}: {i + 1}/{len(scans)} scans ({time.time() - t0:.0f} s)', flush=True)
            torch.cuda.empty_cache()
            write_csv(os.path.join(out_dir, 'per_vertebra.csv'), vrows)
            write_csv(os.path.join(out_dir, 'per_token.csv'), trows)
            write_csv(os.path.join(out_dir, 'per_scan.csv'), srows)
            md = summary_md(test_set, mode, vrows, srows, sub, info)
            with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
                f.write(md)
            with open(os.path.join(out_dir, 'run.json'), 'w') as f:
                json.dump(dict(info, checkpoint_path=ck_path, scans=len(srows), seconds=round(time.time() - t0),
                               not_cached=bad[test_set, mode]), f, indent=1)
            print('\n'.join(md.splitlines()[:12]), flush=True)
            results[mode] = dict(vrows=vrows, srows=srows, sub=sub)
        if results:
            cmp = comparison_md(test_set, results, info)
            os.makedirs(os.path.join(EVAL_DIR, args.run_name, tag, test_set), exist_ok=True)
            with open(os.path.join(EVAL_DIR, args.run_name, tag, test_set, 'comparison.md'), 'w') as f:
                f.write(cmp)
            print(cmp, flush=True)


if __name__ == '__main__':
    main()
