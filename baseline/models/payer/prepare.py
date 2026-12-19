"""Payer et al. data preparation (run once before training.sh; resumable, exit 75 = not finished in --hours, prepare.sh
then queues the next job):
  1. every train (141) + val (120) scan of split.csv -> verse2020_dataset/images_reoriented/<scan>.nii.gz (+ _seg)
     and landmarks/<scan>.json: the authors' preprocess.py (RAI, smoothing sigma 0.75 mm, clamp) applied to the
     prepared 0.7 mm scans; landmarks = centres of mass of the ground-truth labels (data.py)
  2. the inference inputs of the test sets (default: VerSe test 113 -> images_verse_test/, RSNA2022 87 ->
     images_rsna/), the same preprocessing
  3. setup/: landmarks.csv, valid_landmarks.csv, cv/0/{train,val}.txt, possible_successors.pickle (the authors'),
     units_distances.pickle (the landmark-graph statistics, from the train ground truth; units_distances.json)
Output: <out>/payer/verse2020_dataset/ (compressed NIfTI; roughly the size of the prepared scans of these sets).
  uv run prepare.py -c          (in this folder: its own environment, see pyproject.toml / README.md)
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import config as C            # noqa: E402
from payer import data as D               # noqa: E402

SAFETY_S = 600                            # stop submitting scans this long before the time budget ends


def job_done(job, paths):
    scan, _, test_set, _ = job
    if test_set is None:
        return os.path.exists(D.landmark_file(paths, scan))
    return os.path.exists(os.path.join(D.test_images_dir(paths, test_set), scan + '.nii.gz'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    C.add_location_args(p)
    C.add_time_args(p, 23.0)
    p.add_argument('--workers', type=int, default=0, help='scans converted in parallel (default: min(8, CPUs))')
    p.add_argument('--sets', nargs='*', default=['verse_test', 'rsna'], choices=[s for s in C.SETS if s != 'verse_train'],
                   help='test sets whose inference inputs are written too (default verse_test rsna)')
    args = p.parse_args(argv)
    paths = C.paths_of(args)
    C.check_split()
    deadline = C.Deadline(args.hours)
    workers = args.workers or min(8, C.n_cpus())

    jobs = [(s, 'verse', None, paths) for s in C.scans('train') + C.scans('val')]
    for test_set in args.sets:
        dataset, scans = C.set_scans(test_set, paths)
        jobs += [(s, dataset, test_set, paths) for s in scans]
    for d in [D.train_images_dir(paths)] + [D.test_images_dir(paths, t) for t in args.sets]:
        os.makedirs(d, exist_ok=True)
        for tmp in glob.glob(os.path.join(d, '*.tmp*.nii.gz')):     # left by a job that was stopped
            os.remove(tmp)
    todo = [j for j in jobs if not job_done(j, paths)]
    print(f'Payer data -> {D.dataset_dir(paths)}: {len(jobs) - len(todo)} of {len(jobs)} scans done, {len(todo)} to '
          f'convert ({workers} workers)', flush=True)
    t0 = time.time()
    if todo:
        with mp.get_context('spawn').Pool(workers, maxtasksperchild=1) as pool:
            for k, msg in enumerate(pool.imap_unordered(D.prepare_scan, todo), 1):
                print(f'  [{k}/{len(todo)}] {msg} ({time.time() - t0:.0f} s)', flush=True)
                if deadline.passed(SAFETY_S) and k < len(todo):
                    print(f'time budget used up: exit {C.EXIT_RESUBMIT} (the next job continues)', flush=True)
                    pool.terminate()
                    return C.EXIT_RESUBMIT
    missing = [j[0] for j in jobs if not job_done(j, paths)]
    if missing:
        print(f'{len(missing)} scans not converted (e.g. {missing[:3]})', flush=True)
        return 1
    info = D.write_setup(paths)
    info.update(sets=args.sets, scans=len(jobs), complete=True, time=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(os.path.join(D.dataset_dir(paths), 'prepare.json'), 'w') as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=1), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
