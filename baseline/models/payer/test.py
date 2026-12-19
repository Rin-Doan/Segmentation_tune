"""Payer et al. test: the authors' inference scripts (vendor/verse2020/inference/main_*.py) in the order of their Docker
pipeline (docker/start_cv.py): spine localization -> vertebrae localization (+ the landmark graph post-processing)
-> vertebrae segmentation, with the final networks of training.py (done.json of each stage), on the inference inputs
of prepare.py (VerSe test, RSNA2022). Their label map (VerSe numbers on the RAI grid of the input) goes back to the
0.7 mm (I, P, L) grid of the prepared scan -> <out>/predictions/payer/final/<set>/<scan>.nii.gz, then
common/evaluate.py scores the set (evaluation/results/payer/final/<set>/).
Inference as the authors': mixed precision on the GPU, channels_last, input smoothing sigma 0.75 mm in their Dataset
(on top of preprocess.py's, as in their Docker image), no test-time augmentation. Stage outputs (spine bounding
boxes, landmarks, the RAI label maps) stay in <out>/payer/inference/final/<set>/. A scan whose stages found nothing
gets an empty label map (listed in run.json), so it is scored as missed.
Resumes by itself: scans with a label map are skipped (exit 75 when the time budget runs out, test.sh then queues
the next job).
  uv run test.py -c [--sets verse_test rsna]
"""
import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import config as C                                    # noqa: E402
from common.jobs import add_watchdog_arg, start_watchdog          # noqa: E402
from payer import data as D                                       # noqa: E402

NAME, TITLE = 'payer', 'Payer et al. 2020'
CHECKPOINT = 'final'
# an input that builds each network before its checkpoint is restored (channels_last: z, y, x, channels)
BUILD_SHAPE = {'spine_localization': (1, 64, 64, 64, 1), 'vertebrae_localization': (1, 64, 64, 64, 1),
               'vertebrae_segmentation': (1, 96, 128, 128, 2)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    C.add_location_args(p)
    C.add_time_args(p, 23.0)
    p.add_argument('--sets', nargs='+', default=['verse_test', 'rsna'], choices=[s for s in C.SETS if s != 'verse_train'],
                   help='test sets (default verse_test rsna; prepare.py --sets writes their inputs)')
    p.add_argument('--checkpoint', default=CHECKPOINT, choices=[CHECKPOINT],
                   help='the networks of the last training iteration (the authors\' choice)')
    p.add_argument('--limit', type=int, default=0, help='first N scans of each set (quick checks)')
    p.add_argument('--iters', type=int, default=0,
                   help='test the short runs of training.py --iters N (smoke tests; results as payer_iters<N>)')
    p.add_argument('--overwrite', action='store_true', help='predict scans that have a label map again')
    p.add_argument('--no-eval', action='store_true', help='label maps only')
    add_watchdog_arg(p)
    return p.parse_args(argv)


def model_files(paths, iters=0):
    """{stage: checkpoint prefix of the final network} or None when a stage is not trained."""
    out = {}
    for stage in D.STAGES:
        f = D.done_file(paths, stage, iters)
        if not os.path.exists(f):
            return None
        with open(f) as fh:
            out[stage] = os.path.join(D.run_dir(paths, stage, iters), json.load(fh)['checkpoint'])
    return out


def make_loop(stage, image_folder, setup_folder, model_file, ids):
    """The authors' inference MainLoop of `stage`, initialised as their __main__ does, for the image ids `ids`."""
    import tensorflow as tf
    mod = D.vendor_module('inference', stage)
    D.use_air_padding(mod)
    from tensorflow_train_v2.utils.output_folder_handler import OutputFolderHandler

    class Loop(mod.MainLoop):
        loaded = None

        def init_tf(self):
            try:
                super().init_tf()
            except RuntimeError:        # a later stage in this process: memory growth is set already
                pass

        def init_output_folder_handler(self):
            self.output_folder_handler = OutputFolderHandler(self.output_folder, use_timestamp=False, files_to_copy=[],
                                                             stdout_file_name=None)

        def load_model(self, model_filename=None, assert_consumed=False):
            """Restore once (their test() restores on every call); the network is built first, so a checkpoint
            that does not fit it fails here instead of leaving random weights (they use expect_partial only)."""
            model_filename = model_filename or self.load_model_filename
            if self.loaded == model_filename:
                return
            self.model(tf.zeros(BUILD_SHAPE[stage]), training=False)
            status = self.checkpoint.restore(model_filename)
            status.assert_existing_objects_matched()
            status.expect_partial()
            print(f'{stage}: restored {model_filename}', flush=True)
            self.loaded = model_filename

    cfg = mod.dotdict(dict(D.INFER_CONFIG[stage], cv='inference', load_model_filenames=[model_file],
                           image_folder=image_folder, setup_folder=setup_folder,
                           output_folder=os.path.join(setup_folder, stage)))
    loop = Loop(cfg)
    loop.save_output_images = False
    loop.image_id_list = list(ids)
    loop.init_model()
    loop.init_output_folder_handler()
    loop.init_checkpoint()
    loop.init_datasets()
    return loop


def stage_outputs(work):
    """Scans with spine boxes / landmarks in the stage outputs of the last run."""
    import csv
    out = {}
    for stage, name in (('spine_localization', 'bbs.csv'), ('vertebrae_localization', 'valid_landmarks.csv')):
        p = os.path.join(work, stage, name)
        rows = list(csv.reader(open(p))) if os.path.exists(p) else []
        out[stage] = {r[0]: len(r) - 1 for r in rows if r}
    return out


def run_set(test_set, models, paths, args, deadline):
    name = NAME + (f'_iters{args.iters}' if args.iters else '')
    import SimpleITK as sitk
    import tensorflow as tf
    from common import evaluate as E
    dataset, scans = C.set_scans(test_set, paths)
    if args.limit:
        scans = scans[:args.limit]
    image_folder = D.test_images_dir(paths, test_set)
    missing = [s for s in scans if not os.path.exists(os.path.join(image_folder, s + '.nii.gz'))]
    if missing:
        print(f'{test_set}: {len(missing)} inputs missing in {image_folder} (e.g. {missing[:3]}): run prepare.py '
              f'--sets {test_set}', flush=True)
        return C.EXIT_STOP
    work = D.inference_dir(paths, args.checkpoint + (f'_iters{args.iters}' if args.iters else ''), test_set)
    out_dir = os.path.join(paths['out'], 'predictions', name, args.checkpoint, test_set)
    os.makedirs(out_dir, exist_ok=True)
    todo = [s for s in scans if args.overwrite or not os.path.exists(os.path.join(out_dir, s + '.nii.gz'))]
    print(f'{TITLE} on {test_set}: {len(scans) - len(todo)} of {len(scans)} scans done, {len(todo)} to predict -> '
          f'{out_dir}', flush=True)
    info_file = os.path.join(out_dir, 'run.json')
    info = json.load(open(info_file)) if os.path.exists(info_file) else {}
    empty = {s: r for s, r in info.get('empty', {}).items() if s not in todo}
    if todo:
        if deadline.passed(1800):
            return C.EXIT_RESUBMIT
        t0 = time.time()
        os.makedirs(work, exist_ok=True)
        loop = make_loop('spine_localization', image_folder, work, models['spine_localization'], todo)
        loop.test()
        del loop
        tf.keras.backend.clear_session()
        print(f'  spine localization: {len(todo)} scans in {time.time() - t0:.0f} s', flush=True)
        t0 = time.time()
        loop = make_loop('vertebrae_localization', image_folder, work, models['vertebrae_localization'], todo)
        here = os.getcwd()
        os.chdir(D.setup_dir(paths))        # their code opens the landmark-graph pickles in the working directory
        try:
            loop.test()
        finally:
            os.chdir(here)
        del loop
        tf.keras.backend.clear_session()
        print(f'  vertebrae localization: {len(todo)} scans in {time.time() - t0:.0f} s', flush=True)
        found = stage_outputs(work)
        loop = make_loop('vertebrae_segmentation', image_folder, work, models['vertebrae_segmentation'], [])
        longest = 0.0
        for k, scan in enumerate(todo, 1):
            if deadline.passed(1.5 * longest + 300):
                print(f'time budget used up: exit {C.EXIT_RESUBMIT} (the next job continues)', flush=True)
                return C.EXIT_RESUBMIT
            t0 = time.time()
            seg_file = os.path.join(work, 'vertebrae_segmentation', scan + '_seg.nii.gz')
            if os.path.exists(seg_file):
                os.remove(seg_file)
            if found['vertebrae_localization'].get(scan):
                loop.image_id_list = [scan]
                loop.test()
            ref_img = nib.load(C.find_volume(paths[dataset]['image'], scan))
            shape = tuple(int(n) for n in ref_img.shape[:3])
            if os.path.exists(seg_file):
                levels = D.from_rai(sitk.ReadImage(seg_file)).astype(np.uint8)
                if levels.shape != shape:
                    raise ValueError(f'{scan}: label map {levels.shape} vs scan {shape}')
                empty.pop(scan, None)
            else:
                levels = np.zeros(shape, np.uint8)
                empty[scan] = ('no spine box' if not found['spine_localization'].get(scan) else
                               'no landmarks' if not found['vertebrae_localization'].get(scan) else
                               'segmentation failed')
            C.save_like(ref_img, levels, os.path.join(out_dir, scan + '.nii.gz'))
            dt = time.time() - t0
            longest = max(longest, dt)
            names = ' '.join(C.VERSE_NAME.get(int(v), str(int(v))) for v in np.unique(levels) if v)
            print(f'  [{k}/{len(todo)}] {scan} {shape} {dt:.0f} s: {names or "nothing found (" + empty[scan] + ")"}',
                  flush=True)
        del loop
        tf.keras.backend.clear_session()
    with open(info_file, 'w') as f:
        json.dump(dict(model=name, title=TITLE, checkpoint=args.checkpoint, models=models, test_set=test_set,
                       stage_outputs=work, empty=empty, time=time.strftime('%Y-%m-%d %H:%M:%S')), f, indent=2)
    if empty:
        print(f'{test_set}: {len(empty)} scans with an empty label map: {empty}', flush=True)
    if not args.no_eval:
        E.evaluate_set(paths, name, TITLE, args.checkpoint, test_set, dataset, scans, out_dir, limit=bool(args.limit))
    return 0


def main(argv=None):
    args = parse_args(argv)
    paths = C.paths_of(args)
    C.check_split()
    models = model_files(paths, args.iters)
    if models is None:
        print(f'not every stage is trained ({D.runs_dir(paths)}/*/done.json): run training.sh first', flush=True)
        return C.EXIT_STOP
    deadline = C.Deadline(args.hours)
    import tensorflow as tf
    gpu = bool(tf.config.list_physical_devices('GPU'))
    print(f'TensorFlow {tf.__version__}, {"GPU (mixed precision)" if gpu else "no GPU (float32)"}; networks: '
          f'{json.dumps(models, indent=1)}', flush=True)
    start_watchdog(os.path.join(D.root(paths), 'inference', '*', '*', '*', '*'), args.watchdog_min)
    for test_set in args.sets:
        rc = run_set(test_set, models, paths, args, deadline)
        if rc:
            return rc
    return 0


if __name__ == '__main__':
    sys.exit(main())
