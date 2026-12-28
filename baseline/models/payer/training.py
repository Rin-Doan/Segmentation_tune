"""Payer et al. training: the authors' three training scripts (vendor/verse2020/training/main_*.py: their networks,
losses, augmentation and hyperparameters; TF 2.15 patches only, PATCHES.md), one network after the other:
  spine_localization       U-Net, 8 mm, 10,000 iterations: heatmap of the spine -> its bounding box
  vertebrae_localization   SpatialConfiguration-Net, 2 mm, 50,000 iterations: 26 landmark heatmaps
  vertebrae_segmentation   U-Net, 1 mm, 128 x 128 x 96 crop around one landmark, 50,000 iterations: that vertebra
Batch 1, Adam 1e-4 decayed exponentially (x 0.1 over the run), mixed precision, snapshots every 5,000 iterations;
the final networks are the ones of the last iteration (as the authors' Docker models).
What differs from running their scripts: train = split.csv's 141 train scans, val = its 120 val scans (setup cv 0,
prepare.py); the data augmentation runs in tf.data threads of this process (use_pyro_dataset = False: no separate
Pyro data server); no test on val during training (test_iter > max_iter; it only logged scores); fixed output folders
(<out>/payer/runs/<stage>/, no timestamp) and resume: a job that runs out of time saves a checkpoint and exits 75
(training.sh queues the next job, which continues from it). The moving average of the gradient norm (the clipping
threshold of their train_step) is saved with the checkpoint, so a resumed run clips as an uninterrupted one.
Outside the scan the resampling pads with -200 HU, the air value of the prepared (clipped) CT, instead of the code's
-1024 HU (air of unclipped CT; data.py use_air_padding).
No GPU (smoke tests only): float32 and channels_last (TensorFlow's CPU Conv3D needs it).
  uv run training.py -c                                   # the three stages in order (each resumes)
  uv run training.py -c --stage vertebrae_segmentation    # one stage (three jobs can run side by side)
"""
import argparse
import functools
import json
import os
import sys
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import config as C                                    # noqa: E402
from common.jobs import add_watchdog_arg, start_watchdog          # noqa: E402
from payer import data as D                                       # noqa: E402

SAFETY_S = 300                  # stop (save, exit 75) this long before the job's time budget ends


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    C.add_location_args(p)
    C.add_time_args(p, 23.0)
    p.add_argument('--stage', nargs='+', default=['all'], choices=('all',) + D.STAGES,
                   help='stages to train (default all, in order)')
    p.add_argument('--iters', type=int, default=0,
                   help="iterations per stage instead of the authors' (smoke tests; own folders runs/<stage>_iters<N>, "
                        "test.py --iters N tests them)")
    add_watchdog_arg(p)
    return p.parse_args(argv)


def make_loop(stage, paths, args, deadline, gpu):
    """The authors' MainLoop of `stage` with the changes listed in the module docstring."""
    import tensorflow as tf
    from tensorflow.keras import mixed_precision
    mod = D.vendor_module('training', stage)
    D.use_air_padding(mod)
    from tensorflow_train_v2.dataset.dataset_iterator import DatasetIterator
    from tensorflow_train_v2.utils.output_folder_handler import OutputFolderHandler
    if not gpu:     # no device to prefetch to
        mod.DatasetIterator = functools.partial(DatasetIterator, prefetch_to_device=None)

    class Loop(mod.MainLoop):
        def __init__(self):
            super().__init__(D.CV, mod.dotdict(dict(D.TRAIN_CONFIG[stage], cv=D.CV)))
            self.stage = stage
            self.out_dir = D.run_dir(paths, stage, args.iters)
            self.local_base_folder = D.dataset_dir(paths)
            self.use_pyro_dataset = False
            self.save_output_images = False
            self.save_debug_images = False
            if args.iters:
                self.max_iter = args.iters
            self.test_iter = self.max_iter + 1
            self.saved_iter = None
            self.stopped = False
            if not gpu:
                mixed_precision.set_global_policy('float32')
                self.use_mixed_precision = False
                self.data_format = 'channels_last'
                self.network_parameters['data_format'] = self.data_format
                self.call_model_and_loss = tf.function(mod.MainLoop.call_model_and_loss.__get__(self, type(self)))

        def init_tf(self):
            try:
                super().init_tf()
            except RuntimeError:        # a later stage in this process: memory growth is set already
                pass

        def init_output_folder_handler(self):
            self.output_folder_handler = OutputFolderHandler(self.out_dir, use_timestamp=False, files_to_copy=[],
                                                             stdout_file_name=None)

        def init_checkpoint(self):
            super().init_checkpoint()
            self.checkpoint.norm_moving_average = self.norm_moving_average

        def save_model(self):
            super().save_model()
            self.saved_iter = self.current_iter

        def train(self):
            """MainLoopBase.train, plus: a snapshot at the last iteration also when it is not a multiple of
            snapshot_iter (--iters), and the job's time budget (save, stop)."""
            import numpy as np
            self.saved_iter = self.current_iter if self.load_model_filename else None
            while self.current_iter <= self.max_iter:
                if not self.first_iteration and (self.current_iter % self.snapshot_iter == 0
                                                 or self.current_iter == self.max_iter):
                    self.save_model()
                if self.current_iter < self.max_iter and deadline.passed(SAFETY_S):
                    if self.saved_iter != self.current_iter:
                        self.save_model()
                    self.stopped = True
                    return
                if self.current_iter < self.max_iter:
                    self.train_step()
                    if self.loss_metric_logger_train is not None and (self.current_iter % self.disp_iter) == 0:
                        values = self.loss_metric_logger_train.finalize(self.current_iter)
                        if self.raise_on_nan_loss and self.loss_name_for_nan_loss_check in values:
                            if np.isnan(values[self.loss_name_for_nan_loss_check]):
                                raise RuntimeError(f"'{self.loss_name_for_nan_loss_check}' is nan")
                self.current_iter += 1
                self.first_iteration = False

    return Loop()


def train_stage(stage, paths, args, deadline, gpu):
    import tensorflow as tf
    out = D.run_dir(paths, stage, args.iters)
    os.makedirs(out, exist_ok=True)
    loop = make_loop(stage, paths, args, deadline, gpu)
    latest = tf.train.latest_checkpoint(os.path.join(out, 'weights'))
    if latest:
        loop.load_model_filename = latest
        loop.current_iter = int(latest.rsplit('-', 1)[1])
    print(f'=== {stage}: iteration {loop.current_iter} of {loop.max_iter} '
          f'({"resumed from " + latest if latest else "new"}) -> {out}', flush=True)
    t0 = time.time()
    start_iter = loop.current_iter
    loop.run()
    print(f'=== {stage}: {min(loop.current_iter, loop.max_iter) - start_iter} iterations in '
          f'{(time.time() - t0) / 3600:.2f} h'
          f'{" (stopped: time budget)" if loop.stopped else ""}; optimizer step {int(loop.optimizer.iterations)}',
          flush=True)
    if loop.stopped:
        return C.EXIT_RESUBMIT
    final = tf.train.latest_checkpoint(os.path.join(out, 'weights'))
    if final is None or int(final.rsplit('-', 1)[1]) != loop.max_iter:
        print(f'{stage}: no checkpoint of iteration {loop.max_iter} ({final})', flush=True)
        return 1
    if not args.iters:      # the real run: keep the final weights of the stage in <out>/models_weight/payer/<stage>
        for ext in ('.index', '.data-00000-of-00001'):
            C.copy_weights(final + ext, os.path.join(C.weights_dir(paths, 'payer'), stage))
        C.copy_weights(os.path.join(out, 'weights', 'checkpoint'), os.path.join(C.weights_dir(paths, 'payer'), stage))
    with open(D.done_file(paths, stage, args.iters), 'w') as f:
        json.dump(dict(stage=stage, max_iter=loop.max_iter, checkpoint=os.path.relpath(final, out),
                       time=time.strftime('%Y-%m-%d %H:%M:%S')), f, indent=2)
    return 0


def main(argv=None):
    args = parse_args(argv)
    paths = C.paths_of(args)
    C.check_split()
    if not D.prepared(paths):
        print(f'no prepared data in {D.dataset_dir(paths)}: run prepare.sh first', flush=True)
        return C.EXIT_STOP
    deadline = C.Deadline(args.hours)
    stages = D.STAGES if 'all' in args.stage else [s for s in D.STAGES if s in args.stage]
    todo = [s for s in stages if not os.path.exists(D.done_file(paths, s, args.iters))]
    if not todo:
        print(f'{", ".join(stages)}: trained already ({D.runs_dir(paths)})', flush=True)
        return 0
    import tensorflow as tf
    gpu = bool(tf.config.list_physical_devices('GPU'))
    print(f'TensorFlow {tf.__version__}, {"GPU" if gpu else "no GPU: CPU float32 channels_last (smoke tests only)"}; '
          f'stages to train: {", ".join(todo)}', flush=True)
    os.makedirs(D.runs_dir(paths), exist_ok=True)
    os.chdir(D.runs_dir(paths))         # the authors' scripts read '../verse2020_dataset'
    start_watchdog(os.path.join(D.runs_dir(paths), '*', 'train.csv'), args.watchdog_min)   # written every 100 its
    for stage in todo:
        rc = train_stage(stage, paths, args, deadline, gpu)
        if rc:
            return rc
    return 0


if __name__ == '__main__':
    sys.exit(main())
