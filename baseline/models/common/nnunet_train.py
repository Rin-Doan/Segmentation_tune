"""Training launcher of the nnU-Net baselines: each model folder's training.py calls main('<model>').

Fold 0 of Dataset701 = the official split (train 141 / val 120 scans; nnU-Net's per-epoch pseudo-Dice and
checkpoint_best come from the val scans). Every job resumes from checkpoint_latest.pth when there is one; the first
job of the TotalSegmentator fine-tune starts from TotalSegmentator's weights. With 2 visible GPUs the job trains with
DDP (nnU-Net's: the batch of 2 is split, 1 per GPU). The trainer stops before --hours are used up; the launcher then
exits 75 and training.sh queues the next job. Exit 0 = finished (checkpoint_final.pth), 2 = setup problem.

On the GPU torch's own thread pool is switched off first, as nnU-Net's nnUNetv2_train does, and a watchdog ends a
hung job with exit 75 (common/jobs.py).
"""
import argparse
import json
import os
import sys

import torch

from . import config as C
from . import nnunet_setup as S
from .jobs import (add_watchdog_arg, ddp_worker_died, free_port, init_ddp, single_threaded_torch,
                   start_watchdog)


def parse_args(model, argv=None):
    p = argparse.ArgumentParser(description=f'Train {S.MODELS[model]["title"]} (nnU-Net v2) on the official VerSe '
                                            f'split; resumes by itself.')
    C.add_location_args(p)
    C.add_time_args(p, 23.0)
    p.add_argument('--gpus', type=int, default=None, help='GPUs for DDP (default: all visible)')
    p.add_argument('--da-workers', type=int, default=None,
                   help='data augmentation processes per GPU (default: CPUs of the job / GPUs - 1)')
    p.add_argument('--device', default='cuda', help='cuda (default) or cpu (smoke tests)')
    p.add_argument('--epochs', type=int, default=None, help='smoke tests only: number of epochs (default 1000)')
    p.add_argument('--iters', type=int, default=None, help='smoke tests only: iterations per epoch (default 250)')
    add_watchdog_arg(p)
    return p.parse_args(argv)


def trainer_class(name):
    import importlib
    return getattr(importlib.import_module(f'common.trainers.{name}'), name)


def build_trainer(model, device):
    spec = S.MODELS[model]
    plans = json.load(open(S.plans_file(spec['plans'])))
    plans['continue_training'] = True          # popped by nnUNetTrainer.__init__
    dj = json.load(open(os.path.join(S.preprocessed_dir(), 'dataset.json')))
    return trainer_class(spec['trainer'])(plans=plans, configuration=S.CONFIGURATION, fold=0, dataset_json=dj,
                                          device=torch.device(device))


def _worker(rank, model, pretrained, world, device):
    import torch.distributed as dist
    from torch.backends import cudnn
    if world > 1:
        single_threaded_torch()             # a spawned process: torch's thread settings start from the defaults
        init_ddp(rank, world)
    trainer = build_trainer(model, device)
    out = trainer.output_folder
    resume = [f for f in ('checkpoint_latest.pth', 'checkpoint_best.pth') if os.path.exists(os.path.join(out, f))]
    if resume:
        trainer.load_checkpoint(os.path.join(out, resume[0]))
        trainer.print_to_log_file(f'resumed from {resume[0]} at epoch {trainer.current_epoch}')
    elif pretrained:
        trainer.load_totalsegmentator(pretrained)
    if torch.cuda.is_available():
        cudnn.deterministic = False
        cudnn.benchmark = True
    trainer.run_training()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def main(model, argv=None):
    args = parse_args(model, argv)
    if args.device != 'cpu':
        single_threaded_torch()
    C.check_split()
    paths = C.paths_of(args)
    deadline = C.Deadline(args.hours)
    spec = S.MODELS[model]
    n_gpu = 1 if args.device == 'cpu' else (args.gpus or max(1, torch.cuda.device_count()))
    # Plans use batch 2. Some cluster nodes expose every GPU on the machine, and DDP then fails
    # because the batch is smaller than the world size.
    if n_gpu > 2:
        print(f'{n_gpu} visible GPUs: using 2 for DDP (batch size 2)', flush=True)
        n_gpu = 2
    S.set_env(paths, args.da_workers or max(2, C.n_cpus() // n_gpu - 1))
    S.require_ready(spec['plans'])
    out = os.path.join(S.results_dir(model), 'fold_0')
    os.environ['BASELINE_WEIGHTS_DIR'] = C.weights_dir(paths, model)
    for name in ('checkpoint_best.pth', 'checkpoint_final.pth'):     # saved by an earlier job
        C.copy_weights(os.path.join(out, name), C.weights_dir(paths, model))
    if os.path.exists(os.path.join(out, 'checkpoint_final.pth')):
        print(f'{spec["title"]}: finished ({out}/checkpoint_final.pth)', flush=True)
        return 0
    pretrained = None
    if spec.get('pretrained'):
        pretrained = os.path.join(paths['ts'], 'fold_0', 'checkpoint_final.pth')
        if not os.path.exists(pretrained):
            print(f'TotalSegmentator weights missing: {pretrained}', flush=True)
            return C.EXIT_STOP
    os.environ['BASELINE_DEADLINE'] = '' if deadline.end == float('inf') else str(deadline.end)
    for k, v in (('BASELINE_EPOCHS', args.epochs), ('BASELINE_ITERS', args.iters)):
        if v:
            os.environ[k] = str(v)
    print(f'{spec["title"]}: trainer {spec["trainer"]}, plans {spec["plans"]}, {n_gpu} GPU(s), '
          f'{os.environ["nnUNet_n_proc_DA"]} augmentation processes per GPU, time budget '
          f'{args.hours} h -> {out}', flush=True)
    start_watchdog(os.path.join(out, 'training_log_*.txt'), args.watchdog_min)
    if n_gpu > 1:
        import torch.multiprocessing as mp
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ.setdefault('MASTER_PORT', str(free_port()))
        try:
            mp.spawn(_worker, args=(model, pretrained, n_gpu, args.device), nprocs=n_gpu, join=True)
        except Exception as e:
            if ddp_worker_died(e):
                print(f'{spec["title"]}: DDP worker aborted ({e}): exit {C.EXIT_RESUBMIT}', flush=True)
                return C.EXIT_RESUBMIT
            raise
    else:
        _worker(0, model, pretrained, 1, args.device)
    if os.path.exists(os.path.join(out, 'checkpoint_final.pth')):
        print(f'{spec["title"]}: training finished', flush=True)
        return 0
    print(f'{spec["title"]}: not finished in this job (checkpoint_latest saved): exit {C.EXIT_RESUBMIT}', flush=True)
    return C.EXIT_RESUBMIT


def run(model):
    """Entry point of a model folder's training.py (puts baseline/models on sys.path first)."""
    sys.exit(main(model))
