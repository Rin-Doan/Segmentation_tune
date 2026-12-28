"""Job helpers of the GPU training scripts (nnU-Net launcher, SLoRD): torch thread settings, the hang watchdog, a
free port for DDP, and NCCL process-group start.

single_threaded_torch: on the GPU torch's own thread pool is switched off first, as nnU-Net's nnUNetv2_train does.
Data loading processes are forked from the training process, and a fork after torch has used its OpenMP pool can
deadlock them (seen in a smoke test of the nnU-Net baselines, 1 start in 8: every augmentation worker stuck in
batchgeneratorsv2's fft_conv, no epoch ever started; 0 in 12 after the fix).

start_watchdog: a job that hangs anyway (a stuck worker, a file system that stops answering) would sit until SLURM
ends it, and the chain of jobs would stop there (no exit 75, no next job). The watchdog ends the process with exit 75
when the training log has not changed for --watchdog-min minutes: the hang costs one job, the next one resumes.

init_ddp: bind this rank to cuda:rank, then join the NCCL group. Calling init_process_group first leaves every rank
on cuda:0; the first collective then hangs until NCCL's 10 min timeout (seen on the cluster: MedNeXt and nnU-Net
ResEnc L, both ranks waiting on ALLGATHER of 1 element).
"""
import glob
import os
import socket
import threading
import time

from . import config as C


def single_threaded_torch():
    """torch.set_num_threads(1) + set_num_interop_threads(1); must run before torch does any parallel work in this
    process (call it first thing in main() and in every spawned DDP process)."""
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:        # already set or parallel work started: the intra-op setting is the one that matters
        pass


def start_watchdog(pattern, minutes):
    """Daemon thread: when no file matching the glob `pattern` has changed for `minutes` since this call (a hung job),
    print why and end the process with exit 75 (SLURM ends the rest of the job; the next job resumes from its
    checkpoint). minutes <= 0: off."""
    if not minutes or minutes <= 0:
        return
    start = time.time()

    def watch():
        while True:
            time.sleep(30)
            stamps = [os.path.getmtime(p) for p in glob.glob(pattern)]
            last = max([start] + [t for t in stamps if t >= start])
            if time.time() - last > minutes * 60:
                print(f'watchdog: {pattern} has not changed for {minutes:g} min, the job looks hung: exit '
                      f'{C.EXIT_RESUBMIT} (the next job resumes from the last checkpoint)', flush=True)
                os._exit(C.EXIT_RESUBMIT)

    threading.Thread(target=watch, daemon=True, name='watchdog').start()


def add_watchdog_arg(parser, minutes=60.0):
    parser.add_argument('--watchdog-min', type=float, default=minutes,
                        help=f'exit {C.EXIT_RESUBMIT} when the training log has not changed for this many minutes '
                             f'(default {minutes:g}; 0 = off)')
    return parser


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def init_ddp(rank, world):
    """set_device(rank), then NCCL init_process_group with that device_id. world is unused except as a reminder
    that this is only called for DDP (world > 1)."""
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world, device_id=torch.device('cuda', rank))
    print(f'DDP rank {rank}/{world} on cuda:{rank} ({torch.cuda.get_device_name(rank)})', flush=True)


def ddp_worker_died(exc):
    """True when a spawned DDP worker was aborted (NCCL timeout raises SIGABRT). Those jobs should exit 75."""
    text = str(exc)
    return 'SIGABRT' in text or 'NCCL' in text or 'collective' in text.lower()
