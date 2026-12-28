"""Two-GPU NCCL smoke test for the baseline DDP launcher. Not part of a training run.

  uv run common/ddp_smoke.py
"""
import os
import sys

import torch
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.jobs import free_port, init_ddp, single_threaded_torch  # noqa: E402


def worker(rank, world):
    single_threaded_torch()
    init_ddp(rank, world)
    t = torch.tensor([rank + 1.0], device=f'cuda:{rank}')
    gathered = [torch.zeros(1, device=f'cuda:{rank}') for _ in range(world)]
    torch.distributed.all_gather(gathered, t)
    vals = [float(x.item()) for x in gathered]
    print(f'rank {rank} allgather {vals} device={torch.cuda.current_device()} '
          f'name={torch.cuda.get_device_name(rank)}', flush=True)
    if vals != [1.0, 2.0]:
        raise RuntimeError(f'allgather mismatch: {vals}')
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def main():
    single_threaded_torch()
    world = torch.cuda.device_count()
    print(f'visible GPUs={world} CVD={os.environ.get("CUDA_VISIBLE_DEVICES")}', flush=True)
    if world != 2:
        print(f'expected 2 visible GPUs, got {world}', flush=True)
        return 1
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(free_port())
    mp.spawn(worker, args=(world,), nprocs=world, join=True)
    print('DDP smoke ok', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
