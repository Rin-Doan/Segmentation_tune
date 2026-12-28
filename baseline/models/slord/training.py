"""SLoRD stage 2 training (You et al., IEEE JBHI 2025, Sec. III-C and IV-A; the authors' second_stage/ code).

Patches of 3 sequential vertebrae of the 141 train scans (slord/data.py TripletPatches: centred at the middle
vertebra's spherical centroid + a random [-5, 5] voxel translation, 3 repeats per triplet and epoch); input CT + 3
Gaussian positional prompts. Loss (Eq. 11, weights of the code): L = 0.5 CE + 0.5 Dice (2 classes, class weights
0.2 / 0.8) of the binary mask of the 3 vertebrae + MSE of the 3 spherical centroids (normalised patch coordinates) +
L_contour (Eq. 9-10: mean distance in mm from each predicted contour point to the nearest of 4000 outer boundary
points of its vertebra; contour = predicted centroid + rho from the predicted coefficients and the train basis),
L_contour from epoch CONTOUR_FROM on (the code: epoch > 100). AdamW lr 5e-4, weight decay 1e-5, linear warm-up then
cosine decay, batch 16, 400 epochs (paper). Validation on the 120 val scans' triplets (one fixed translation each)
every --val-every epochs: mask Dice, centroid error (mm), contour distance (mm); checkpoint_best = lowest val contour
distance, checkpoint_final = the last epoch (test.py's default, as the other baselines).

Jobs: DDP over the job's GPUs (the batch is split), AMP fp16, checkpoint_latest every epoch, stops before --hours and
exits 75 (training.sh queues the next job, which resumes); exit 0 = finished, 2 = prepare.py not run.
Output: <out>/slord/runs/slord/ (log.txt, history.json, checkpoint_{latest,best,final}.pth).
  uv run training.py -c
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import config as C                                                     # noqa: E402
from common.jobs import (add_watchdog_arg, ddp_worker_died, free_port, init_ddp,              # noqa: E402
                         single_threaded_torch, start_watchdog)
from slord import data as D                                                        # noqa: E402
from slord import geometry as G                                                    # noqa: E402
from slord.network import SLoRD, n_params                                          # noqa: E402

EPOCHS = 400
BATCH = 16
LR = 5e-4
WEIGHT_DECAY = 1e-5
WARMUP = 10              # epochs (the paper: "linear warm-up", length not given)
CONTOUR_FROM = 101       # the code: contour loss when epoch_num > 100
VAL_EVERY = 5
CLASS_WEIGHTS = (0.2, 0.8)
SAFETY_S = 300


def run_dir(paths):
    return os.path.join(D.root(paths), 'runs', 'slord')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Train SLoRD stage 2 on the official VerSe split; resumes by itself.')
    C.add_location_args(p)
    C.add_time_args(p, 23.0)
    p.add_argument('--gpus', type=int, default=None, help='GPUs for DDP (default: all visible)')
    p.add_argument('--workers', type=int, default=None, help='data loading processes per GPU (default: CPUs / GPUs - 1)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--batch', type=int, default=BATCH, help=f'global batch (default {BATCH})')
    p.add_argument('--accum', type=int, default=0,
                   help='micro-batches per step on each GPU (default: 1 on GPUs with >= 28 GB, else 2: a batch of 8 '
                        'needs ~25 GB)')
    p.add_argument('--val-every', type=int, default=VAL_EVERY)
    p.add_argument('--iters', type=int, default=0, help='smoke tests only: at most this many iterations per epoch')
    p.add_argument('--val-batches', type=int, default=0, help='smoke tests only: at most this many val batches')
    p.add_argument('--contour-from', type=int, default=CONTOUR_FROM, help=f'first epoch with L_contour '
                                                                           f'(default {CONTOUR_FROM})')
    add_watchdog_arg(p)
    return p.parse_args(argv)


def learning_rate(t, epochs):
    """t = epochs done (float): linear warm-up over WARMUP epochs, then cosine decay to 0."""
    if t < WARMUP:
        return LR * max(t, 1e-3) / WARMUP
    return LR * 0.5 * (1 + math.cos(math.pi * min(1.0, (t - WARMUP) / max(1, epochs - WARMUP))))


class Losses:
    def __init__(self, basis, device):
        self.U = torch.from_numpy(basis['U']).to(device)                   # (N, k)
        self.cmean = torch.from_numpy(basis['coef_mean']).to(device)
        self.cstd = torch.from_numpy(basis['coef_std']).to(device)
        self.dirs = torch.from_numpy(G.DIRS.astype(np.float32)).to(device)  # (N, 3)
        self.half = torch.tensor(D.PATCH, dtype=torch.float32, device=device) / 2
        self.w = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)

    def mask_loss(self, logits, target):
        """0.5 CE + 0.5 Dice as the code (DiceLoss: squared denominators, weighted sum / n_classes)."""
        ce = F.cross_entropy(logits, target, weight=self.w)
        p = torch.softmax(logits, 1)
        dice = 0.0
        for c in range(2):
            g = (target == c).float()
            pc = p[:, c]
            dice = dice + self.w[c] * (1 - (2 * (pc * g).sum() + 1e-5) / ((pc * pc).sum() + (g * g).sum() + 1e-5))
        return 0.5 * ce + 0.5 * dice / 2

    def contour(self, centers_n, coef):
        """Normalised centroids (B, 3, 3) and coefficients (B, 3, k) -> contour points (B, 3, N, 3) and centroids
        (B, 3, 3), patch voxels (= mm)."""
        c = (centers_n + 1) * self.half
        rho = G.R0 * ((coef * self.cstd + self.cmean) @ self.U.T)
        return c[:, :, None, :] + rho[..., None] * self.dirs, c

    @staticmethod
    def nearest_distance(pts, bnd):
        """Eq. 10: distance of every contour point to the nearest boundary point of its vertebra (B * 3, N)."""
        b, n = pts.shape[0] * pts.shape[1], pts.shape[2]
        p, q = pts.reshape(b, n, 3), bnd.reshape(b, -1, 3)
        with torch.no_grad():
            idx = torch.stack([torch.cdist(p[i], q[i]).argmin(1) for i in range(b)])
        near = torch.gather(q, 1, idx[..., None].expand(-1, -1, 3))
        return torch.sqrt(((p - near) ** 2).sum(-1) + 1e-8)

    def __call__(self, out, batch, contour_weight):
        logits, centers, coef = out
        centers = centers.float().transpose(1, 2)                          # (B, vertebra, axis)
        coef = coef.float().transpose(1, 2)                                # (B, vertebra, k)
        l_mask = self.mask_loss(logits.float(), batch['mask'])
        l_center = F.mse_loss(centers, batch['centers'] / self.half - 1)
        pts, c = self.contour(centers, coef)
        l_contour = self.nearest_distance(pts, batch['bnd']).mean()
        # weight 0 before CONTOUR_FROM keeps the coefficient decoder in the graph (DDP needs a gradient for every
        # parameter); its gradients are then 0
        total = l_mask + l_center + contour_weight * l_contour
        stats = torch.stack([l_mask.detach(), l_center.detach(), l_contour.detach(),
                             (c.detach() - batch['centers']).norm(dim=-1).mean()])
        return total, stats


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def loader(ds, indices, batch, workers, train):
    return torch.utils.data.DataLoader(torch.utils.data.Subset(ds, indices), batch_size=batch, shuffle=False,
                                       num_workers=workers, pin_memory=True, drop_last=train,
                                       persistent_workers=False, prefetch_factor=4 if workers else None)


def validate(model, ds, losses, args, rank, world, device, workers):
    """Every world-th val item on each rank; sums all-reduced -> metrics."""
    import torch.distributed as dist
    model.eval()
    per = max(1, args.batch // world)
    idx = list(range(rank, len(ds), world))
    if args.val_batches:
        idx = idx[:args.val_batches * per]
    s = torch.zeros(7, dtype=torch.float64, device=device)     # n, mask loss, centre mm, contour mm, inter, p, g
    with torch.no_grad():
        for batch in loader(ds, idx, per, workers, False):
            batch = to_device(batch, device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                out = model(batch['x'])
            _, st = losses(out, batch, 0.0)
            n = batch['x'].shape[0]
            pred = out[0].argmax(1) == 1
            gt = batch['mask'] == 1
            s += torch.stack([t.double() for t in (torch.tensor(float(n), device=device), st[0] * n, st[3] * n,
                                                   st[2] * n, (pred & gt).sum(), pred.sum(), gt.sum())])
    if world > 1:
        dist.all_reduce(s)
    model.train()
    n = max(1.0, s[0].item())
    return dict(val_mask_loss=s[1].item() / n, val_center_mm=s[2].item() / n, val_contour_mm=s[3].item() / n,
                val_dice=2 * s[4].item() / max(1.0, (s[5] + s[6]).item()), val_patches=int(s[0].item()))


def save(state, path):
    tmp = path + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)


def log(out, text):
    print(text, flush=True)
    with open(os.path.join(out, 'log.txt'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {text}\n')


def worker(rank, world, args, paths, deadline_end):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    if world > 1:
        single_threaded_torch()
        init_ddp(rank, world)
    device = torch.device(args.device if args.device == 'cpu' else f'cuda:{rank}' if world > 1 else args.device)
    torch.backends.cudnn.benchmark = True
    out = run_dir(paths)
    basis = D.load_basis(paths)
    k = int(basis['k'])
    train_ds = D.TripletPatches(paths, C.scans('train'), basis, train=True)
    val_ds = D.TripletPatches(paths, C.scans('val'), basis, train=False)
    model = SLoRD(4, k).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    except (AttributeError, TypeError):         # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda')
    start, best, history = 0, float('inf'), []
    latest = os.path.join(out, 'checkpoint_latest.pth')
    if rank == 0:
        for name in ('checkpoint_best.pth', 'checkpoint_final.pth'):     # saved by an earlier job
            C.copy_weights(os.path.join(out, name), C.weights_dir(paths, 'slord'))
    if os.path.exists(latest):
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        start, best, history = ck['epoch'], ck['best'], ck['history']
    net = DDP(model, device_ids=[rank]) if world > 1 else model
    losses = Losses(basis, device)
    workers = args.workers if args.workers is not None else max(2, C.n_cpus() // world - 1)
    per = args.batch // world
    accum = args.accum or (2 if device.type == 'cuda' and per >= 8 and
                           torch.cuda.get_device_properties(device).total_memory < 28 * 2 ** 30 else 1)
    if per % accum:
        raise ValueError(f'batch per GPU {per} is not divisible by --accum {accum}')
    micro = per // accum
    if rank == 0:
        log(out, f'SLoRD: {n_params(model) / 1e6:.2f} M parameters, rank k = {k}, patch {D.PATCH}; train '
                 f'{len(train_ds)} patches / epoch ({len(train_ds.items)} triplets x {D.REPEATS}), val '
                 f'{len(val_ds)}; {world} GPU(s) x batch {per} ({accum} x {micro}), {workers} loader processes '
                 f'each; {"resumed at" if start else "starting at"} epoch {start}')
    for epoch in range(start, args.epochs):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        perm = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(1234 + epoch))
        n_iter = len(perm) // args.batch
        if args.iters:
            n_iter = min(n_iter, args.iters)
        idx = perm[:n_iter * args.batch].view(n_iter, args.batch)[:, rank * per:(rank + 1) * per].reshape(-1)
        cw = 1.0 if epoch >= args.contour_from else 0.0
        lr = learning_rate(epoch, args.epochs)
        acc = torch.zeros(5, dtype=torch.float64, device=device)
        for it, batch in enumerate(loader(train_ds, idx.tolist(), micro, workers, True)):
            step, first, final_micro = it // accum, it % accum == 0, it % accum == accum - 1
            if first:
                lr = learning_rate(epoch + step / max(1, n_iter), args.epochs)
                for g in opt.param_groups:
                    g['lr'] = lr
                opt.zero_grad(set_to_none=True)
            batch = to_device(batch, device)
            sync = contextlib.nullcontext() if (world == 1 or final_micro) else net.no_sync()
            with sync:
                with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                    o = net(batch['x'])
                loss, st = losses(o, batch, cw)
                scaler.scale(loss / accum).backward()
            if final_micro:
                scaler.step(opt)
                scaler.update()
            acc += torch.cat([loss.detach().view(1), st]).double()
        if world > 1:
            dist.all_reduce(acc)
        acc = (acc / max(1, n_iter * accum * world)).tolist()
        row = dict(epoch=epoch, lr=lr, loss=acc[0], mask_loss=acc[1], center_loss=acc[2], contour_mm=acc[3],
                   center_mm=acc[4], contour_in_loss=bool(cw), time_s=round(time.time() - t0, 1))
        last = epoch == args.epochs - 1
        if (epoch + 1) % args.val_every == 0 or last:
            row.update(validate(model, val_ds, losses, args, rank, world, device, workers))
        history.append(row)
        if rank == 0:
            is_best = row.get('val_contour_mm', float('inf')) < best
            if is_best:
                best = row['val_contour_mm']
            state = dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                         epoch=epoch + 1, best=best, history=history, k=k, patch=D.PATCH)
            save(state, latest)
            if is_best:
                save(dict(model=model.state_dict(), epoch=epoch + 1, k=k, patch=D.PATCH, val=row),
                     os.path.join(out, 'checkpoint_best.pth'))
                C.copy_weights(os.path.join(out, 'checkpoint_best.pth'), C.weights_dir(paths, 'slord'))
            if last:
                save(dict(model=model.state_dict(), epoch=epoch + 1, k=k, patch=D.PATCH, val=row),
                     os.path.join(out, 'checkpoint_final.pth'))
                C.copy_weights(os.path.join(out, 'checkpoint_final.pth'), C.weights_dir(paths, 'slord'))
            with open(os.path.join(out, 'history.json'), 'w') as f:
                json.dump(history, f, indent=1)
            log(out, ' '.join(f'{a}={b:.4g}' if isinstance(b, float) else f'{a}={b}' for a, b in row.items())
                + (' (best)' if is_best else ''))
        epoch_s = time.time() - t0
        stop = torch.tensor([1.0 if (not last and time.time() + 1.3 * epoch_s + SAFETY_S > deadline_end) else 0.0],
                            device=device)
        if world > 1:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item() > 0:
            if rank == 0:
                log(out, f'job time used up after epoch {epoch}: the next job resumes at epoch {epoch + 1}')
            break
    final = os.path.join(out, 'checkpoint_final.pth')
    if rank == 0 and start >= args.epochs and not os.path.exists(final):     # a job that died after the last epoch
        save(dict(model=model.state_dict(), epoch=start, k=k, patch=D.PATCH, val=history[-1] if history else {}),
             final)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def main(argv=None):
    args = parse_args(argv)
    if args.device != 'cpu':
        single_threaded_torch()
    C.check_split()
    paths = C.paths_of(args)
    deadline = C.Deadline(args.hours)
    out = run_dir(paths)
    final = os.path.join(out, 'checkpoint_final.pth')
    if os.path.exists(final):
        print(f'SLoRD: finished ({final})', flush=True)
        return 0
    missing = [s for s in C.scans('train') + C.scans('val') if not D.scan_done(paths, s)]
    if missing or not os.path.exists(os.path.join(D.prep_dir(paths), 'basis.npz')):
        print(f'SLoRD data not prepared ({len(missing)} scans missing or no basis): run prepare.sh first', flush=True)
        return C.EXIT_STOP
    os.makedirs(out, exist_ok=True)
    world = 1 if args.device == 'cpu' else (args.gpus or max(1, torch.cuda.device_count()))
    # The recipe is 2 GPUs x batch 8. Some cluster nodes expose every GPU, and SLURM has also
    # allocated 4 GPUs to a 2-GPU request; keep the published split.
    if world > 2:
        print(f'{world} visible GPUs: using 2 for DDP (batch {args.batch})', flush=True)
        world = 2
    if args.batch % world:
        print(f'--batch {args.batch} is not divisible by {world} GPUs', flush=True)
        return C.EXIT_STOP
    start_watchdog(os.path.join(out, 'log.txt'), args.watchdog_min)
    end = deadline.end if deadline.end != float('inf') else 1e18
    if world > 1:
        import torch.multiprocessing as mp
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ.setdefault('MASTER_PORT', str(free_port()))
        try:
            mp.spawn(worker, args=(world, args, paths, end), nprocs=world, join=True)
        except Exception as e:
            if ddp_worker_died(e):
                print(f'SLoRD: DDP worker aborted ({e}): exit {C.EXIT_RESUBMIT}', flush=True)
                return C.EXIT_RESUBMIT
            raise
    else:
        worker(0, 1, args, paths, end)
    if os.path.exists(final):
        print('SLoRD: training finished', flush=True)
        return 0
    print(f'SLoRD: not finished in this job (checkpoint_latest saved): exit {C.EXIT_RESUBMIT}', flush=True)
    return C.EXIT_RESUBMIT


if __name__ == '__main__':
    sys.exit(main())
