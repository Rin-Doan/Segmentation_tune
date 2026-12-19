"""SLoRD data preparation (run once before training.sh; resumable, exit 75 = not finished in --hours, prepare.sh then
queues the next job):
  1. every train (141) + val (120) scan of split.csv -> 1 mm grid around its ground truth (CT int16, labels uint8)
     + per vertebra: centre of mass, extents, spherical centroid (Eq. 6), contour descriptor rho (72 x 37 angles),
     4000 outer boundary points (slord/data.py, slord/geometry.py)
  2. the low-rank basis (Eq. 3-5) from the TRAIN vertebrae only: SVD of [rho_1 .. rho_L] / R0, rank k (default 200,
     the code's), coefficient mean / std, mean extents (the prompts' m_bar, Eq. 8); its reconstruction error on the
     val vertebrae goes to basis.json.
Output: <out>/slord/prepared/ (cluster, rough: 3-6 GB).
  uv run prepare.py -c
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import config as C            # noqa: E402
from common import nnunet_setup as S      # noqa: E402  (the RAM-budgeted worker pool)
from slord import data as D               # noqa: E402
from slord import geometry as G           # noqa: E402

K_DEFAULT = 200


def fit_basis(paths, k):
    train, val = C.scans('train'), C.scans('val')
    rho = {s: D.load_geom(paths, s)['rho'] for s in train + val}
    ext = np.concatenate([D.load_geom(paths, s)['ext'] for s in train])
    rt = np.concatenate([rho[s] for s in train])
    rv = np.concatenate([rho[s] for s in val])
    if k > len(rt):
        raise ValueError(f'rank {k} > {len(rt)} train vertebrae')
    b = G.fit_basis(rt, k)
    b['mean_ext'] = ext.mean(0).astype(np.float32)
    b['k'] = np.array(k)

    def err(r):
        c = ((r / G.R0) @ b['U'] - b['coef_mean']) / b['coef_std']
        return float(np.abs(G.rho_from_coef(c, b) - r).mean())

    energy = float((b['S'][:k] ** 2).sum() / (b['S'] ** 2).sum())
    info = dict(k=k, train_vertebrae=len(rt), val_vertebrae=len(rv), energy_kept=round(energy, 6),
                rho_abs_error_mm_train=round(err(rt), 3), rho_abs_error_mm_val=round(err(rv), 3),
                mean_extents_mm=[round(float(v), 1) for v in b['mean_ext']],
                time=time.strftime('%Y-%m-%d %H:%M:%S'))
    out = os.path.join(D.prep_dir(paths), 'basis.npz')
    np.savez(out[:-4] + '.tmp.npz', **b)
    os.replace(out[:-4] + '.tmp.npz', out)
    with open(os.path.join(D.prep_dir(paths), 'basis.json'), 'w') as f:
        json.dump(info, f, indent=2)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    C.add_location_args(p)
    C.add_time_args(p, 23.0)
    p.add_argument('--workers', type=int, default=None, help='processes (default: CPUs of the job, at most 8)')
    p.add_argument('--k', type=int, default=K_DEFAULT, help=f'rank of the basis (default {K_DEFAULT})')
    p.add_argument('--refit', action='store_true', help='fit the basis again (e.g. another --k)')
    args = p.parse_args(argv)
    C.check_split()
    paths = C.paths_of(args)
    deadline = C.Deadline(args.hours)
    workers = args.workers or max(1, min(8, C.n_cpus()))
    scans = C.scans('train') + C.scans('val')
    todo = [s for s in scans if not D.scan_done(paths, s)]
    print(f'SLoRD prepare -> {D.prep_dir(paths)}: {len(scans) - len(todo)} of {len(scans)} scans done, '
          f'{len(todo)} to do ({workers} processes)', flush=True)
    if todo:
        sizes = [6 * S.n_voxels(C.find_volume(paths['verse']['image'], s)) * 4 for s in todo]
        _, complete = S.run_budgeted(D.prepare_scan, [(s, paths) for s in todo], sizes, workers, S.ram_budget(),
                                     deadline, need_s=600)
        if not complete:
            print(f'not finished in this job: exit {C.EXIT_RESUBMIT}', flush=True)
            return C.EXIT_RESUBMIT
    basis = os.path.join(D.prep_dir(paths), 'basis.npz')
    if args.refit or not os.path.exists(basis):
        info = fit_basis(paths, args.k)
        print(f'basis: {json.dumps(info)}', flush=True)
    print('SLoRD data ready', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
