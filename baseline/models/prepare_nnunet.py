"""One-time data preparation of the nnU-Net baselines (nnU-Net ResEnc L, MedNeXt L k3, Swin UNETR, TotalSegmentator
fine-tune): run it before their training.sh. Steps (each skipped when done; resumable, exit 75 = not finished in this
job's --hours, prepare_nnunet.sh then queues the next job):
  1. raw dataset Dataset701_VerSeOfficial: the 141 train + 120 val scans (split.csv) with the RAS-aware affine
     (common/nnunet_setup.py), classes 0 .. 26 (26 = T13)
  2. splits_final.json (fold 0 = the official split), dataset fingerprint
  3. plans: nnUNetResEncUNetLPlans (0.7 mm), nnUNetPlans_1mm128 (MedNeXt / Swin UNETR), nnUNetPlans_TS
     (TotalSegmentator's, 1.5 mm)
  4. nnU-Net preprocessing of each plans' 3d_fullres (per case, skipping finished ones; RAM-budgeted pool)
Disk (cluster, rough): raw ~65 GB, preprocessed 0.7 mm ~70-140 GB, 1.0 mm ~25-50 GB, 1.5 mm ~8-15 GB.
  uv run prepare_nnunet.py -c                      # everything
  uv run prepare_nnunet.py -c --plans nnUNetPlans_TS
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import config as C           # noqa: E402
from common import nnunet_setup as S     # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    C.add_location_args(p)
    C.add_time_args(p, 23.0)
    p.add_argument('--plans', nargs='+', default=list(S.PLANS), choices=list(S.PLANS),
                   help='plans to preprocess (default: all three)')
    p.add_argument('--workers', type=int, default=None, help='processes (default: CPUs of the job, at most 8)')
    args = p.parse_args()
    C.check_split()
    paths = C.paths_of(args)
    deadline = C.Deadline(args.hours)
    workers = args.workers or max(1, min(8, C.n_cpus()))
    S.set_env(paths)
    print(f'nnU-Net folders under {S.root(paths)}; {workers} processes, RAM budget '
          f'{S.ram_budget() / 2 ** 30:.0f} GB', flush=True)
    if not S.build_raw(paths, workers, deadline):
        return C.EXIT_RESUBMIT
    S.write_split()
    S.fingerprint(max(1, min(workers, 4)))
    S.plan(paths['ts'])
    for plans in args.plans:
        if deadline.passed(1800) or not S.preprocess(plans, workers, deadline):
            print(f'{plans}: not finished in this job: exit {C.EXIT_RESUBMIT}', flush=True)
            return C.EXIT_RESUBMIT
        print(f'{plans}: ready', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
