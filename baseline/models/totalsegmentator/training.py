"""Train TotalSegmentator, fine-tuned on the official VerSe split (train 141 / val 120 scans of ../split.csv) with nnU-Net v2; see README.md.

Needs ../prepare_nnunet.py first (dataset + plans + preprocessing). Resumes from checkpoint_latest.pth by itself; exit
75 = this job's time (--hours) ran out after saving: training.sh then queues the next job. Exit 0 = finished.
  uv run training.py -c                  # cluster paths (default); 2 GPUs -> DDP
  uv run training.py -s                  # DGX Spark paths
  uv run training.py -s --epochs 1 --iters 5 --hours 0.5     # smoke test (do not keep its results)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.nnunet_train import run  # noqa: E402

if __name__ == '__main__':
    run('totalsegmentator_ft')
