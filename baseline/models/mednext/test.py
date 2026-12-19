"""MedNeXt L (kernel 3): level maps of VerSe test (113 scans) and RSNA2022 (87 studies), then their scores (common/evaluate.py ->
../evaluation/results/mednext_l_k3/<checkpoint>/<set>/). Resumes by itself (scans with a level map are skipped); exit 75 =
time budget used up (test.sh queues the next job).
  uv run test.py -c                          # checkpoint_final, both sets, mirroring TTA as trained
  uv run test.py -s --checkpoint best --sets verse_test --limit 3
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.nnunet_predict import test_main  # noqa: E402

if __name__ == '__main__':
    sys.exit(test_main('mednext_l_k3'))
