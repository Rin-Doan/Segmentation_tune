"""Zero-shot TotalSegmentator (no training): its vertebrae model (Dataset292: 1.5 mm, no mirroring, tile step 0.5,
as TotalSegmentator runs it) on VerSe test (113 scans) and RSNA2022 (87 studies) -> level maps (S1 = 26 and
sacrum = 27 kept, as training_original's TS rows) -> scores (../evaluation/results/totalsegmentator_zs/final/<set>/).
Resumes by itself; exit 75 = time budget used up (zero_shot.sh queues the next job).
  uv run zero_shot.py -c
  uv run zero_shot.py -s --sets rsna --limit 3
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import config as C            # noqa: E402
from common import nnunet_predict as P    # noqa: E402

NAME, TITLE = 'totalsegmentator_zs', 'TotalSegmentator, zero-shot'


def main():
    args = P.parse_test_args(TITLE, checkpoints=None)
    C.check_split()
    paths = C.paths_of(args)
    deadline = C.Deadline(args.hours)
    if not os.path.exists(os.path.join(paths['ts'], 'fold_0', 'checkpoint_final.pth')):
        print(f'TotalSegmentator weights missing in {paths["ts"]}', flush=True)
        return C.EXIT_STOP
    C.copy_weights(os.path.join(paths['ts'], 'fold_0', 'checkpoint_final.pth'), C.weights_dir(paths, NAME))
    model = P.load_totalsegmentator(paths, args.device)
    print(f'{TITLE}: {model.info()}', flush=True)
    return P.run_sets(NAME, TITLE, model, args, paths, deadline, 'final')


if __name__ == '__main__':
    sys.exit(main())
