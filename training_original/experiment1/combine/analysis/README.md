# Why run 'sequential' is worse than zero-shot TotalSegmentator (2026-12-11)

Run: Data/segmentation/experiment1/sequential (checkpoint_final), 18 val scans, 0.7 mm scoring as combine.evaluate.

## Findings

Full scans: ordered Dice 0.904 vs 0.923 (worse in 18/18). Numbering is perfect for both outputs (0 shifted), so the
whole gap is mask quality:

1. **Bottom edge of the scan (62 % of the gap).** At inference `vertebra_pass` clamps the window inside the
   scan. In training, `warp` fills everything outside the scan with AIR. A full scan has >= 128 slices at 1.5 mm in
   11/18 cases (0-9 air slices below in all 18), so the last vertebra touches the window's lower edge, which never
   happens in training. Its mask then stops early: share of GT bone found in the lowest 5 mm is 0.50 (zero-shot
   0.94), and 0.79 at 5-10 mm. Cut scans are < 128 slices (median 32 air slices below) and the same vertebra is
   95-97 % covered (debug_chain.py). Padding 64 AIR slices below at inference (probe2.py, no retraining): chain
   0.897 -> 0.913, sequential 0.904 -> 0.914.
2. **Surface placement everywhere (rest of the gap).** The sequential output misses about 10 % of GT voxels at the
   surface (<= 1.5 mm deep), against 5.6 % for zero-shot. Zero-shot over-segments: volume 1.02-1.04x, sequential
   0.94-0.97x. It also misses the interior of the low-density C1 lateral masses. The misses are confident (q < 0.1),
   so threshold 0.4 (+0.004-0.007) and soft upsampling (+0.004) do not close the gap. The gap is the same on 12
   training scans (-0.012) as on val (-0.010), so the decoder is underfit, not overfit; the training curve was still
   rising at epoch 100.
3. Separation of neighbouring vertebrae (the design goal) is no better and no worse: 0.69 vs 0.77 Dice points lost
   to the wrong vertebra.

Cut scans: ordered +0.003, matched -0.012 (shape worse in 100/126).
- Wins at cuts 6-7 (top C6/C7, C7/T1): 0.921 vs 0.864 and 0.867 vs 0.767. Zero-shot misnumbers the top there; the
  chain does not.
- Losses at cuts 1-2: the cut leaves a C1/C2 sliver; the chain starts on it and its first mask merges the sliver
  with part of the next vertebra (2-4x the sliver's volume).
- Losses at cut 4: in 3 scans the chain loses track at C6/C7, so one 'vertebra' is half C6 + half C7 and the
  numbering compresses (Dice 0.35-0.52).
- In both, the mask follows the query point across the disc instead of snapping to one whole vertebra.

Hybrid (TotalSegmentator bone mask + chain identity, + bottom padding): full +0.0004 (better 15/18), cut +0.0045 vs
zero-shot. These variants were chosen on the same 18 val scans, so confirm on other data before using them.

## Files

err_decomp.py -> err_rows.csv / vert_wide.csv (per-vertebra error types); bottom.py, bottom2.py, topedge.py (recall vs
distance to the scan edges); offset.py; probe.py (raw-q variants; mkdir raw/ first), probe2.py (bottom padding),
probe3.py (12 train scans); debug_chain.py (chain step log); fig_summary.png, fig_bottom.png, fig_typical.png.
Run the scripts from ../ with `uv run python analysis/<script>`; the GPU ones run under systemd-run MemoryMax=64G.
