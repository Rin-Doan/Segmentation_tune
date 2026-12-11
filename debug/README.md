# Step-by-step chain inference (experiment 1, run `sequential`)

`debug_inference.py` reruns the inference of `training/experiment1/combine/combine.py` for one study with a trace and
draws every step. The trace repeats `combine.follow` line by line. Each run checks it against `combine.predict` (all 8
versions of 15206: 100 % of voxels equal) and against the saved 0.7 mm evaluation predictions (≥ 99.996 %).

```bash
cd Code/segmentation/debug
systemd-run --user --scope -p MemoryMax=64G -p MemorySwapMax=0 uv run debug_inference.py                 # 15206, all versions
systemd-run --user --scope -p MemoryMax=64G -p MemorySwapMax=0 uv run debug_inference.py --study <id> --cuts 0 2
```

All 8 versions take ~2 min on the GB10. Output goes to `<study>/cut<j>/` (cut 0 = full scan; cut j = the scan starts
halfway between vertebra j and j+1, as in the evaluation):

| file | content |
|---|---|
| `0_start.png` | step 0: TotalSegmentator labels, start candidates (piece centroids, most superior first), start C_1 |
| `step_<k>.png` | chain step k, sagittal (top row) and coronal (bottom row) through the query |
| `overview.png` | whole scan: every input window, query path, chain vertebrae + the step table |
| `outputs.png` | GT vs zero_shot / chain / sequential at 1.5 mm, ordered Dice per vertebra |
| `steps.csv` | numbers of every step |

Panels of `step_<k>.png`:
1. **input window**: the 128³ window at the query C_k (dashed = where it would be without the clamp at the volume
   border; the title gives the query's offset from the window centre), previous mask M_(k-1), GT outlines.
2. **guides**: cosine similarity of the frozen encoder features to those at C_k (a guide of the decoder's last stage).
3. **mask**: P(vertebra k), M_k = P ≥ 0.5 (orange) and its centroid, the best GT vertebra (green); the title gives where
   M_k lies (GT labels) and how much of the GT vertebra it covers.
4. **position head**: next-centroid heatmap (max projection), its soft-argmax C_(k+1)^pred (yellow X), GT centroid of
   the next vertebra (green +); spread = sd of the heatmap.
5. **provisional pass** at C_(k+1)^pred: provisional mask (magenta) and its centroid, next query
   C_(k+1) = ½ centroid + ½ C_(k+1)^pred (cyan star).

Coordinates are 1.5 mm voxels of the volume the chain sees (TotalSegmentator orientation, axis 0 inferior → superior,
scans with a side < 128 padded with air as in `predict`).

## Study 1.2.826.0.1.3680043.15206 (val, C1–T3, 156 × 104 × 104 at 1.5 mm)

| version | zero-shot | chain | what the steps show |
|---|---|---|---|
| full scan | 0.927 | 0.894 | steps 1–8 good; T2/T3 cut short at the bottom (window clamp, no air below) |
| cut 1 | 0.926 | 0.918 | good to the end, T3 Dice 0.935 |
| cut 2 | 0.917 | 0.834 | starts on the C2 sliver, masks straddle two vertebrae for 3 steps |
| cuts 3–7 | 0.904–0.933 | 0.896–0.932 | good; chain better at cut 6 (0.923 vs 0.904) |

(ordered Dice at 1.5 mm vs the 1.5 mm GT; the 0.7 mm evaluation numbers are in `eval/per_study.csv`)

- **Full scan, steps 1–8:** every mask lies 89–95 % on the right vertebra, Dice 0.90–0.93, and covers 86–92 % of it.
  Next-centroid error is ≤ 1.4 mm with a sharp heatmap (spread ~5 mm).
- **Full scan, bottom (steps 9–10):** the volume has no air below. From step 5 on, the window is pushed up against the
  volume bottom, and the query ends up 47 (T2) and 55 (T3) voxels below the window centre. The masks cover only 79 % of
  T2 and 64 % of T3 (Dice 0.857, 0.749), and the heatmap widens (spread 10, 22 mm). The same T3 in the cut scans is
  padded with air below and gets Dice 0.93 (93 % covered).
- **Full scan, end of chain:** step 11 adds a 522-voxel piece at the bottom border (39 % background, 61 % leftovers of
  T2/T3). Its heatmap is flat (spread 100 mm), so the soft-argmax falls near the window centre, at C5. Step 12 then
  segments bone that is already taken, and the chain stops.
- **Cut 2 (top = sliver of C2, optional):** TotalSegmentator's top piece is the sliver, so the chain starts there.
  M_1 = C3 84 % + C2 sliver 14 %, M_2 = C4 78 % + C3 16 %, M_3 = C5 65 % + C4 32 %. The chain runs about half a vertebra
  too high. At step 3 the position heatmap has two peaks and the soft-argmax lands between them (8.1 mm off). The
  provisional pass pulls it back to 4.5 mm, and from step 4 the chain is aligned again (Dice 0.88, then 0.91–0.93).
- **Cut scans, end of chain:** the last chain step is always a 640–930-voxel piece at the lower scan border that lies
  99–100 % on voxels with no GT label (the GT stops at T3, which the scan cuts). It comes after the last GT vertebra, so
  ordered Dice is unaffected.
