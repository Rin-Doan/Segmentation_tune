# Stage 2, levels of the pipeline (CT -> stage 1 vertebrae -> level model): VerSe test

67 of 67 studies, 905 ground-truth vertebrae. Level model: run level_exp2_split, checkpoint best (epoch 45), decoder: skip only at a gap (SKIP_GAP 1.3); landmarks run. Stage 1: Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder checkpoint best, epoch 30) -> TS C1 / C2 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour checkpoint best (epoch 100). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

A ground-truth vertebra is right when the vertebra holding >= 50% of it gets its level (missed = wrong); a scan is right when all its vertebrae are. Reference rows on the same 67 scans.

| | vertebrae right | scans all right | transitional scans right | normal scans right | vertebrae missed |
|---|---|---|---|---|---|
| **pipeline: stage 1 + level model (CT only)** | 810/905 (89.5 %) | 50/67 (74.6 %) | 22/26 (84.6 %) | 28/41 (68.3 %) | 7/905 (0.8 %) |
| level model on the ground-truth vertebrae (test.py gt) | 833/905 (92.0 %) | 57/67 (85.1 %) | 23/26 (88.5 %) | 34/41 (82.9 %) | 0/905 (0.0 %) |
| level model on the first stage 1 design (test.py stage1, 2026-12-15) | 813/905 (89.8 %) | 49/67 (73.1 %) | 20/26 (76.9 %) | 29/41 (70.7 %) | 6/905 (0.7 %) |
| TotalSegmentator (stage 1's TS decoder) | 665/905 (73.5 %) | 2/67 (3.0 %) | 0/26 (0.0 %) | 2/41 (4.9 %) | 5/905 (0.6 %) |

## By anatomy (scans all right)

| | pipeline: stage 1 + level model (CT only) | level model on the ground-truth vertebrae (test.py gt) | level model on the first stage 1 design (test.py stage1, 2026-12-15) | TotalSegmentator (stage 1's TS decoder) |
|---|---|---|---|---|
| normal | 28/41 (68.3 %) | 34/41 (82.9 %) | 29/41 (70.7 %) | 2/41 (4.9 %) |
| L6 | 18/19 (94.7 %) | 19/19 (100.0 %) | 16/19 (84.2 %) | 0/19 (0.0 %) |
| T13 | 2/3 (66.7 %) | 2/3 (66.7 %) | 2/3 (66.7 %) | 0/3 (0.0 %) |
| 11T | 2/3 (66.7 %) | 2/3 (66.7 %) | 2/3 (66.7 %) | 0/3 (0.0 %) |
| L6+11T | 0/1 (0.0 %) | 0/1 (0.0 %) | 0/1 (0.0 %) | 0/1 (0.0 %) |

## By region (vertebrae right)

| | pipeline: stage 1 + level model (CT only) | level model on the ground-truth vertebrae (test.py gt) | level model on the first stage 1 design (test.py stage1, 2026-12-15) | TotalSegmentator (stage 1's TS decoder) |
|---|---|---|---|---|
| C | 103/109 (94.5 %) | 105/109 (96.3 %) | 104/109 (95.4 %) | 108/109 (99.1 %) |
| L | 263/305 (86.2 %) | 281/305 (92.1 %) | 265/305 (86.9 %) | 179/305 (58.7 %) |
| T | 444/491 (90.4 %) | 447/491 (91.0 %) | 444/491 (90.4 %) | 378/491 (77.0 %) |

## Most frequent pipeline errors (true -> predicted)

- L5 -> missed: 5
- L3 -> L4: 5
- L4 -> L5: 5
- L1 -> L2: 4
- L2 -> L3: 4
- L5 -> L6: 4
- T9 -> T8: 3
- T10 -> T9: 3
- T11 -> T10: 3
- T12 -> T11: 3
- L3 -> L2: 3
- L4 -> L3: 3
- L5 -> L4: 3
- T12 -> L1: 3
- T9 -> T10: 3

## Scans the pipeline gets wrong

GT = the ground-truth levels top to bottom; pipeline = the level each of them got. "level model on GT right" = the level model names this scan right on the ground-truth vertebrae (so the pipeline error comes from stage 1's vertebrae).

| scan | anatomy | vertebrae right | level model on GT right | GT | pipeline |
|---|---|---|---|---|---|
| sub-verse636 | 11T | 5/17 | no | C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 |
| sub-gl279_dir-ax | L6 | 3/17 | yes | T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 L6 | T2 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L2 L3 L4 L5 |
| sub-verse642_dir-sag | L6+11T | 5/20 | no | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 L6 | C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 missed |
| sub-verse582_dir-iso | T13 | 15/21 | no | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 T13 | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L2 L3 L4 L5 L6 L1 |
| sub-verse070 | normal | 8/9 | yes | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 T12 L1 L2 L3 L4 missed |
| sub-verse088 | normal | 0/9 | no | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T8 T9 T10 T11 T12 L1 L2 L3 L4 |
| sub-verse252 | normal | 12/17 | no | C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 | C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 |
| sub-verse417_split-verse278 | normal | 6/7 | yes | T11 T12 L1 L2 L3 L4 L5 | T11 T12 L1 L2 L3 L4 missed |
| sub-verse507_dir-ax | normal | 0/9 | no | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T10 T11 T12 L1 L2 L3 L4 L5 L6 |
| sub-verse531 | normal | 15/21 | no | C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 L6 |
| sub-verse564_dir-iso | normal | 8/9 | yes | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 T12 L1 L2 L3 L4 missed |
| sub-verse590_dir-iso | normal | 3/8 | yes | T10 T11 T12 L1 L2 L3 L4 L5 | T10 T11 T12 T13 L1 L2 L3 L4 |
| sub-verse615 | normal | 16/17 | yes | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 missed |
| sub-verse616_dir-iso | normal | 5/9 | no | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T8 T9 T10 T11 L1 L2 L3 L4 L5 |
| sub-verse635 | normal | 7/8 | no | T10 T11 T12 L1 L2 L3 L4 L5 | T10 T11 T12 L1 L2 L3 L4 missed |
| sub-verse644 | normal | 21/24 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L4 L5 L6 |
| sub-verse766_dir-ax | normal | 22/24 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C1 C2 C3 missed C6 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 |

## Time per study (seconds), stage 2

| step | studies timed | mean | sd | median | p90 | max |
|---|---|---|---|---|---|---|
| landmarks: CT to 1.5 mm (CPU) | 67 | 8.9 | 8.5 | 7.9 | 16.7 | 49.4 |
| landmarks: ribs + muscles models (+ their 1.5 mm maps) | 67 | 11.8 | 13.8 | 8.0 | 22.1 | 75.7 |
| level model | 67 | 0.1 | 0.1 | 0.1 | 0.1 | 0.7 |

Steps reused from disk in a rerun are not timed again (landmarks: the times of the run that made them; level cache: left out). Not in the total: writing the level map (1.5 s per study).
