# Stage 2, levels of the pipeline (CT -> stage 1 vertebrae -> level model): RSNA2022 (external test set)

87 of 87 studies, 829 ground-truth vertebrae. Level model: run level_no_sacrum, checkpoint best (epoch 45), decoder: skip only at a gap (SKIP_GAP 1.3); landmarks run. Stage 1: Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder checkpoint best, epoch 30) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour checkpoint best (epoch 100). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

A ground-truth vertebra is right when the vertebra holding >= 50% of it gets its level (missed = wrong); a scan is right when all its vertebrae are. Reference rows on the same 87 scans.

| | vertebrae right | scans all right | transitional scans right | normal scans right | vertebrae missed |
|---|---|---|---|---|---|
| **pipeline: stage 1 + level model (CT only)** | 781/829 (94.2 %) | 51/87 (58.6 %) | - | 51/87 (58.6 %) | 4/829 (0.5 %) |
| level model on the ground-truth vertebrae (test.py gt) | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 87/87 (100.0 %) | 0/829 (0.0 %) |
| level model on the first stage 1 design (test.py stage1, 2026-12-15) | 776/829 (93.6 %) | 50/87 (57.5 %) | - | 50/87 (57.5 %) | 5/829 (0.6 %) |
| TotalSegmentator (stage 1's TS decoder) | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 87/87 (100.0 %) | 0/829 (0.0 %) |

## By region (vertebrae right)

| | pipeline: stage 1 + level model (CT only) | level model on the ground-truth vertebrae (test.py gt) | level model on the first stage 1 design (test.py stage1, 2026-12-15) | TotalSegmentator (stage 1's TS decoder) |
|---|---|---|---|---|
| C | 595/609 (97.7 %) | 609/609 (100.0 %) | 591/609 (97.0 %) | 609/609 (100.0 %) |
| T | 186/220 (84.5 %) | 220/220 (100.0 %) | 185/220 (84.1 %) | 220/220 (100.0 %) |

## Most frequent pipeline errors (true -> predicted)

- T3 -> T2: 11
- T2 -> T1: 9
- T1 -> T2: 4
- C3 -> C4: 3
- C6 -> C7: 3
- T1 -> C7: 2
- C4 -> C5: 2
- C5 -> C6: 2
- C7 -> T1: 1
- T2 -> T3: 1
- T3 -> T4: 1
- C7 -> T2: 1
- T1 -> T3: 1
- T2 -> T4: 1
- T3 -> T5: 1

## Scans the pipeline gets wrong

GT = the ground-truth levels top to bottom; pipeline = the level each of them got. "level model on GT right" = the level model names this scan right on the ground-truth vertebrae (so the pipeline error comes from stage 1's vertebrae).

| scan | anatomy | vertebrae right | level model on GT right | GT | pipeline |
|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.11988 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.12292 | normal | 7/8 | yes | C1 C2 C3 C4 C5 C6 C7 T1 | C1 C2 C3 C4 C5 C6 C7 C7 |
| 1.2.826.0.1.3680043.1480 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.15206 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.1542 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.16092 | normal | 6/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 T1 T2 T3 T4 |
| 1.2.826.0.1.3680043.19333 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.20120 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.20647 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.20928 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.21321 | normal | 7/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C4 C5 C6 C6 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.2243 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C7 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.23904 | normal | 6/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 T2 T3 T4 T5 |
| 1.2.826.0.1.3680043.24140 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 missed C6 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.24617 | normal | 10/11 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 | C1 C2 C3 C3 C5 C6 C7 T1 T2 T3 T4 |
| 1.2.826.0.1.3680043.24891 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T2 T2 T3 |
| 1.2.826.0.1.3680043.25704 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T2 T2 |
| 1.2.826.0.1.3680043.26979 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.26990 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C4 C4 C5 C6 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.27016 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T2 T2 |
| 1.2.826.0.1.3680043.27292 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.28327 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.30067 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.30640 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.3168 | normal | 7/8 | yes | C1 C2 C3 C4 C5 C6 C7 T1 | C1 C2 C3 C4 C5 C6 C7 missed |
| 1.2.826.0.1.3680043.32370 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.32436 | normal | 10/11 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 missed |
| 1.2.826.0.1.3680043.32658 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.3376 | normal | 6/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C4 C5 C6 C7 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.3882 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.5002 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.5783 | normal | 8/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C7 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.6078 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 missed |
| 1.2.826.0.1.3680043.6125 | normal | 7/8 | yes | C1 C2 C3 C4 C5 C6 C7 T1 | C1 C2 C3 C4 C5 C6 C7 C7 |
| 1.2.826.0.1.3680043.6376 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.9926 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |

## Time per study (seconds), stage 2

| step | studies timed | mean | sd | median | p90 | max |
|---|---|---|---|---|---|---|
| landmarks: CT to 1.5 mm (CPU) | 87 | 0.7 | 0.4 | 0.6 | 1.1 | 2.8 |
| landmarks: ribs + muscles models (+ their 1.5 mm maps) | 87 | 0.7 | 0.7 | 0.4 | 1.5 | 4.6 |
| vertebrae -> level cache (CPU) | 87 | 0.8 | 0.4 | 0.7 | 1.4 | 2.4 |
| level model | 87 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |
| **total stage 2** | 87 | 2.2 | 1.5 | 1.6 | 4.1 | 9.8 |

Steps reused from disk in a rerun are not timed again (landmarks: the times of the run that made them; level cache: left out). Not in the total: writing the level map (0.1 s per study).
