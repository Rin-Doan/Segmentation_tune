# Stage 2, levels of the pipeline (CT -> stage 1 vertebrae -> level model): RSNA2022 (external test set)

87 of 87 studies, 829 ground-truth vertebrae. Level model: run level_no_sacrum_official, checkpoint best (epoch 15), decoder: skip only at a gap (SKIP_GAP 1.3); landmarks run. Stage 1: Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder_official checkpoint best, epoch 100) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour_official checkpoint best (epoch 60). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

A ground-truth vertebra is right when the vertebra holding >= 50% of it gets its level (missed = wrong); a scan is right when all its vertebrae are. Reference rows on the same 87 scans.

| | vertebrae right | scans all right | transitional scans right | normal scans right | vertebrae missed |
|---|---|---|---|---|---|
| **pipeline: stage 1 + level model (CT only)** | 781/829 (94.2 %) | 53/87 (60.9 %) | - | 53/87 (60.9 %) | 5/829 (0.6 %) |
| level model on the ground-truth vertebrae (test.py gt) | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 87/87 (100.0 %) | 0/829 (0.0 %) |
| TotalSegmentator (stage 1's TS decoder) | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 87/87 (100.0 %) | 0/829 (0.0 %) |

## By region (vertebrae right)

| | pipeline: stage 1 + level model (CT only) | level model on the ground-truth vertebrae (test.py gt) | TotalSegmentator (stage 1's TS decoder) |
|---|---|---|---|
| C | 590/609 (96.9 %) | 609/609 (100.0 %) | 609/609 (100.0 %) |
| T | 191/220 (86.8 %) | 220/220 (100.0 %) | 220/220 (100.0 %) |

## Most frequent pipeline errors (true -> predicted)

- T3 -> T2: 10
- T2 -> T1: 8
- C4 -> C3: 4
- C7 -> T1: 4
- T3 -> missed: 3
- T1 -> T2: 3
- C4 -> C5: 3
- C5 -> C6: 3
- C3 -> C4: 2
- T2 -> T3: 2
- C6 -> C7: 2
- T4 -> T3: 1
- C4 -> missed: 1
- T3 -> T4: 1
- T1 -> missed: 1

## Scans the pipeline gets wrong

GT = the ground-truth levels top to bottom; pipeline = the level each of them got. "level model on GT right" = the level model names this scan right on the ground-truth vertebrae (so the pipeline error comes from stage 1's vertebrae).

| scan | anatomy | vertebrae right | level model on GT right | GT | pipeline |
|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.11827 | normal | 10/11 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T3 |
| 1.2.826.0.1.3680043.1363 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.1480 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.1542 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.1573 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.16092 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 missed C5 C6 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.18968 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C4 C4 C5 C6 C7 T1 T2 |
| 1.2.826.0.1.3680043.20120 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.20928 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.21321 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 missed |
| 1.2.826.0.1.3680043.23904 | normal | 5/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C3 C5 C6 T1 T2 T3 T4 |
| 1.2.826.0.1.3680043.24617 | normal | 9/11 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 | C1 C2 C3 C5 C6 C6 C7 T1 T2 T3 T4 |
| 1.2.826.0.1.3680043.25704 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.25833 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.26110 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C3 C5 C6 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.26498 | normal | 6/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C4 C5 C6 C7 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.26990 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.27292 | normal | 8/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T2 T3 T3 |
| 1.2.826.0.1.3680043.27752 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C3 C5 C6 C7 T1 T2 T3 |
| 1.2.826.0.1.3680043.28327 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.30640 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.3168 | normal | 7/8 | yes | C1 C2 C3 C4 C5 C6 C7 T1 | C1 C2 C3 C4 C5 C6 T1 T1 |
| 1.2.826.0.1.3680043.32071 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 missed |
| 1.2.826.0.1.3680043.32658 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.3376 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 T1 T1 T2 T3 |
| 1.2.826.0.1.3680043.3882 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.3992 | normal | 7/8 | yes | C1 C2 C3 C4 C5 C6 C7 T1 | C1 C2 C3 C4 C5 C6 C7 missed |
| 1.2.826.0.1.3680043.5002 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.5783 | normal | 8/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C3 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.6078 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 missed |
| 1.2.826.0.1.3680043.6376 | normal | 9/10 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T2 |
| 1.2.826.0.1.3680043.780 | normal | 3/8 | yes | C1 C2 C3 C4 C5 C6 C7 T1 | C1 C2 C3 C5 C6 C7 T1 T2 |
| 1.2.826.0.1.3680043.8024 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |
| 1.2.826.0.1.3680043.9926 | normal | 8/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 C7 T1 T1 |

## Time per study (seconds), stage 2

| step | studies timed | mean | sd | median | p90 | max |
|---|---|---|---|---|---|---|
| landmarks: CT to 1.5 mm (CPU) | 87 | 0.7 | 0.4 | 0.5 | 1.1 | 2.8 |
| landmarks: ribs + muscles models (+ their 1.5 mm maps) | 87 | 0.7 | 0.7 | 0.4 | 1.4 | 4.6 |
| vertebrae -> level cache (CPU) | 87 | 0.9 | 0.4 | 0.7 | 1.5 | 2.8 |
| level model | 87 | 0.1 | 0.0 | 0.1 | 0.1 | 0.1 |
| **total stage 2** | 87 | 2.3 | 1.5 | 1.7 | 4.1 | 10.2 |

Steps reused from disk in a rerun are not timed again (landmarks: the times of the run that made them; level cache: left out). Not in the total: writing the level map (0.1 s per study).
