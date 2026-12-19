# Stage 2, levels of the pipeline (CT -> stage 1 vertebrae -> level model): VerSe test

67 of 67 studies, 905 ground-truth vertebrae. Level model: run level_no_sacrum, checkpoint best (epoch 45), decoder: skip only at a gap (SKIP_GAP 1.3); landmarks run. Stage 1: Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder checkpoint best, epoch 30) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour checkpoint best (epoch 100). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

A ground-truth vertebra is right when the vertebra holding >= 50% of it gets its level (missed = wrong); a scan is right when all its vertebrae are. Reference rows on the same 67 scans.

| | vertebrae right | scans all right | transitional scans right | normal scans right | vertebrae missed |
|---|---|---|---|---|---|
| **pipeline: stage 1 + level model (CT only)** | 802/905 (88.6 %) | 47/67 (70.1 %) | 22/26 (84.6 %) | 25/41 (61.0 %) | 7/905 (0.8 %) |
| level model on the ground-truth vertebrae (test.py gt) | 832/905 (91.9 %) | 55/67 (82.1 %) | 22/26 (84.6 %) | 33/41 (80.5 %) | 0/905 (0.0 %) |
| level model on the first stage 1 design (test.py stage1, 2026-12-15) | 803/905 (88.7 %) | 46/67 (68.7 %) | 20/26 (76.9 %) | 26/41 (63.4 %) | 6/905 (0.7 %) |
| TotalSegmentator (stage 1's TS decoder) | 665/905 (73.5 %) | 2/67 (3.0 %) | 0/26 (0.0 %) | 2/41 (4.9 %) | 5/905 (0.6 %) |

## By anatomy (scans all right)

| | pipeline: stage 1 + level model (CT only) | level model on the ground-truth vertebrae (test.py gt) | level model on the first stage 1 design (test.py stage1, 2026-12-15) | TotalSegmentator (stage 1's TS decoder) |
|---|---|---|---|---|
| normal | 25/41 (61.0 %) | 33/41 (80.5 %) | 26/41 (63.4 %) | 2/41 (4.9 %) |
| L6 | 17/19 (89.5 %) | 17/19 (89.5 %) | 15/19 (78.9 %) | 0/19 (0.0 %) |
| T13 | 2/3 (66.7 %) | 2/3 (66.7 %) | 2/3 (66.7 %) | 0/3 (0.0 %) |
| 11T | 3/3 (100.0 %) | 3/3 (100.0 %) | 3/3 (100.0 %) | 0/3 (0.0 %) |
| L6+11T | 0/1 (0.0 %) | 0/1 (0.0 %) | 0/1 (0.0 %) | 0/1 (0.0 %) |

## By region (vertebrae right)

| | pipeline: stage 1 + level model (CT only) | level model on the ground-truth vertebrae (test.py gt) | level model on the first stage 1 design (test.py stage1, 2026-12-15) | TotalSegmentator (stage 1's TS decoder) |
|---|---|---|---|---|
| C | 104/109 (95.4 %) | 106/109 (97.2 %) | 105/109 (96.3 %) | 108/109 (99.1 %) |
| L | 255/305 (83.6 %) | 276/305 (90.5 %) | 255/305 (83.6 %) | 179/305 (58.7 %) |
| T | 443/491 (90.2 %) | 450/491 (91.6 %) | 443/491 (90.2 %) | 378/491 (77.0 %) |

## Most frequent pipeline errors (true -> predicted)

- L4 -> L5: 9
- T10 -> T9: 6
- T11 -> T10: 6
- T12 -> T11: 6
- L3 -> L4: 6
- L1 -> L2: 5
- L2 -> L3: 5
- L5 -> L6: 5
- L5 -> missed: 5
- T9 -> T8: 4
- T12 -> L1: 4
- L3 -> L2: 3
- L4 -> L3: 3
- L5 -> L4: 3
- T5 -> T4: 2

## Scans the pipeline gets wrong

GT = the ground-truth levels top to bottom; pipeline = the level each of them got. "level model on GT right" = the level model names this scan right on the ground-truth vertebrae (so the pipeline error comes from stage 1's vertebrae).

| scan | anatomy | vertebrae right | level model on GT right | GT | pipeline |
|---|---|---|---|---|---|
| sub-gl279_dir-ax | L6 | 3/17 | yes | T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 L6 | T2 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L2 L3 L4 L5 |
| sub-verse604_dir-iso | L6 | 6/9 | yes | T10 T11 T12 L1 L2 L3 L4 L5 L6 | T9 T10 T11 L1 L2 L3 L4 L5 L6 |
| sub-verse642_dir-sag | L6+11T | 5/20 | no | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 L6 | C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 missed |
| sub-verse582_dir-iso | T13 | 15/21 | no | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 T13 | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L2 L3 L4 L5 L6 L1 |
| sub-verse067 | normal | 4/10 | no | T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | T8 T9 T10 T11 L1 L2 L3 L4 L5 L6 |
| sub-verse070 | normal | 8/9 | yes | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 T12 L1 L2 L3 L4 missed |
| sub-verse088 | normal | 0/9 | no | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T8 T9 T10 T11 T12 L1 L2 L3 L4 |
| sub-verse252 | normal | 12/17 | no | C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 | C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 |
| sub-verse417_split-verse278 | normal | 6/7 | yes | T11 T12 L1 L2 L3 L4 L5 | T11 T12 L1 L2 L3 L4 missed |
| sub-verse507_dir-ax | normal | 3/9 | no | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 L1 L2 L3 L4 L5 L6 |
| sub-verse529 | normal | 0/13 | no | T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 |
| sub-verse531 | normal | 15/21 | no | C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 L6 |
| sub-verse564_dir-iso | normal | 7/9 | yes | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 T12 L1 L2 L3 L5 missed |
| sub-verse573 | normal | 22/23 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L5 |
| sub-verse590_dir-iso | normal | 5/8 | yes | T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 L1 L2 L3 L4 L5 |
| sub-verse615 | normal | 15/17 | yes | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L5 missed |
| sub-verse616_dir-iso | normal | 5/9 | no | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T8 T9 T10 T11 L1 L2 L3 L4 L5 |
| sub-verse635 | normal | 7/8 | no | T10 T11 T12 L1 L2 L3 L4 L5 | T10 T11 T12 L1 L2 L3 L4 missed |
| sub-verse644 | normal | 21/24 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L4 L5 L6 |
| sub-verse766_dir-ax | normal | 22/24 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C1 C2 C3 missed C6 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 |

## Time per study (seconds), stage 2

| step | studies timed | mean | sd | median | p90 | max |
|---|---|---|---|---|---|---|
| landmarks: CT to 1.5 mm (CPU) | 67 | 8.9 | 8.5 | 7.9 | 16.7 | 49.4 |
| landmarks: ribs + muscles models (+ their 1.5 mm maps) | 67 | 11.8 | 13.8 | 8.0 | 22.1 | 75.7 |
| vertebrae -> level cache (CPU) | 67 | 7.1 | 5.1 | 6.4 | 12.0 | 29.2 |
| level model | 67 | 0.1 | 0.1 | 0.1 | 0.1 | 0.7 |
| **total stage 2** | 67 | 27.9 | 27.2 | 24.3 | 50.6 | 150.6 |

Steps reused from disk in a rerun are not timed again (landmarks: the times of the run that made them; level cache: left out). Not in the total: writing the level map (1.5 s per study).
