# Stage 2, levels of the pipeline (CT -> stage 1 vertebrae -> level model): VerSe test

113 of 113 studies, 1415 ground-truth vertebrae. Level model: run level_no_sacrum_official, checkpoint best (epoch 15), decoder: skip only at a gap (SKIP_GAP 1.3); landmarks run. Stage 1: Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder_official checkpoint best, epoch 100) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour_official checkpoint best (epoch 60). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

A ground-truth vertebra is right when the vertebra holding >= 50% of it gets its level (missed = wrong); a scan is right when all its vertebrae are. Reference rows on the same 113 scans.

| | vertebrae right | scans all right | transitional scans right | normal scans right | vertebrae missed |
|---|---|---|---|---|---|
| **pipeline: stage 1 + level model (CT only)** | 1283/1415 (90.7 %) | 80/113 (70.8 %) | 13/21 (61.9 %) | 67/92 (72.8 %) | 11/1415 (0.8 %) |
| level model on the ground-truth vertebrae (test.py gt) | 1377/1415 (97.3 %) | 106/113 (93.8 %) | 19/21 (90.5 %) | 87/92 (94.6 %) | 0/1415 (0.0 %) |
| TotalSegmentator (stage 1's TS decoder) | 1312/1415 (92.7 %) | 76/113 (67.3 %) | 0/21 (0.0 %) | 76/92 (82.6 %) | 3/1415 (0.2 %) |

## By anatomy (scans all right)

| | pipeline: stage 1 + level model (CT only) | level model on the ground-truth vertebrae (test.py gt) | TotalSegmentator (stage 1's TS decoder) |
|---|---|---|---|
| normal | 67/92 (72.8 %) | 87/92 (94.6 %) | 76/92 (82.6 %) |
| L6 | 12/18 (66.7 %) | 17/18 (94.4 %) | 0/18 (0.0 %) |
| T13 | 1/2 (50.0 %) | 1/2 (50.0 %) | 0/2 (0.0 %) |
| 11T | 0/1 (0.0 %) | 1/1 (100.0 %) | 0/1 (0.0 %) |

## By region (vertebrae right)

| | pipeline: stage 1 + level model (CT only) | level model on the ground-truth vertebrae (test.py gt) | TotalSegmentator (stage 1's TS decoder) |
|---|---|---|---|
| C | 172/200 (86.0 %) | 200/200 (100.0 %) | 200/200 (100.0 %) |
| L | 431/463 (93.1 %) | 452/463 (97.6 %) | 397/463 (85.7 %) |
| T | 680/752 (90.4 %) | 725/752 (96.4 %) | 715/752 (95.1 %) |

## Most frequent pipeline errors (true -> predicted)

- C3 -> C4: 8
- T12 -> T11: 6
- T9 -> T8: 5
- T10 -> T9: 5
- T11 -> T10: 5
- C5 -> C6: 5
- C4 -> C5: 4
- L3 -> L2: 4
- L4 -> L3: 4
- C6 -> C7: 4
- C7 -> T1: 4
- T1 -> T2: 4
- T2 -> T3: 4
- L6 -> missed: 4
- T8 -> T7: 3

## Scans the pipeline gets wrong

GT = the ground-truth levels top to bottom; pipeline = the level each of them got. "level model on GT right" = the level model names this scan right on the ground-truth vertebrae (so the pipeline error comes from stage 1's vertebrae).

| scan | anatomy | vertebrae right | level model on GT right | GT | pipeline |
|---|---|---|---|---|---|
| sub-verse626_dir-iso | 11T | 9/17 | yes | C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 | C7 T1 T2 T3 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 |
| sub-gl279_dir-ax | L6 | 3/17 | yes | T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 L6 | T2 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L2 L3 L4 L5 |
| sub-verse131 | L6 | 8/9 | yes | T10 T11 T12 L1 L2 L3 L4 L5 L6 | T10 T11 T12 L1 L2 L3 L4 L5 missed |
| sub-verse540_dir-iso | L6 | 17/18 | yes | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 L6 | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 missed |
| sub-verse570_dir-iso | L6 | 17/18 | yes | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 L6 | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 missed |
| sub-verse578_dir-iso | L6 | 9/10 | yes | T9 T10 T11 T12 L1 L2 L3 L4 L5 L6 | T9 T10 T11 T12 L1 L2 L3 L4 L5 missed |
| sub-verse768_dir-ax | L6 | 0/11 | no | T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 L6 | T7 T8 T9 T10 T11 T12 L1 L2 L3 missed L5 |
| sub-verse582_dir-iso | T13 | 15/21 | no | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 T13 | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L2 L3 L4 L5 L6 L1 |
| sub-gl146_dir-ax | normal | 11/12 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 | C1 C2 C4 C4 C5 C6 C7 T1 T2 T3 T4 T5 |
| sub-gl216_dir-ax | normal | 8/9 | no | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C5 C5 C6 C7 T1 T2 |
| sub-gl428_dir-ax | normal | 11/13 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 | C1 C2 C4 C4 C6 C6 C7 T1 T2 T3 T4 T5 T6 |
| sub-gl492_dir-ax | normal | 4/11 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 | C1 C2 C3 C4 C6 C7 T1 T2 T3 T4 T5 |
| sub-verse020 | normal | 14/17 | yes | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | T1 T2 T3 missed T5 T6 T7 T8 missed T11 T11 T12 L1 L2 L3 L4 L5 |
| sub-verse032 | normal | 5/6 | yes | T12 L1 L2 L3 L4 L5 | T13 L1 L2 L3 L4 L5 |
| sub-verse059 | normal | 6/7 | yes | T7 T8 T9 T10 T11 T12 L1 | T7 T8 T8 T10 T11 T12 L1 |
| sub-verse070 | normal | 8/9 | yes | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 T12 L1 L2 L3 L4 missed |
| sub-verse138 | normal | 8/9 | yes | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 T12 L1 L2 L3 L4 L6 |
| sub-verse144 | normal | 7/9 | yes | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T12 T13 L1 L2 L3 L4 L5 |
| sub-verse217 | normal | 2/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C4 C5 C6 C7 T1 T2 T3 |
| sub-verse236 | normal | 23/24 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C1 C2 C3 C4 C5 C7 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 |
| sub-verse250 | normal | 6/9 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 | C1 C2 C3 C4 C5 C6 T1 T2 T3 |
| sub-verse417_split-verse278 | normal | 6/7 | yes | T11 T12 L1 L2 L3 L4 L5 | T11 T12 L1 L2 L3 L4 missed |
| sub-verse502_dir-iso | normal | 5/17 | no | T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 L1 L2 L3 L4 L5 |
| sub-verse563_dir-iso | normal | 22/23 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 | C1 C2 C4 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 |
| sub-verse572_dir-sag | normal | 0/6 | no | T12 L1 L2 L3 L4 L5 | T11 T12 L1 L2 L3 L4 |
| sub-verse590_dir-iso | normal | 5/8 | no | T10 T11 T12 L1 L2 L3 L4 L5 | T9 T10 T11 L1 L2 L3 L4 L5 |
| sub-verse599_dir-iso | normal | 15/20 | yes | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 T13 L1 L2 L3 L4 |
| sub-verse616_dir-iso | normal | 5/9 | no | T9 T10 T11 T12 L1 L2 L3 L4 L5 | T8 T9 T10 T11 L1 L2 L3 L4 L5 |
| sub-verse648_dir-iso | normal | 11/12 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 | C1 C2 C4 C4 C5 C6 C7 T1 T2 T3 T4 T5 |
| sub-verse649_dir-sag | normal | 7/24 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C1 C2 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 T13 L1 L2 L3 L4 L5 |
| sub-verse716_dir-iso | normal | 7/8 | yes | T10 T11 T12 L1 L2 L3 L4 L5 | missed T11 T12 L1 L2 L3 L4 L5 |
| sub-verse758_dir-sag | normal | 23/24 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C1 C2 C4 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 |
| sub-verse766_dir-ax | normal | 18/24 | yes | C1 C2 C3 C4 C5 C6 C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 | C2 C3 C4 C5 C6 missed C7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 L1 L2 L3 L4 L5 |

## Time per study (seconds), stage 2

| step | studies timed | mean | sd | median | p90 | max |
|---|---|---|---|---|---|---|
| landmarks: CT to 1.5 mm (CPU) | 113 | 7.4 | 8.3 | 6.4 | 15.7 | 56.9 |
| landmarks: ribs + muscles models (+ their 1.5 mm maps) | 113 | 9.6 | 12.2 | 6.3 | 19.1 | 81.1 |
| vertebrae -> level cache (CPU) | 113 | 6.1 | 4.9 | 5.7 | 12.3 | 27.0 |
| level model | 113 | 0.1 | 0.0 | 0.1 | 0.2 | 0.3 |
| **total stage 2** | 113 | 23.2 | 25.1 | 18.5 | 47.1 | 160.5 |

Steps reused from disk in a rerun are not timed again (landmarks: the times of the run that made them; level cache: left out). Not in the total: writing the level map (1.2 s per study).
