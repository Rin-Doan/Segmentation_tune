# rsna, stage1 vertebrae: level model vs zero-shot TotalSegmentator

Run level_c1_l5, checkpoint best (epoch 80). 87 scans, 829 ground-truth vertebrae. Right = the level of the vertebra mask holding >= 50% of the ground-truth vertebra (TotalSegmentator: its label covering >= 50%).

| | level model | zero-shot TotalSegmentator |
|---|---|---|
| vertebrae right | 782/829 (94.3 %) | 829/829 (100.0 %) |
| scans all right | 50/87 (57.5 %) | 87/87 (100.0 %) |
| vertebrae missed | 5/829 (0.6 %) | 0/829 (0.0 %) |
| off by 1 level | 41/829 (4.9 %) | 0/829 (0.0 %) |
| off by 2 levels | 1/829 (0.1 %) | 0/829 (0.0 %) |
| mean probability of the true level | 0.949 | - |

## By region

| | vertebrae | model right | TotalSegmentator right |
|---|---|---|---|
| C | 609 | 597/609 (98.0 %) | 609/609 (100.0 %) |
| T | 220 | 185/220 (84.1 %) | 220/220 (100.0 %) |

## By level

| | vertebrae | model right | TotalSegmentator right |
|---|---|---|---|
| C1 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| C2 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| C3 | 87 | 83/87 (95.4 %) | 87/87 (100.0 %) |
| C4 | 87 | 85/87 (97.7 %) | 87/87 (100.0 %) |
| C5 | 87 | 85/87 (97.7 %) | 87/87 (100.0 %) |
| C6 | 87 | 85/87 (97.7 %) | 87/87 (100.0 %) |
| C7 | 87 | 85/87 (97.7 %) | 87/87 (100.0 %) |
| T1 | 87 | 81/87 (93.1 %) | 87/87 (100.0 %) |
| T2 | 79 | 65/79 (82.3 %) | 79/79 (100.0 %) |
| T3 | 50 | 35/50 (70.0 %) | 50/50 (100.0 %) |
| T4 | 4 | 4/4 (100.0 %) | 4/4 (100.0 %) |

## Most frequent model errors (true -> predicted)

- T3 -> T2: 12
- T2 -> T1: 10
- C3 -> C4: 4
- T2 -> missed: 2
- C7 -> T1: 2
- T1 -> T2: 2
- T2 -> T3: 2
- C4 -> C5: 2
- T3 -> missed: 2
- T1 -> C7: 2
- T1 -> missed: 1
- C6 -> C5: 1
- T3 -> T4: 1
- C5 -> C6: 1
- C5 -> C4: 1
