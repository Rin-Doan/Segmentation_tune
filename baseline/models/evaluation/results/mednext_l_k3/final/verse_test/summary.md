# MedNeXt L (kernel 3): verse_test

113 scans, 1415 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/mednext_l_k3/final/verse_test.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py).

| | |
|---|---|
| vertebrae right | 1289/1415 (91.1 %) |
| scans all right | 77/113 (68.1 %) |
| transitional scans right | 6/21 (28.6 %) |
| vertebrae missed | 13/1415 (0.9 %) |
| Dice (same label) | 0.855 |
| Hausdorff (mm) | 8.4 |
| id rate | 1293/1415 (91.4 %) |
| whole Dice | 0.909 |
| detected | 1386/1415 (98.0 %) |
| count ok | 27/113 (23.9 %) |
| extra / scan | 1.35 |

## By anatomy

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| normal | 1094 | 1045/1094 (95.5 %) | 0.896 | 92 | 71/92 (77.2 %) |
| L6 | 258 | 203/258 (78.7 %) | 0.749 | 18 | 6/18 (33.3 %) |
| T13 | 46 | 31/46 (67.4 %) | 0.608 | 2 | 0/2 (0.0 %) |
| 11T | 17 | 10/17 (58.8 %) | 0.548 | 1 | 0/1 (0.0 %) |

## By field of view

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| C+T | 171 | 168/171 (98.2 %) | 0.900 | 17 | 15/17 (88.2 %) |
| C+T+L | 436 | 397/436 (91.1 %) | 0.853 | 21 | 12/21 (57.1 %) |
| L | 36 | 29/36 (80.6 %) | 0.749 | 7 | 4/7 (57.1 %) |
| T | 21 | 21/21 (100.0 %) | 0.928 | 2 | 2/2 (100.0 %) |
| T+L | 751 | 674/751 (89.7 %) | 0.849 | 66 | 44/66 (66.7 %) |

## By release

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| test19 | 429 | 412/429 (96.0 %) | 0.905 | 40 | 31/40 (77.5 %) |
| test20 | 986 | 877/986 (88.9 %) | 0.834 | 73 | 46/73 (63.0 %) |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 200 | 199/200 (99.5 %) | 0.910 |
| L | 463 | 401/463 (86.6 %) | 0.823 |
| T | 752 | 689/752 (91.6 %) | 0.861 |

## Most frequent level errors (true -> predicted)

- L5 -> L4: 10
- L3 -> L2: 8
- L4 -> L3: 8
- L4 -> L5: 8
- T12 -> T11: 7
- T11 -> T10: 6
- L6 -> L5: 6
- L3 -> L4: 6
- T8 -> T7: 5
- T6 -> T5: 4
- T7 -> T6: 4
- L5 -> L6: 4
- T10 -> T9: 4
- L1 -> T12: 3
- L2 -> L1: 3
