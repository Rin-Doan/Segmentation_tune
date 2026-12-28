# TotalSegmentator, zero-shot: verse_test

113 scans, 1415 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/totalsegmentator_zs/final/verse_test.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py).

| | |
|---|---|
| vertebrae right | 1309/1415 (92.5 %) |
| scans all right | 77/113 (68.1 %) |
| transitional scans right | 0/21 (0.0 %) |
| vertebrae missed | 2/1415 (0.1 %) |
| Dice (same label) | 0.856 |
| Hausdorff (mm) | 8.3 |
| id rate | 1305/1415 (92.2 %) |
| whole Dice | 0.907 |
| detected | 1391/1415 (98.3 %) |
| count ok | 0/113 (0.0 %) |
| extra / scan | 3.31 |

## By anatomy

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| normal | 1094 | 1052/1094 (96.2 %) | 0.893 | 92 | 77/92 (83.7 %) |
| L6 | 258 | 203/258 (78.7 %) | 0.713 | 18 | 0/18 (0.0 %) |
| T13 | 46 | 39/46 (84.8 %) | 0.773 | 2 | 0/2 (0.0 %) |
| 11T | 17 | 15/17 (88.2 %) | 0.860 | 1 | 0/1 (0.0 %) |

## By field of view

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| C+T | 171 | 166/171 (97.1 %) | 0.875 | 17 | 15/17 (88.2 %) |
| C+T+L | 436 | 409/436 (93.8 %) | 0.870 | 21 | 11/21 (52.4 %) |
| L | 36 | 31/36 (86.1 %) | 0.780 | 7 | 5/7 (71.4 %) |
| T | 21 | 21/21 (100.0 %) | 0.938 | 2 | 2/2 (100.0 %) |
| T+L | 751 | 682/751 (90.8 %) | 0.845 | 66 | 44/66 (66.7 %) |

## By release

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| test19 | 429 | 411/429 (95.8 %) | 0.886 | 40 | 33/40 (82.5 %) |
| test20 | 986 | 898/986 (91.1 %) | 0.843 | 73 | 44/73 (60.3 %) |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 200 | 200/200 (100.0 %) | 0.899 |
| L | 463 | 394/463 (85.1 %) | 0.788 |
| T | 752 | 715/752 (95.1 %) | 0.887 |

## Most frequent level errors (true -> predicted)

- L5 -> L4: 15
- L6 -> L5: 13
- L4 -> L3: 12
- L3 -> L4: 6
- L4 -> L5: 6
- T10 -> T9: 5
- T11 -> T10: 5
- L2 -> L3: 5
- L6 -> S1: 4
- T12 -> T11: 4
- L3 -> L2: 3
- T9 -> T8: 3
- L5 -> S1: 2
- T7 -> T8: 2
- T8 -> T9: 2
