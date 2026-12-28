# SLoRD (MedNeXt L coarse): verse_test

113 scans, 1415 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/slord/final/verse_test.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py).

| | |
|---|---|
| vertebrae right | 1170/1415 (82.7 %) |
| scans all right | 52/113 (46.0 %) |
| transitional scans right | 6/21 (28.6 %) |
| vertebrae missed | 151/1415 (10.7 %) |
| Dice (same label) | 0.732 |
| Hausdorff (mm) | 20.0 |
| id rate | 1287/1415 (91.0 %) |
| whole Dice | 0.786 |
| detected | 1351/1415 (95.5 %) |
| count ok | 27/113 (23.9 %) |
| extra / scan | 1.60 |

## By anatomy

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| normal | 1094 | 947/1094 (86.6 %) | 0.764 | 92 | 46/92 (50.0 %) |
| L6 | 258 | 196/258 (76.0 %) | 0.660 | 18 | 6/18 (33.3 %) |
| T13 | 46 | 18/46 (39.1 %) | 0.463 | 2 | 0/2 (0.0 %) |
| 11T | 17 | 9/17 (52.9 %) | 0.494 | 1 | 0/1 (0.0 %) |

## By field of view

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| C+T | 171 | 106/171 (62.0 %) | 0.631 | 17 | 0/17 (0.0 %) |
| C+T+L | 436 | 361/436 (82.8 %) | 0.726 | 21 | 6/21 (28.6 %) |
| L | 36 | 27/36 (75.0 %) | 0.639 | 7 | 4/7 (57.1 %) |
| T | 21 | 21/21 (100.0 %) | 0.839 | 2 | 2/2 (100.0 %) |
| T+L | 751 | 655/751 (87.2 %) | 0.759 | 66 | 40/66 (60.6 %) |

## By release

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| test19 | 429 | 381/429 (88.8 %) | 0.774 | 40 | 22/40 (55.0 %) |
| test20 | 986 | 789/986 (80.0 %) | 0.713 | 73 | 30/73 (41.1 %) |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 200 | 119/200 (59.5 %) | 0.619 |
| L | 463 | 392/463 (84.7 %) | 0.742 |
| T | 752 | 659/752 (87.6 %) | 0.755 |

## Most frequent level errors (true -> predicted)

- C1 -> missed: 25
- C3 -> missed: 12
- C4 -> missed: 12
- C5 -> missed: 12
- T1 -> missed: 11
- L5 -> L4: 10
- C6 -> missed: 9
- T2 -> missed: 7
- T12 -> T11: 7
- L4 -> L5: 7
- C2 -> missed: 6
- T10 -> missed: 6
- L4 -> L3: 6
- L6 -> L5: 6
- L3 -> missed: 6
