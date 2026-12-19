# pipeline (stage 1 + level model, training_original): verse_test

113 scans, 1415 ground-truth vertebrae. Level maps: /home/rindoan/Documents/PhD/Data/segmentation/training_original/inference/pipeline/stage2/levels/level_no_sacrum_official/best/verse_test.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py).

| | |
|---|---|
| vertebrae right | 1283/1415 (90.7 %) |
| scans all right | 80/113 (70.8 %) |
| transitional scans right | 13/21 (61.9 %) |
| vertebrae missed | 11/1415 (0.8 %) |
| Dice (same label) | 0.840 |
| Hausdorff (mm) | 7.9 |
| id rate | 1291/1415 (91.2 %) |
| whole Dice | 0.909 |
| detected | 1396/1415 (98.7 %) |
| count ok | 65/113 (57.5 %) |
| extra / scan | 0.52 |

## By anatomy

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| normal | 1094 | 1005/1094 (91.9 %) | 0.849 | 92 | 67/92 (72.8 %) |
| L6 | 258 | 229/258 (88.8 %) | 0.836 | 18 | 12/18 (66.7 %) |
| T13 | 46 | 40/46 (87.0 %) | 0.798 | 2 | 1/2 (50.0 %) |
| 11T | 17 | 9/17 (52.9 %) | 0.498 | 1 | 0/1 (0.0 %) |

## By field of view

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| C+T | 171 | 149/171 (87.1 %) | 0.772 | 17 | 10/17 (58.8 %) |
| C+T+L | 436 | 391/436 (89.7 %) | 0.831 | 21 | 13/21 (61.9 %) |
| L | 36 | 36/36 (100.0 %) | 0.926 | 7 | 7/7 (100.0 %) |
| T | 21 | 21/21 (100.0 %) | 0.932 | 2 | 2/2 (100.0 %) |
| T+L | 751 | 686/751 (91.3 %) | 0.855 | 66 | 48/66 (72.7 %) |

## By release

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| test19 | 429 | 407/429 (94.9 %) | 0.875 | 40 | 29/40 (72.5 %) |
| test20 | 986 | 876/986 (88.8 %) | 0.826 | 73 | 51/73 (69.9 %) |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 200 | 172/200 (86.0 %) | 0.758 |
| L | 463 | 431/463 (93.1 %) | 0.877 |
| T | 752 | 680/752 (90.4 %) | 0.840 |

## Most frequent level errors (true -> predicted)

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
