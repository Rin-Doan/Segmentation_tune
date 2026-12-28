# TotalSegmentator, fine-tuned: verse_test

113 scans, 1415 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/totalsegmentator_ft/final/verse_test.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py).

| | |
|---|---|
| vertebrae right | 1300/1415 (91.9 %) |
| scans all right | 80/113 (70.8 %) |
| transitional scans right | 7/21 (33.3 %) |
| vertebrae missed | 18/1415 (1.3 %) |
| Dice (same label) | 0.863 |
| Hausdorff (mm) | 8.2 |
| id rate | 1310/1415 (92.6 %) |
| whole Dice | 0.912 |
| detected | 1388/1415 (98.1 %) |
| count ok | 18/113 (15.9 %) |
| extra / scan | 1.68 |

## By anatomy

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| normal | 1094 | 1045/1094 (95.5 %) | 0.897 | 92 | 73/92 (79.3 %) |
| L6 | 258 | 208/258 (80.6 %) | 0.762 | 18 | 7/18 (38.9 %) |
| T13 | 46 | 35/46 (76.1 %) | 0.688 | 2 | 0/2 (0.0 %) |
| 11T | 17 | 12/17 (70.6 %) | 0.664 | 1 | 0/1 (0.0 %) |

## By field of view

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| C+T | 171 | 168/171 (98.2 %) | 0.896 | 17 | 14/17 (82.4 %) |
| C+T+L | 436 | 396/436 (90.8 %) | 0.853 | 21 | 10/21 (47.6 %) |
| L | 36 | 32/36 (88.9 %) | 0.847 | 7 | 6/7 (85.7 %) |
| T | 21 | 17/21 (81.0 %) | 0.779 | 2 | 1/2 (50.0 %) |
| T+L | 751 | 687/751 (91.5 %) | 0.864 | 66 | 49/66 (74.2 %) |

## By release

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| test19 | 429 | 413/429 (96.3 %) | 0.904 | 40 | 32/40 (80.0 %) |
| test20 | 986 | 887/986 (90.0 %) | 0.845 | 73 | 48/73 (65.8 %) |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 200 | 199/200 (99.5 %) | 0.907 |
| L | 463 | 414/463 (89.4 %) | 0.846 |
| T | 752 | 687/752 (91.4 %) | 0.861 |

## Most frequent level errors (true -> predicted)

- L5 -> L4: 8
- T11 -> T10: 7
- L6 -> L5: 7
- L4 -> L5: 7
- T10 -> T9: 6
- L3 -> L4: 6
- T12 -> T11: 6
- L4 -> L3: 5
- T9 -> T8: 4
- L5 -> L6: 4
- T5 -> T4: 3
- T7 -> missed: 3
- T6 -> T5: 3
- L2 -> L3: 3
- T9 -> T10: 3
