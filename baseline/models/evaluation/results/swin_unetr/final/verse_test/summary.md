# Swin UNETR: verse_test

113 scans, 1415 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/swin_unetr/final/verse_test.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py).

| | |
|---|---|
| vertebrae right | 1256/1415 (88.8 %) |
| scans all right | 70/113 (61.9 %) |
| transitional scans right | 5/21 (23.8 %) |
| vertebrae missed | 16/1415 (1.1 %) |
| Dice (same label) | 0.822 |
| Hausdorff (mm) | 20.8 |
| id rate | 1263/1415 (89.3 %) |
| whole Dice | 0.882 |
| detected | 1377/1415 (97.3 %) |
| count ok | 13/113 (11.5 %) |
| extra / scan | 1.98 |

## By anatomy

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| normal | 1094 | 1015/1094 (92.8 %) | 0.858 | 92 | 65/92 (70.7 %) |
| L6 | 258 | 200/258 (77.5 %) | 0.721 | 18 | 5/18 (27.8 %) |
| T13 | 46 | 29/46 (63.0 %) | 0.603 | 2 | 0/2 (0.0 %) |
| 11T | 17 | 12/17 (70.6 %) | 0.656 | 1 | 0/1 (0.0 %) |

## By field of view

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| C+T | 171 | 164/171 (95.9 %) | 0.859 | 17 | 13/17 (76.5 %) |
| C+T+L | 436 | 389/436 (89.2 %) | 0.824 | 21 | 12/21 (57.1 %) |
| L | 36 | 27/36 (75.0 %) | 0.678 | 7 | 4/7 (57.1 %) |
| T | 21 | 21/21 (100.0 %) | 0.926 | 2 | 2/2 (100.0 %) |
| T+L | 751 | 655/751 (87.2 %) | 0.816 | 66 | 39/66 (59.1 %) |

## By release

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| test19 | 429 | 400/429 (93.2 %) | 0.864 | 40 | 27/40 (67.5 %) |
| test20 | 986 | 856/986 (86.8 %) | 0.804 | 73 | 43/73 (58.9 %) |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 200 | 196/200 (98.0 %) | 0.883 |
| L | 463 | 384/463 (82.9 %) | 0.778 |
| T | 752 | 676/752 (89.9 %) | 0.833 |

## Most frequent level errors (true -> predicted)

- L5 -> L4: 13
- L4 -> L3: 12
- L3 -> L2: 9
- L6 -> L5: 9
- L4 -> L5: 8
- T12 -> T11: 7
- T11 -> T10: 6
- L3 -> L4: 6
- T8 -> T7: 5
- T8 -> T9: 5
- T9 -> T10: 5
- L5 -> L6: 5
- T10 -> T11: 5
- T6 -> T5: 4
- T10 -> T9: 4
