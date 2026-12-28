# Payer et al. 2020: verse_test

113 scans, 1415 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/payer/final/verse_test.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py).

| | |
|---|---|
| vertebrae right | 1317/1415 (93.1 %) |
| scans all right | 94/113 (83.2 %) |
| transitional scans right | 17/21 (81.0 %) |
| vertebrae missed | 30/1415 (2.1 %) |
| Dice (same label) | 0.869 |
| Hausdorff (mm) | 5.6 |
| id rate | 1317/1415 (93.1 %) |
| whole Dice | 0.913 |
| detected | 1383/1415 (97.7 %) |
| count ok | 55/113 (48.7 %) |
| extra / scan | 0.49 |

## By anatomy

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| normal | 1094 | 1033/1094 (94.4 %) | 0.879 | 92 | 77/92 (83.7 %) |
| L6 | 258 | 227/258 (88.0 %) | 0.832 | 18 | 15/18 (83.3 %) |
| T13 | 46 | 40/46 (87.0 %) | 0.817 | 2 | 1/2 (50.0 %) |
| 11T | 17 | 17/17 (100.0 %) | 0.942 | 1 | 1/1 (100.0 %) |

## By field of view

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| C+T | 171 | 159/171 (93.0 %) | 0.835 | 17 | 13/17 (76.5 %) |
| C+T+L | 436 | 411/436 (94.3 %) | 0.881 | 21 | 13/21 (61.9 %) |
| L | 36 | 36/36 (100.0 %) | 0.944 | 7 | 7/7 (100.0 %) |
| T | 21 | 21/21 (100.0 %) | 0.940 | 2 | 2/2 (100.0 %) |
| T+L | 751 | 690/751 (91.9 %) | 0.865 | 66 | 59/66 (89.4 %) |

## By release

| | vertebrae | right | Dice | scans | scans right |
|---|---|---|---|---|---|
| test19 | 429 | 403/429 (93.9 %) | 0.879 | 40 | 34/40 (85.0 %) |
| test20 | 986 | 914/986 (92.7 %) | 0.865 | 73 | 60/73 (82.2 %) |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 200 | 193/200 (96.5 %) | 0.870 |
| L | 463 | 409/463 (88.3 %) | 0.837 |
| T | 752 | 715/752 (95.1 %) | 0.889 |

## Most frequent level errors (true -> predicted)

- L5 -> missed: 8
- L4 -> missed: 5
- T10 -> T9: 4
- T11 -> T10: 4
- T12 -> T11: 4
- L3 -> missed: 4
- T9 -> T8: 3
- L1 -> T12: 3
- L2 -> L1: 3
- L3 -> L2: 3
- L4 -> L3: 3
- L5 -> L4: 3
- T8 -> T7: 2
- T9 -> missed: 2
- L2 -> missed: 2
