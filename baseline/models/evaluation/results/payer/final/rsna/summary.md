# Payer et al. 2020: rsna

87 scans, 742 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/payer/final/rsna.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py). RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

| | |
|---|---|
| vertebrae right | 721/742 (97.2 %) |
| scans all right | 70/87 (80.5 %) |
| transitional scans right | - |
| vertebrae missed | 16/742 (2.2 %) |
| Dice (same label) | 0.895 |
| Hausdorff (mm) | 3.4 |
| id rate | 721/742 (97.2 %) |
| whole Dice | 0.900 |
| detected | 725/742 (97.7 %) |
| count ok | 63/87 (72.4 %) |
| extra / scan | 0.17 |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 609 | 599/609 (98.4 %) | 0.903 |
| T | 133 | 122/133 (91.7 %) | 0.861 |

## Most frequent level errors (true -> predicted)

- T2 -> missed: 9
- C7 -> missed: 3
- C7 -> C6: 2
- T3 -> missed: 1
- C6 -> missed: 1
- C5 -> missed: 1
- C6 -> C5: 1
- C6 -> C7: 1
- C7 -> T1: 1
- T1 -> missed: 1
