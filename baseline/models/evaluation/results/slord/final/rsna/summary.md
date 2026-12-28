# SLoRD (MedNeXt L coarse): rsna

87 scans, 742 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/slord/final/rsna.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py). RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

| | |
|---|---|
| vertebrae right | 457/742 (61.6 %) |
| scans all right | 0/87 (0.0 %) |
| transitional scans right | - |
| vertebrae missed | 285/742 (38.4 %) |
| Dice (same label) | 0.644 |
| Hausdorff (mm) | 17.4 |
| id rate | 738/742 (99.5 %) |
| whole Dice | 0.644 |
| detected | 650/742 (87.6 %) |
| count ok | 43/87 (49.4 %) |
| extra / scan | 1.70 |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 609 | 361/609 (59.3 %) | 0.632 |
| T | 133 | 96/133 (72.2 %) | 0.701 |

## Most frequent level errors (true -> predicted)

- C1 -> missed: 87
- C5 -> missed: 38
- C4 -> missed: 36
- C3 -> missed: 33
- C2 -> missed: 21
- C6 -> missed: 20
- T1 -> missed: 20
- T2 -> missed: 15
- C7 -> missed: 13
- T3 -> missed: 2
