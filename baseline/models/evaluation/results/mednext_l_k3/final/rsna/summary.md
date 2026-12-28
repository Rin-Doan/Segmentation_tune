# MedNeXt L (kernel 3): rsna

87 scans, 742 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/mednext_l_k3/final/rsna.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py). RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

| | |
|---|---|
| vertebrae right | 740/742 (99.7 %) |
| scans all right | 85/87 (97.7 %) |
| transitional scans right | - |
| vertebrae missed | 2/742 (0.3 %) |
| Dice (same label) | 0.944 |
| Hausdorff (mm) | 2.5 |
| id rate | 741/742 (99.9 %) |
| whole Dice | 0.944 |
| detected | 741/742 (99.9 %) |
| count ok | 43/87 (49.4 %) |
| extra / scan | 0.69 |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 609 | 609/609 (100.0 %) | 0.944 |
| T | 133 | 131/133 (98.5 %) | 0.945 |

## Most frequent level errors (true -> predicted)

- T3 -> missed: 1
- T2 -> missed: 1
