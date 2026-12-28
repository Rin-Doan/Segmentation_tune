# TotalSegmentator, fine-tuned: rsna

87 scans, 742 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/totalsegmentator_ft/final/rsna.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py). RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

| | |
|---|---|
| vertebrae right | 728/742 (98.1 %) |
| scans all right | 73/87 (83.9 %) |
| transitional scans right | - |
| vertebrae missed | 14/742 (1.9 %) |
| Dice (same label) | 0.917 |
| Hausdorff (mm) | 3.6 |
| id rate | 731/742 (98.5 %) |
| whole Dice | 0.917 |
| detected | 729/742 (98.2 %) |
| count ok | 58/87 (66.7 %) |
| extra / scan | 0.51 |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 609 | 608/609 (99.8 %) | 0.929 |
| T | 133 | 120/133 (90.2 %) | 0.861 |

## Most frequent level errors (true -> predicted)

- T2 -> missed: 11
- T3 -> missed: 2
- C7 -> missed: 1
