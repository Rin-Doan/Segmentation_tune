# Swin UNETR: rsna

87 scans, 742 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/swin_unetr/final/rsna.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py). RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

| | |
|---|---|
| vertebrae right | 736/742 (99.2 %) |
| scans all right | 84/87 (96.6 %) |
| transitional scans right | - |
| vertebrae missed | 3/742 (0.4 %) |
| Dice (same label) | 0.933 |
| Hausdorff (mm) | 5.7 |
| id rate | 738/742 (99.5 %) |
| whole Dice | 0.935 |
| detected | 741/742 (99.9 %) |
| count ok | 41/87 (47.1 %) |
| extra / scan | 0.78 |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 609 | 604/609 (99.2 %) | 0.932 |
| T | 133 | 132/133 (99.2 %) | 0.942 |

## Most frequent level errors (true -> predicted)

- C6 -> missed: 2
- C4 -> C3: 1
- C5 -> C4: 1
- C7 -> C6: 1
- T3 -> missed: 1
