# TotalSegmentator, zero-shot: rsna

87 scans, 742 ground-truth vertebrae. Level maps: /vast/s222440401/segmentation/baseline/predictions/totalsegmentator_zs/final/rsna.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py). RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

| | |
|---|---|
| vertebrae right | 742/742 (100.0 %) |
| scans all right | 87/87 (100.0 %) |
| transitional scans right | - |
| vertebrae missed | 0/742 (0.0 %) |
| Dice (same label) | 0.926 |
| Hausdorff (mm) | 3.6 |
| id rate | 742/742 (100.0 %) |
| whole Dice | 0.926 |
| detected | 742/742 (100.0 %) |
| count ok | 38/87 (43.7 %) |
| extra / scan | 0.77 |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 609 | 609/609 (100.0 %) | 0.922 |
| T | 133 | 133/133 (100.0 %) | 0.944 |
