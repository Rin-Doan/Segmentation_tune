# pipeline (stage 1 + level model, training_original): rsna

87 scans, 742 ground-truth vertebrae. Level maps: /home/rindoan/Documents/PhD/Data/segmentation/training_original/inference/pipeline/stage2/levels/level_no_sacrum_official/best/rsna. Scores rebuilt from the stored per-vertebra rows after dropping the most caudal vertebra of each study; the level maps are not on this cluster.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py). RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

| | |
|---|---|
| vertebrae right | 719/742 (96.9 %) |
| scans all right | 75/87 (86.2 %) |
| transitional scans right | - |
| vertebrae missed | 1/742 (0.1 %) |
| Dice (same label) | 0.869 |
| Hausdorff (mm) | 6.2 |
| id rate | 722/742 (97.3 %) |
| whole Dice | 0.883 |
| detected | 733/742 (98.8 %) |
| count ok | 74/87 (85.1 %) |
| extra / scan | 0.18 |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 609 | 590/609 (96.9 %) | 0.867 |
| T | 133 | 129/133 (97.0 %) | 0.879 |

## Most frequent level errors (true -> predicted)

- C4 -> C3: 4
- C7 -> T1: 4
- C4 -> C5: 3
- C5 -> C6: 3
- C3 -> C4: 2
- T1 -> T2: 2
- T2 -> T3: 2
- C6 -> C7: 2
- C4 -> missed: 1
