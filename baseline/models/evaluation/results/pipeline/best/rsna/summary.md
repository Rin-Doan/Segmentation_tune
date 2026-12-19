# pipeline (stage 1 + level model, training_original): rsna

87 scans, 829 ground-truth vertebrae. Level maps: /home/rindoan/Documents/PhD/Data/segmentation/training_original/inference/pipeline/stage2/levels/level_no_sacrum_official/best/rsna.

Right = the predicted label on >= 50% of the ground-truth vertebra is its level (else missed); whole = label-blind Hungarian matching (detected: Dice >= 0.5); Dice / Hausdorff / id rate = VerSe challenge metrics (common/evaluate.py).

| | |
|---|---|
| vertebrae right | 781/829 (94.2 %) |
| scans all right | 53/87 (60.9 %) |
| transitional scans right | - |
| vertebrae missed | 5/829 (0.6 %) |
| Dice (same label) | 0.847 |
| Hausdorff (mm) | 6.7 |
| id rate | 789/829 (95.2 %) |
| whole Dice | 0.863 |
| detected | 800/829 (96.5 %) |
| count ok | 57/87 (65.5 %) |
| extra / scan | 0.18 |

## By region

| | vertebrae | right | Dice |
|---|---|---|---|
| C | 609 | 590/609 (96.9 %) | 0.867 |
| T | 220 | 191/220 (86.8 %) | 0.794 |

## Most frequent level errors (true -> predicted)

- T3 -> T2: 10
- T2 -> T1: 8
- C4 -> C3: 4
- C7 -> T1: 4
- T3 -> missed: 3
- T1 -> T2: 3
- C4 -> C5: 3
- C5 -> C6: 3
- C3 -> C4: 2
- T2 -> T3: 2
- C6 -> C7: 2
- T4 -> T3: 1
- C4 -> missed: 1
- T3 -> T4: 1
- T1 -> missed: 1
