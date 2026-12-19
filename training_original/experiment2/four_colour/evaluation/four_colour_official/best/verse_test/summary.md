# 4-colour vertebra separation: four_colour_official, VerSe test

checkpoint best (epoch 60), tta True, input = ground-truth component mask, 0.7 mm

## Per vertebra

| vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|
| all | 1336 | 0.981 | 0.009 | 0.013 | 0.987 | 0.989 |
| cervical | 146 | 0.904 | 0.041 | 0.089 | 0.942 | 0.961 |
| thoracic | 736 | 0.990 | 0.005 | 0.003 | 0.993 | 0.992 |
| lumbar | 454 | 0.991 | 0.004 | 0.004 | 0.993 | 0.995 |

## Per scan

| scans | n | all clean | count ok | order ok | matched Dice | alignment flagged |
|---|---|---|---|---|---|---|
| all | 113 | 0.912 | 0.805 | 0.956 | 0.985 | 0.027 |
| <= 6 vertebrae | 16 | 0.938 | 0.750 | 0.938 | 0.971 | 0.062 |
| 7-12 | 53 | 0.925 | 0.906 | 0.943 | 0.983 | 0.000 |
| 13+ | 44 | 0.886 | 0.705 | 0.977 | 0.991 | 0.045 |

## Worst scans (share of clean vertebrae)

| scan | n_gt | n_pred | clean | split | merged | steps_bad | min_agree |
|---|---|---|---|---|---|---|---|
| sub-verse053 | 4 | 8 | 0.50 | 0 | 2 | 4 | 0.99 |
| sub-verse650_dir-iso | 7 | 8 | 0.57 | 1 | 3 | 0 | nan |
| sub-verse020 | 17 | 24 | 0.65 | 3 | 2 | 8 | 0.65 |
| sub-gl216_dir-ax | 7 | 8 | 0.71 | 1 | 1 | 2 | 0.94 |
| sub-gl428_dir-ax | 11 | 11 | 0.73 | 1 | 3 | 4 | 0.93 |
| sub-verse648_dir-iso | 9 | 9 | 0.78 | 0 | 2 | 0 | 0.96 |
| sub-verse236 | 21 | 22 | 0.81 | 3 | 4 | 1 | 0.94 |
| sub-gl279_dir-ax | 15 | 16 | 0.93 | 1 | 0 | 0 | 0.98 |
| sub-verse526_dir-iso | 17 | 18 | 0.94 | 1 | 0 | 2 | 0.54 |
| sub-verse524_dir-iso | 18 | 24 | 0.94 | 1 | 0 | 5 | 0.76 |
| sub-gl108_dir-ax | 8 | 8 | 1.00 | 0 | 0 | 0 | nan |
| sub-gl146_dir-ax | 10 | 10 | 1.00 | 0 | 0 | 0 | 0.97 |
| sub-gl195_dir-ax | 9 | 9 | 1.00 | 0 | 0 | 0 | 0.99 |
| sub-gl217_dir-ax | 8 | 8 | 1.00 | 0 | 0 | 0 | 0.99 |
| sub-gl348_dir-ax | 7 | 7 | 1.00 | 0 | 0 | 0 | 0.99 |
