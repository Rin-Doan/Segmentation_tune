# 4-colour vs zero-shot TotalSegmentator: VerSe test

113 of 113 scans scored for both. 4-colour run four_colour_official, checkpoint best (epoch 60), tta True, input = ground-truth component mask. TotalSegmentator input = CT (/home/rindoan/Documents/PhD/Data/segmentation/validation/zero_shot/predictions).

Shared scores use the kept body / arch / spinous voxels only. clean / split / merged / matched Dice ignore level names. level Dice is TotalSegmentator's own label against the ground-truth level on those voxels; the 4-colour model does not predict a level, so that column is empty for it. order ok for TotalSegmentator means those matched labels increase down the spine, so a uniform naming shift still passes. order ok for 4-colour means the pieces numbered from the top stay in that order. VerSe test = the official test sets of VerSe 2019 and VerSe 2020 (shown apart per scan).

## Per vertebra

| model | vertebrae | n | clean | split | merged | matched Dice | level Dice | main share |
|---|---|---|---|---|---|---|---|---|
| 4-colour | all | 1336 | 0.981 | 0.009 | 0.013 | 0.987 |  | 0.989 |
| 4-colour | cervical | 146 | 0.904 | 0.041 | 0.089 | 0.942 |  | 0.961 |
| 4-colour | thoracic | 736 | 0.990 | 0.005 | 0.003 | 0.993 |  | 0.992 |
| 4-colour | lumbar | 454 | 0.991 | 0.004 | 0.004 | 0.993 |  | 0.995 |
| TotalSegmentator | all | 1336 | 0.933 | 0.025 | 0.045 | 0.929 | 0.877 | 0.906 |
| TotalSegmentator | cervical | 146 | 0.979 | 0.007 | 0.000 | 0.933 | 0.933 | 0.886 |
| TotalSegmentator | thoracic | 736 | 0.966 | 0.016 | 0.018 | 0.943 | 0.908 | 0.908 |
| TotalSegmentator | lumbar | 454 | 0.863 | 0.046 | 0.104 | 0.906 | 0.808 | 0.908 |

## Per scan

| model | scans | n | all clean | count ok | order ok | matched Dice | level Dice |
|---|---|---|---|---|---|---|---|
| 4-colour | all | 113 | 0.912 | 0.805 | 0.956 | 0.985 |  |
| 4-colour | VerSe 2019 test | 40 | 0.925 | 0.775 | 0.950 | 0.981 |  |
| 4-colour | VerSe 2020 test | 73 | 0.904 | 0.822 | 0.959 | 0.987 |  |
| TotalSegmentator | all | 113 | 0.655 | 0.699 | 0.814 | 0.929 | 0.876 |
| TotalSegmentator | VerSe 2019 test | 40 | 0.775 | 0.800 | 0.900 | 0.925 | 0.896 |
| TotalSegmentator | VerSe 2020 test | 73 | 0.589 | 0.644 | 0.767 | 0.931 | 0.866 |

## Paired matched Dice (per scan)

4-colour minus TotalSegmentator: mean +0.055. 4-colour higher on 106 scans, lower on 7, tied on 0.

| scan | reason | n_gt | 4-colour Dice | TotalSegmentator Dice | level Dice | 4-colour clean | TotalSegmentator clean |
|---|---|---|---|---|---|---|---|
| sub-verse053 | test19 | 4 | 0.675 | 0.939 | 0.939 | 0.50 | 1.00 |
| sub-verse650_dir-iso | test20 | 7 | 0.779 | 0.942 | 0.666 | 0.57 | 1.00 |
| sub-verse648_dir-iso | test20 | 9 | 0.885 | 0.960 | 0.960 | 0.78 | 1.00 |
| sub-gl216_dir-ax | test20 | 7 | 0.880 | 0.933 | 0.933 | 0.71 | 1.00 |
| sub-gl428_dir-ax | test20 | 11 | 0.851 | 0.896 | 0.896 | 0.73 | 0.82 |
| sub-verse020 | test19 | 17 | 0.908 | 0.928 | 0.928 | 0.65 | 1.00 |
| sub-verse236 | test19 | 21 | 0.927 | 0.944 | 0.944 | 0.81 | 1.00 |
| sub-verse809_dir-iso | test20 | 22 | 0.979 | 0.970 | 0.970 | 1.00 | 1.00 |
| sub-verse260 | test19 | 16 | 0.994 | 0.851 | 0.625 | 1.00 | 0.75 |
| sub-verse751_dir-sag | test20 | 11 | 0.998 | 0.843 | 0.760 | 1.00 | 0.82 |
| sub-verse810_dir-iso | test20 | 9 | 0.998 | 0.829 | 0.610 | 1.00 | 0.78 |
| sub-verse604_dir-iso | test20 | 9 | 0.999 | 0.799 | 0.450 | 1.00 | 0.56 |
| sub-verse597_dir-iso | test20 | 8 | 0.999 | 0.794 | 0.706 | 1.00 | 0.75 |
| sub-verse590_dir-iso | test20 | 8 | 0.999 | 0.753 | 0.577 | 1.00 | 0.50 |
| sub-verse083 | test19 | 6 | 0.993 | 0.716 | 0.267 | 1.00 | 0.67 |
| sub-verse085 | test19 | 5 | 0.990 | 0.696 | 0.635 | 1.00 | 0.40 |

Largest matched-Dice gaps, lowest first and then highest (at most eight each). Every scan is in comparison.csv.
