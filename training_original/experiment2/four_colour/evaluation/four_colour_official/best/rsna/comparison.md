# 4-colour vs zero-shot TotalSegmentator: RSNA2022 (external test set)

87 of 87 scans scored for both. 4-colour run four_colour_official, checkpoint best (epoch 60), tta True, input = ground-truth component mask. TotalSegmentator input = CT (/home/rindoan/Documents/PhD/Data/binary/ts_labels).

Shared scores use the kept body / arch / spinous voxels only. clean / split / merged / matched Dice ignore level names. level Dice is TotalSegmentator's own label against the ground-truth level on those voxels; the 4-colour model does not predict a level, so that column is empty for it. order ok for TotalSegmentator means those matched labels increase down the spine, so a uniform naming shift still passes. order ok for 4-colour means the pieces numbered from the top stay in that order.

## Per vertebra

| model | vertebrae | n | clean | split | merged | matched Dice | level Dice | main share |
|---|---|---|---|---|---|---|---|---|
| 4-colour | all | 560 | 0.980 | 0.009 | 0.009 | 0.982 |  | 0.984 |
| 4-colour | cervical | 430 | 0.979 | 0.012 | 0.007 | 0.981 |  | 0.981 |
| 4-colour | thoracic | 130 | 0.985 | 0.000 | 0.015 | 0.986 |  | 0.993 |
| 4-colour | lumbar | 0 | | | | | | |
| TotalSegmentator | all | 560 | 0.996 | 0.000 | 0.000 | 0.953 | 0.953 | 0.918 |
| TotalSegmentator | cervical | 430 | 0.995 | 0.000 | 0.000 | 0.949 | 0.949 | 0.912 |
| TotalSegmentator | thoracic | 130 | 1.000 | 0.000 | 0.000 | 0.965 | 0.965 | 0.937 |
| TotalSegmentator | lumbar | 0 | | | | | | |

## Per scan

| model | scans | n | all clean | count ok | order ok | matched Dice | level Dice |
|---|---|---|---|---|---|---|---|
| 4-colour | all | 87 | 0.943 | 0.931 | 0.989 | 0.982 |  |
| TotalSegmentator | all | 87 | 0.977 | 0.989 | 1.000 | 0.952 | 0.952 |

## Paired matched Dice (per scan)

4-colour minus TotalSegmentator: mean +0.030. 4-colour higher on 83 scans, lower on 4, tied on 0.

| scan | reason | n_gt | 4-colour Dice | TotalSegmentator Dice | level Dice | 4-colour clean | TotalSegmentator clean |
|---|---|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.26990 |  | 7 | 0.751 | 0.935 | 0.935 | 0.43 | 1.00 |
| 1.2.826.0.1.3680043.32436 |  | 7 | 0.879 | 0.926 | 0.926 | 0.57 | 1.00 |
| 1.2.826.0.1.3680043.27752 |  | 8 | 0.945 | 0.959 | 0.959 | 0.75 | 1.00 |
| 1.2.826.0.1.3680043.20120 |  | 6 | 0.963 | 0.966 | 0.966 | 0.83 | 1.00 |
| 1.2.826.0.1.3680043.16092 |  | 6 | 0.953 | 0.952 | 0.952 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.18906 |  | 6 | 0.967 | 0.960 | 0.960 | 0.83 | 1.00 |
| 1.2.826.0.1.3680043.26498 |  | 8 | 0.940 | 0.926 | 0.926 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.32071 |  | 6 | 0.960 | 0.944 | 0.944 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.24891 |  | 7 | 0.991 | 0.944 | 0.944 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.30487 |  | 8 | 0.993 | 0.946 | 0.946 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.26492 |  | 6 | 0.995 | 0.948 | 0.948 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.30640 |  | 5 | 0.966 | 0.919 | 0.919 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.3992 |  | 6 | 0.990 | 0.937 | 0.937 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.25704 |  | 5 | 0.996 | 0.936 | 0.936 | 1.00 | 1.00 |
| 1.2.826.0.1.3680043.6125 |  | 5 | 0.950 | 0.884 | 0.884 | 1.00 | 0.80 |
| 1.2.826.0.1.3680043.6078 |  | 6 | 0.967 | 0.896 | 0.896 | 1.00 | 0.83 |

Largest matched-Dice gaps, lowest first and then highest (at most eight each). Every scan is in comparison.csv.
