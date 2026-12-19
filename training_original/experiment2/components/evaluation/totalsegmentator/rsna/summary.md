# zero-shot TotalSegmentator + part rules: RSNA2022 (external test set)

87 of 87 scans. input = CT (/home/rindoan/Documents/PhD/Data/binary/ts_labels); every TotalSegmentator vertebra split by prepare/components.py. Scored at 0.7 mm on the voxels that are not ignore (255) in the ground-truth component mask. Dice per scan, mean over the scans (a part only over the scans that have it); fp = bone predicted on ground-truth background, ignore = bone predicted on ignore voxels (C1, C2, sacrum, cut / dropped / unannotated vertebrae: free), unsplit = bone without a part.

## Per scan

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml | ignore ml | unsplit ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 87 | 0.936 | 0.907 | 0.866 | 0.903 | 0.922 | 0.916 | 0.071 | 8.2 | 52.9 | 1.3 |

## Confusion (all scans, share of each ground-truth class; voxels in brackets)

| ground truth \ predicted | background | body | arch | spinous | unsplit |
|---|---|---|---|---|---|
| background (354962219) | 0.9942 | 0.0016 | 0.0029 | 0.0004 | 0.0009 |
| body (10035800) | 0.0475 | 0.9401 | 0.0124 | 0.0000 | 0.0000 |
| arch (13295504) | 0.0787 | 0.0065 | 0.9118 | 0.0029 | 0.0001 |
| spinous (1783968) | 0.1208 | 0.0000 | 0.0408 | 0.8384 | 0.0000 |

Overall: dice_body 0.9372, dice_arch 0.9096, dice_spinous 0.8685, dice_bone 0.9246, part_accuracy 0.9179, dice_mean 0.9051

## Per vertebra (kept ground-truth vertebrae)

| vertebrae | n | correct share | missed | unsplit | body recall | arch recall | spinous recall |
|---|---|---|---|---|---|---|---|
| all | 560 | 0.914 | 0.073 | 0.000 | 0.937 | 0.907 | 0.831 |
| cervical | 430 | 0.909 | 0.077 | 0.000 | 0.934 | 0.901 | 0.825 |
| thoracic | 130 | 0.932 | 0.058 | 0.000 | 0.949 | 0.927 | 0.850 |
| lumbar | 0 | | | | | | |

| level | n | correct share | missed | unsplit | body recall | arch recall | spinous recall |
|---|---|---|---|---|---|---|---|
| C3 | 86 | 0.917 | 0.071 | 0.000 | 0.937 | 0.910 | 0.837 |
| C4 | 85 | 0.904 | 0.084 | 0.000 | 0.933 | 0.892 | 0.821 |
| C5 | 87 | 0.909 | 0.079 | 0.000 | 0.940 | 0.898 | 0.796 |
| C6 | 87 | 0.903 | 0.080 | 0.000 | 0.931 | 0.893 | 0.821 |
| C7 | 85 | 0.911 | 0.073 | 0.000 | 0.927 | 0.912 | 0.850 |
| T1 | 74 | 0.937 | 0.052 | 0.000 | 0.952 | 0.936 | 0.863 |
| T2 | 38 | 0.929 | 0.062 | 0.000 | 0.949 | 0.921 | 0.847 |
| T3 | 16 | 0.914 | 0.076 | 0.001 | 0.934 | 0.905 | 0.802 |
| T4 | 2 | 0.928 | 0.063 | 0.000 | 0.954 | 0.913 | 0.831 |

## Worst scans (mean part Dice)

| scan | FOV | vertebrae | body | arch | spinous | bone | missed | fp ml | unsplit ml |
|---|---|---|---|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.6125 | C | 5 | 0.902 | 0.844 | 0.817 | 0.886 | 0.104 | 7.2 | 2.2 |
| 1.2.826.0.1.3680043.25704 | C | 5 | 0.914 | 0.868 | 0.817 | 0.880 | 0.112 | 5.2 | 1.2 |
| 1.2.826.0.1.3680043.23904 | C | 8 | 0.914 | 0.867 | 0.839 | 0.913 | 0.079 | 11.9 | 1.5 |
| 1.2.826.0.1.3680043.6078 | C | 6 | 0.926 | 0.869 | 0.839 | 0.894 | 0.101 | 9.4 | 1.7 |
| 1.2.826.0.1.3680043.26990 | C | 7 | 0.934 | 0.891 | 0.816 | 0.921 | 0.083 | 6.7 | 0.6 |
| 1.2.826.0.1.3680043.780 | C | 5 | 0.921 | 0.891 | 0.840 | 0.899 | 0.071 | 8.1 | 2.2 |
| 1.2.826.0.1.3680043.32590 | C | 5 | 0.919 | 0.896 | 0.838 | 0.903 | 0.075 | 10.4 | 3.1 |
| 1.2.826.0.1.3680043.3168 | C | 4 | 0.927 | 0.884 | 0.850 | 0.903 | 0.079 | 5.7 | 0.6 |
| 1.2.826.0.1.3680043.9926 | C | 5 | 0.922 | 0.886 | 0.854 | 0.910 | 0.090 | 7.4 | 1.0 |
| 1.2.826.0.1.3680043.28327 | C | 6 | 0.921 | 0.887 | 0.856 | 0.912 | 0.078 | 10.9 | 0.7 |
| 1.2.826.0.1.3680043.30067 | C | 6 | 0.936 | 0.891 | 0.843 | 0.920 | 0.067 | 7.5 | 0.8 |
| 1.2.826.0.1.3680043.30487 | C | 8 | 0.929 | 0.893 | 0.856 | 0.915 | 0.092 | 5.5 | 0.7 |
| 1.2.826.0.1.3680043.15206 | C | 6 | 0.917 | 0.895 | 0.866 | 0.899 | 0.072 | 11.8 | 3.6 |
| 1.2.826.0.1.3680043.26498 | C | 8 | 0.928 | 0.918 | 0.834 | 0.927 | 0.058 | 18.5 | 1.7 |
| 1.2.826.0.1.3680043.8884 | C | 6 | 0.932 | 0.899 | 0.849 | 0.906 | 0.068 | 10.4 | 3.9 |
