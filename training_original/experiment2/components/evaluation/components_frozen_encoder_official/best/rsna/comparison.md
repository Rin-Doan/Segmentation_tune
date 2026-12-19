# components vs zero-shot TotalSegmentator + part rules: RSNA2022 (external test set)

87 of 87 scans scored for both. components run components_frozen_encoder_official, checkpoint best (epoch 100), tta True, input = whole CT. TotalSegmentator input = CT (/home/rindoan/Documents/PhD/Data/binary/ts_labels), its vertebrae split into body / arch / spinous by the rules that made the ground truth (prepare/components.py); 185 of its 932 vertebrae could not be split (unsplit = bone of no part). Scored at 0.7 mm on the voxels that are not ignore (255) in the ground-truth component mask; Dice per scan, mean over the scans.

## Per scan

| model | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml | ignore ml | unsplit ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| components | 87 | 0.926 | 0.892 | 0.848 | 0.889 | 0.922 | 0.910 | 0.071 | 8.4 | 24.4 | 0.0 |
| TotalSegmentator | 87 | 0.936 | 0.907 | 0.866 | 0.903 | 0.922 | 0.916 | 0.071 | 8.2 | 52.9 | 1.3 |

## All voxels pooled

| model | body | arch | spinous | mean part | bone | part accuracy |
|---|---|---|---|---|---|---|
| components | 0.9266 | 0.8949 | 0.8498 | 0.8904 | 0.9237 | 0.9115 |
| TotalSegmentator | 0.9372 | 0.9096 | 0.8685 | 0.9051 | 0.9246 | 0.9179 |

Confusion, components (share of each ground-truth class; voxels in brackets)

| ground truth \ predicted | background | body | arch | spinous | unsplit |
|---|---|---|---|---|---|
| background (354825259) | 0.9940 | 0.0018 | 0.0037 | 0.0004 | 0.0000 |
| body (10035800) | 0.0508 | 0.9371 | 0.0121 | 0.0000 | 0.0000 |
| arch (13295504) | 0.0764 | 0.0160 | 0.9041 | 0.0035 | 0.0000 |
| spinous (1783968) | 0.1198 | 0.0000 | 0.0583 | 0.8219 | 0.0000 |

Confusion, TotalSegmentator (share of each ground-truth class; voxels in brackets)

| ground truth \ predicted | background | body | arch | spinous | unsplit |
|---|---|---|---|---|---|
| background (354962219) | 0.9942 | 0.0016 | 0.0029 | 0.0004 | 0.0009 |
| body (10035800) | 0.0475 | 0.9401 | 0.0124 | 0.0000 | 0.0000 |
| arch (13295504) | 0.0787 | 0.0065 | 0.9118 | 0.0029 | 0.0001 |
| spinous (1783968) | 0.1208 | 0.0000 | 0.0408 | 0.8384 | 0.0000 |

## Per vertebra (kept ground-truth vertebrae)

| model, vertebrae | n | correct share | missed | unsplit | body recall | arch recall | spinous recall |
|---|---|---|---|---|---|---|---|
| components, all | 560 | 0.908 | 0.073 | 0.000 | 0.931 | 0.901 | 0.813 |
| components, cervical | 430 | 0.901 | 0.078 | 0.000 | 0.925 | 0.895 | 0.809 |
| components, thoracic | 130 | 0.928 | 0.058 | 0.000 | 0.949 | 0.922 | 0.827 |
| components, lumbar | 0 | | | | | | |
| TotalSegmentator, all | 560 | 0.914 | 0.073 | 0.000 | 0.937 | 0.907 | 0.831 |
| TotalSegmentator, cervical | 430 | 0.909 | 0.077 | 0.000 | 0.934 | 0.901 | 0.825 |
| TotalSegmentator, thoracic | 130 | 0.932 | 0.058 | 0.000 | 0.949 | 0.927 | 0.850 |
| TotalSegmentator, lumbar | 0 | | | | | | |

## Paired mean part Dice (per scan)

components minus TotalSegmentator: mean -0.014 over 87 scans. components higher on 3 scans, lower on 84, tied on 0.

| scan | FOV | vertebrae | components | TotalSegmentator | components bone | TotalSegmentator bone | TotalSegmentator unsplit |
|---|---|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.16919 | C | 7 | 0.878 | 0.913 | 0.905 | 0.913 | C1:no_spinous T4:no_spinous |
| 1.2.826.0.1.3680043.26979 | C | 6 | 0.863 | 0.898 | 0.919 | 0.922 | C1:no_spinous T4:no_canal |
| 1.2.826.0.1.3680043.4202 | C | 7 | 0.887 | 0.919 | 0.924 | 0.928 | C1:no_spinous T4:no_canal |
| 1.2.826.0.1.3680043.1480 | C | 5 | 0.865 | 0.896 | 0.919 | 0.921 | C1:small_body T2:small_body |
| 1.2.826.0.1.3680043.1573 | C | 6 | 0.883 | 0.912 | 0.923 | 0.927 | C1:no_spinous T3:small_body |
| 1.2.826.0.1.3680043.12292 | C | 4 | 0.866 | 0.894 | 0.917 | 0.907 | C1:small_body T2:no_canal |
| 1.2.826.0.1.3680043.3376 | C | 8 | 0.888 | 0.915 | 0.941 | 0.943 | C1:no_spinous T6:no_canal |
| 1.2.826.0.1.3680043.32590 | C | 5 | 0.858 | 0.885 | 0.911 | 0.903 | C1:no_spinous T3:no_canal T4:no_canal |
| 1.2.826.0.1.3680043.26990 | C | 7 | 0.876 | 0.880 | 0.917 | 0.921 | C1:no_spinous T4:no_canal |
| 1.2.826.0.1.3680043.11988 | C | 6 | 0.915 | 0.918 | 0.934 | 0.935 | C1:small_body T3:no_canal |
| 1.2.826.0.1.3680043.14267 | C | 7 | 0.907 | 0.910 | 0.930 | 0.932 | C1:no_spinous T4:no_canal |
| 1.2.826.0.1.3680043.780 | C | 5 | 0.881 | 0.884 | 0.901 | 0.899 | C1:no_spinous T2:no_canal |
| 1.2.826.0.1.3680043.32071 | C | 6 | 0.898 | 0.901 | 0.930 | 0.929 | C1:no_spinous T3:small_body |
| 1.2.826.0.1.3680043.20647 | C | 6 | 0.896 | 0.896 | 0.927 | 0.926 | C1:no_spinous T3:no_canal |
| 1.2.826.0.1.3680043.27016 | C | 6 | 0.911 | 0.909 | 0.931 | 0.927 | C1:no_spinous T3:no_canal |
| 1.2.826.0.1.3680043.6125 | C | 5 | 0.859 | 0.854 | 0.903 | 0.886 | C1:no_spinous T1:no_canal T2:no_canal |

Largest gaps, lowest first and then highest (at most eight each). Every scan is in comparison.csv.
