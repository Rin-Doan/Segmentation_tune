# components vs zero-shot TotalSegmentator + part rules: VerSe test

113 of 113 scans scored for both. components run components_frozen_encoder_official, checkpoint best (epoch 100), tta True, input = whole CT. TotalSegmentator input = CT (/home/rindoan/Documents/PhD/Data/segmentation/validation/zero_shot/predictions), its vertebrae split into body / arch / spinous by the rules that made the ground truth (prepare/components.py); 201 of its 1630 vertebrae could not be split (unsplit = bone of no part). Scored at 0.7 mm on the voxels that are not ignore (255) in the ground-truth component mask; Dice per scan, mean over the scans.

## Per scan

| model | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml | ignore ml | unsplit ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| components | 113 | 0.947 | 0.903 | 0.850 | 0.900 | 0.938 | 0.919 | 0.069 | 23.7 | 93.7 | 0.0 |
| TotalSegmentator | 113 | 0.933 | 0.888 | 0.843 | 0.888 | 0.934 | 0.885 | 0.083 | 18.2 | 38.3 | 7.7 |
| components, FOV C+T | 17 | 0.915 | 0.878 | 0.828 | 0.874 | 0.911 | 0.889 | 0.091 | 11.1 | 23.9 | 0.0 |
| TotalSegmentator, FOV C+T | 17 | 0.884 | 0.848 | 0.792 | 0.841 | 0.907 | 0.828 | 0.094 | 11.5 | 52.1 | 9.9 |
| components, FOV C+T+L | 21 | 0.953 | 0.909 | 0.857 | 0.906 | 0.943 | 0.928 | 0.061 | 38.4 | 97.6 | 0.0 |
| TotalSegmentator, FOV C+T+L | 21 | 0.949 | 0.903 | 0.848 | 0.900 | 0.943 | 0.907 | 0.073 | 28.9 | 27.6 | 7.6 |
| components, FOV L | 7 | 0.953 | 0.902 | 0.857 | 0.904 | 0.942 | 0.909 | 0.080 | 10.1 | 106.4 | 0.0 |
| TotalSegmentator, FOV L | 7 | 0.922 | 0.874 | 0.862 | 0.886 | 0.940 | 0.856 | 0.091 | 7.9 | 50.6 | 18.0 |
| components, FOV T | 2 | 0.950 | 0.916 | 0.839 | 0.902 | 0.940 | 0.925 | 0.067 | 14.9 | 53.1 | 0.0 |
| TotalSegmentator, FOV T | 2 | 0.953 | 0.917 | 0.837 | 0.902 | 0.942 | 0.920 | 0.072 | 12.4 | 53.4 | 0.1 |
| components, FOV T+L | 66 | 0.952 | 0.907 | 0.853 | 0.904 | 0.943 | 0.925 | 0.064 | 24.0 | 110.4 | 0.0 |
| TotalSegmentator, FOV T+L | 66 | 0.941 | 0.894 | 0.853 | 0.896 | 0.938 | 0.894 | 0.084 | 17.8 | 36.4 | 6.3 |

## All voxels pooled

| model | body | arch | spinous | mean part | bone | part accuracy |
|---|---|---|---|---|---|---|
| components | 0.9521 | 0.9074 | 0.8574 | 0.9057 | 0.9427 | 0.9248 |
| TotalSegmentator | 0.9428 | 0.8969 | 0.8523 | 0.8973 | 0.9394 | 0.8950 |

Confusion, components (share of each ground-truth class; voxels in brackets)

| ground truth \ predicted | background | body | arch | spinous | unsplit |
|---|---|---|---|---|---|
| background (2255037213) | 0.9965 | 0.0015 | 0.0017 | 0.0003 | 0.0000 |
| body (94547540) | 0.0489 | 0.9467 | 0.0044 | 0.0000 | 0.0000 |
| arch (54845616) | 0.0818 | 0.0114 | 0.9002 | 0.0067 | 0.0000 |
| spinous (8427952) | 0.1227 | 0.0000 | 0.0392 | 0.8381 | 0.0000 |

Confusion, TotalSegmentator (share of each ground-truth class; voxels in brackets)

| ground truth \ predicted | background | body | arch | spinous | unsplit |
|---|---|---|---|---|---|
| background (1971543457) | 0.9970 | 0.0013 | 0.0014 | 0.0002 | 0.0002 |
| body (94547540) | 0.0607 | 0.9183 | 0.0076 | 0.0000 | 0.0134 |
| arch (54845616) | 0.1058 | 0.0054 | 0.8669 | 0.0082 | 0.0137 |
| spinous (8427952) | 0.1414 | 0.0000 | 0.0298 | 0.8172 | 0.0115 |

## Per vertebra (kept ground-truth vertebrae)

| model, vertebrae | n | correct share | missed | unsplit | body recall | arch recall | spinous recall |
|---|---|---|---|---|---|---|---|
| components, all | 1336 | 0.918 | 0.070 | 0.000 | 0.942 | 0.897 | 0.822 |
| components, cervical | 146 | 0.881 | 0.096 | 0.000 | 0.915 | 0.865 | 0.808 |
| components, thoracic | 736 | 0.917 | 0.071 | 0.000 | 0.942 | 0.898 | 0.803 |
| components, lumbar | 454 | 0.932 | 0.058 | 0.000 | 0.950 | 0.907 | 0.856 |
| TotalSegmentator, all | 1336 | 0.891 | 0.083 | 0.015 | 0.915 | 0.868 | 0.800 |
| TotalSegmentator, cervical | 146 | 0.860 | 0.098 | 0.027 | 0.894 | 0.847 | 0.776 |
| TotalSegmentator, thoracic | 736 | 0.894 | 0.082 | 0.014 | 0.917 | 0.873 | 0.788 |
| TotalSegmentator, lumbar | 454 | 0.897 | 0.079 | 0.013 | 0.918 | 0.865 | 0.827 |

## Paired mean part Dice (per scan)

components minus TotalSegmentator: mean +0.012 over 113 scans. components higher on 55 scans, lower on 57, tied on 1.

| scan | FOV | vertebrae | components | TotalSegmentator | components bone | TotalSegmentator bone | TotalSegmentator unsplit |
|---|---|---|---|---|---|---|---|
| sub-verse617_dir-iso | T+L | 7 | 0.905 | 0.930 | 0.953 | 0.955 | T8:no_canal |
| sub-verse054 | L | 5 | 0.887 | 0.911 | 0.940 | 0.941 | T11:no_canal |
| sub-verse053 | L | 4 | 0.878 | 0.899 | 0.917 | 0.921 | T11:no_canal L4:small_spinous |
| sub-verse131 | T+L | 7 | 0.892 | 0.912 | 0.938 | 0.943 | T9:no_canal |
| sub-gl428_dir-ax | C+T | 11 | 0.860 | 0.879 | 0.909 | 0.908 | C1:no_spinous T8:no_canal |
| sub-verse801_dir-iso | T+L | 7 | 0.912 | 0.931 | 0.950 | 0.952 | T9:no_canal |
| sub-verse502_dir-iso | T+L | 17 | 0.869 | 0.887 | 0.921 | 0.925 | C7:no_canal |
| sub-verse143 | L | 5 | 0.909 | 0.926 | 0.941 | 0.943 | T11:no_canal |
| sub-gl492_dir-ax | C+T | 7 | 0.846 | 0.779 | 0.884 | 0.873 | C1:no_spinous C5:no_spinous C6:no_spinous T5:no_spinous T6:no_spinous |
| sub-verse768_dir-ax | T+L | 11 | 0.921 | 0.853 | 0.953 | 0.919 | T4:no_canal T5:no_canal |
| sub-verse540_dir-iso | T+L | 18 | 0.900 | 0.829 | 0.947 | 0.914 | L5:small_spinous |
| sub-verse650_dir-iso | C+T | 7 | 0.868 | 0.779 | 0.906 | 0.898 | C1:no_spinous C7:no_spinous T1:no_canal T5:small_spinous T6:no_canal |
| sub-verse578_dir-iso | T+L | 10 | 0.912 | 0.799 | 0.955 | 0.896 | T7:no_canal L5:small_spinous |
| sub-verse070 | T+L | 9 | 0.899 | 0.758 | 0.939 | 0.854 | T6:no_canal T7:no_canal L3:no_spinous |
| sub-verse085 | L | 5 | 0.921 | 0.757 | 0.953 | 0.952 | T12:no_canal L4:no_spinous |
| sub-gl419_dir-ax | C+T | 9 | 0.853 | 0.508 | 0.889 | 0.892 | C1:no_spinous T1:no_canal T2:no_canal T3:no_canal T4:no_canal T5:no_canal T6:no_canal |

Largest gaps, lowest first and then highest (at most eight each). Every scan is in comparison.csv.
