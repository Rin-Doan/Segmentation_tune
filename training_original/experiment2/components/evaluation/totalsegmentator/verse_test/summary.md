# zero-shot TotalSegmentator + part rules: VerSe test

113 of 113 scans. input = CT (/home/rindoan/Documents/PhD/Data/segmentation/validation/zero_shot/predictions); every TotalSegmentator vertebra split by prepare/components.py. Scored at 0.7 mm on the voxels that are not ignore (255) in the ground-truth component mask. Dice per scan, mean over the scans (a part only over the scans that have it); fp = bone predicted on ground-truth background, ignore = bone predicted on ignore voxels (C1, C2, sacrum, cut / dropped / unannotated vertebrae: free), unsplit = bone without a part.

## Per scan

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml | ignore ml | unsplit ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 113 | 0.933 | 0.888 | 0.843 | 0.888 | 0.934 | 0.885 | 0.083 | 18.2 | 38.3 | 7.7 |
| FOV C+T | 17 | 0.884 | 0.848 | 0.792 | 0.841 | 0.907 | 0.828 | 0.094 | 11.5 | 52.1 | 9.9 |
| FOV C+T+L | 21 | 0.949 | 0.903 | 0.848 | 0.900 | 0.943 | 0.907 | 0.073 | 28.9 | 27.6 | 7.6 |
| FOV L | 7 | 0.922 | 0.874 | 0.862 | 0.886 | 0.940 | 0.856 | 0.091 | 7.9 | 50.6 | 18.0 |
| FOV T | 2 | 0.953 | 0.917 | 0.837 | 0.902 | 0.942 | 0.920 | 0.072 | 12.4 | 53.4 | 0.1 |
| FOV T+L | 66 | 0.941 | 0.894 | 0.853 | 0.896 | 0.938 | 0.894 | 0.084 | 17.8 | 36.4 | 6.3 |

## Confusion (all scans, share of each ground-truth class; voxels in brackets)

| ground truth \ predicted | background | body | arch | spinous | unsplit |
|---|---|---|---|---|---|
| background (1971543457) | 0.9970 | 0.0013 | 0.0014 | 0.0002 | 0.0002 |
| body (94547540) | 0.0607 | 0.9183 | 0.0076 | 0.0000 | 0.0134 |
| arch (54845616) | 0.1058 | 0.0054 | 0.8669 | 0.0082 | 0.0137 |
| spinous (8427952) | 0.1414 | 0.0000 | 0.0298 | 0.8172 | 0.0115 |

Overall: dice_body 0.9428, dice_arch 0.8969, dice_spinous 0.8523, dice_bone 0.9394, part_accuracy 0.8950, dice_mean 0.8973

## Per vertebra (kept ground-truth vertebrae)

| vertebrae | n | correct share | missed | unsplit | body recall | arch recall | spinous recall |
|---|---|---|---|---|---|---|---|
| all | 1336 | 0.891 | 0.083 | 0.015 | 0.915 | 0.868 | 0.800 |
| cervical | 146 | 0.860 | 0.098 | 0.027 | 0.894 | 0.847 | 0.776 |
| thoracic | 736 | 0.894 | 0.082 | 0.014 | 0.917 | 0.873 | 0.788 |
| lumbar | 454 | 0.897 | 0.079 | 0.013 | 0.918 | 0.865 | 0.827 |

| level | n | correct share | missed | unsplit | body recall | arch recall | spinous recall |
|---|---|---|---|---|---|---|---|
| C3 | 25 | 0.892 | 0.093 | 0.000 | 0.921 | 0.879 | 0.813 |
| C4 | 26 | 0.846 | 0.104 | 0.038 | 0.885 | 0.825 | 0.765 |
| C5 | 28 | 0.824 | 0.100 | 0.061 | 0.855 | 0.812 | 0.725 |
| C6 | 30 | 0.881 | 0.100 | 0.001 | 0.923 | 0.863 | 0.784 |
| C7 | 37 | 0.859 | 0.092 | 0.031 | 0.888 | 0.853 | 0.791 |
| T1 | 51 | 0.888 | 0.078 | 0.022 | 0.904 | 0.883 | 0.830 |
| T2 | 61 | 0.885 | 0.088 | 0.015 | 0.905 | 0.876 | 0.797 |
| T3 | 55 | 0.873 | 0.098 | 0.017 | 0.896 | 0.864 | 0.766 |
| T4 | 52 | 0.880 | 0.090 | 0.019 | 0.903 | 0.870 | 0.764 |
| T5 | 50 | 0.882 | 0.087 | 0.019 | 0.911 | 0.863 | 0.754 |
| T6 | 48 | 0.882 | 0.088 | 0.018 | 0.912 | 0.861 | 0.753 |
| T7 | 50 | 0.883 | 0.085 | 0.021 | 0.910 | 0.860 | 0.761 |
| T8 | 54 | 0.898 | 0.093 | 0.000 | 0.927 | 0.869 | 0.749 |
| T9 | 67 | 0.909 | 0.081 | 0.000 | 0.931 | 0.889 | 0.784 |
| T10 | 76 | 0.903 | 0.072 | 0.016 | 0.924 | 0.879 | 0.800 |
| T11 | 84 | 0.897 | 0.072 | 0.021 | 0.916 | 0.869 | 0.812 |
| T12 | 86 | 0.918 | 0.071 | 0.001 | 0.940 | 0.883 | 0.832 |
| T13 | 2 | 0.940 | 0.048 | 0.000 | 0.963 | 0.899 | 0.834 |
| L1 | 92 | 0.920 | 0.067 | 0.004 | 0.944 | 0.888 | 0.836 |
| L2 | 90 | 0.915 | 0.069 | 0.008 | 0.941 | 0.877 | 0.828 |
| L3 | 88 | 0.927 | 0.063 | 0.001 | 0.946 | 0.901 | 0.855 |
| L4 | 87 | 0.916 | 0.066 | 0.006 | 0.941 | 0.875 | 0.844 |
| L5 | 82 | 0.830 | 0.105 | 0.048 | 0.845 | 0.806 | 0.785 |
| L6 | 15 | 0.722 | 0.231 | 0.031 | 0.731 | 0.709 | 0.724 |

## Worst scans (mean part Dice)

| scan | FOV | vertebrae | body | arch | spinous | bone | missed | fp ml | unsplit ml |
|---|---|---|---|---|---|---|---|---|---|
| sub-gl419_dir-ax | C+T | 9 | 0.508 | 0.504 | 0.512 | 0.892 | 0.073 | 20.6 | 86.5 |
| sub-verse144 | T+L | 5 | 0.827 | 0.751 | 0.690 | 0.894 | 0.124 | 18.5 | 45.0 |
| sub-verse085 | L | 5 | 0.768 | 0.715 | 0.788 | 0.952 | 0.075 | 7.0 | 120.7 |
| sub-verse070 | T+L | 9 | 0.817 | 0.780 | 0.677 | 0.854 | 0.237 | 10.8 | 22.8 |
| sub-gl492_dir-ax | C+T | 7 | 0.843 | 0.798 | 0.694 | 0.873 | 0.117 | 14.4 | 12.3 |
| sub-verse650_dir-iso | C+T | 7 | 0.852 | 0.766 | 0.720 | 0.898 | 0.064 | 15.0 | 21.3 |
| sub-verse217 | C+T | 6 | 0.842 | 0.798 | 0.730 | 0.903 | 0.123 | 5.5 | 11.7 |
| sub-verse578_dir-iso | T+L | 10 | 0.821 | 0.765 | 0.810 | 0.896 | 0.160 | 17.1 | 67.0 |
| sub-verse647_dir-sag | C+T | 7 | 0.914 | 0.835 | 0.716 | 0.913 | 0.099 | 6.1 | 6.5 |
| sub-verse540_dir-iso | T+L | 18 | 0.849 | 0.835 | 0.804 | 0.914 | 0.138 | 16.2 | 61.5 |
| sub-verse040 | T+L | 9 | 0.877 | 0.815 | 0.812 | 0.910 | 0.129 | 17.2 | 45.2 |
| sub-verse417_split-verse278 | T+L | 7 | 0.867 | 0.809 | 0.839 | 0.855 | 0.237 | 7.3 | 0.4 |
| sub-verse414_split-verse241 | C+T | 7 | 0.912 | 0.877 | 0.763 | 0.898 | 0.138 | 6.3 | 0.9 |
| sub-verse768_dir-ax | T+L | 11 | 0.902 | 0.836 | 0.820 | 0.919 | 0.124 | 19.2 | 0.5 |
| sub-verse648_dir-iso | C+T | 9 | 0.897 | 0.857 | 0.812 | 0.903 | 0.072 | 14.4 | 11.1 |
