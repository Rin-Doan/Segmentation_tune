# components model: components_frozen_encoder_official, RSNA2022 (external test set)

87 of 87 scans. checkpoint best (epoch 100), tta True, input = whole CT. Scored at 0.7 mm on the voxels that are not ignore (255) in the ground-truth component mask. Dice per scan, mean over the scans (a part only over the scans that have it); fp = bone predicted on ground-truth background, ignore = bone predicted on ignore voxels (C1, C2, sacrum, cut / dropped / unannotated vertebrae: free), unsplit = bone without a part.

## Per scan

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml | ignore ml | unsplit ml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 87 | 0.926 | 0.892 | 0.848 | 0.889 | 0.922 | 0.910 | 0.071 | 8.4 | 24.4 | 0.0 |

## Confusion (all scans, share of each ground-truth class; voxels in brackets)

| ground truth \ predicted | background | body | arch | spinous | unsplit |
|---|---|---|---|---|---|
| background (354825259) | 0.9940 | 0.0018 | 0.0037 | 0.0004 | 0.0000 |
| body (10035800) | 0.0508 | 0.9371 | 0.0121 | 0.0000 | 0.0000 |
| arch (13295504) | 0.0764 | 0.0160 | 0.9041 | 0.0035 | 0.0000 |
| spinous (1783968) | 0.1198 | 0.0000 | 0.0583 | 0.8219 | 0.0000 |

Overall: dice_body 0.9266, dice_arch 0.8949, dice_spinous 0.8498, dice_bone 0.9237, part_accuracy 0.9115, dice_mean 0.8904

## Per vertebra (kept ground-truth vertebrae)

| vertebrae | n | correct share | missed | unsplit | body recall | arch recall | spinous recall |
|---|---|---|---|---|---|---|---|
| all | 560 | 0.908 | 0.073 | 0.000 | 0.931 | 0.901 | 0.813 |
| cervical | 430 | 0.901 | 0.078 | 0.000 | 0.925 | 0.895 | 0.809 |
| thoracic | 130 | 0.928 | 0.058 | 0.000 | 0.949 | 0.922 | 0.827 |
| lumbar | 0 | | | | | | |

| level | n | correct share | missed | unsplit | body recall | arch recall | spinous recall |
|---|---|---|---|---|---|---|---|
| C3 | 86 | 0.900 | 0.085 | 0.000 | 0.925 | 0.894 | 0.790 |
| C4 | 85 | 0.904 | 0.080 | 0.000 | 0.931 | 0.894 | 0.810 |
| C5 | 87 | 0.902 | 0.079 | 0.000 | 0.929 | 0.895 | 0.778 |
| C6 | 87 | 0.896 | 0.078 | 0.000 | 0.921 | 0.889 | 0.806 |
| C7 | 85 | 0.905 | 0.070 | 0.000 | 0.921 | 0.902 | 0.862 |
| T1 | 74 | 0.928 | 0.057 | 0.000 | 0.947 | 0.927 | 0.838 |
| T2 | 38 | 0.930 | 0.055 | 0.000 | 0.958 | 0.921 | 0.810 |
| T3 | 16 | 0.919 | 0.065 | 0.000 | 0.936 | 0.905 | 0.816 |
| T4 | 2 | 0.931 | 0.051 | 0.000 | 0.968 | 0.903 | 0.855 |

## Worst scans (mean part Dice)

| scan | FOV | vertebrae | body | arch | spinous | bone | missed | fp ml | unsplit ml |
|---|---|---|---|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.25704 | C | 5 | 0.895 | 0.851 | 0.791 | 0.885 | 0.116 | 4.5 | 0.0 |
| 1.2.826.0.1.3680043.32590 | C | 5 | 0.885 | 0.858 | 0.830 | 0.911 | 0.065 | 9.9 | 0.0 |
| 1.2.826.0.1.3680043.6125 | C | 5 | 0.917 | 0.858 | 0.802 | 0.903 | 0.085 | 6.4 | 0.0 |
| 1.2.826.0.1.3680043.26979 | C | 6 | 0.926 | 0.883 | 0.781 | 0.919 | 0.064 | 8.6 | 0.0 |
| 1.2.826.0.1.3680043.23904 | C | 8 | 0.908 | 0.854 | 0.829 | 0.914 | 0.090 | 10.0 | 0.0 |
| 1.2.826.0.1.3680043.1480 | C | 5 | 0.905 | 0.871 | 0.819 | 0.919 | 0.067 | 9.1 | 0.0 |
| 1.2.826.0.1.3680043.6078 | C | 6 | 0.920 | 0.872 | 0.806 | 0.907 | 0.091 | 8.0 | 0.0 |
| 1.2.826.0.1.3680043.12292 | C | 4 | 0.913 | 0.850 | 0.836 | 0.917 | 0.064 | 7.9 | 0.0 |
| 1.2.826.0.1.3680043.15206 | C | 6 | 0.895 | 0.852 | 0.859 | 0.894 | 0.072 | 12.7 | 0.0 |
| 1.2.826.0.1.3680043.8884 | C | 6 | 0.919 | 0.856 | 0.836 | 0.903 | 0.078 | 9.9 | 0.0 |
| 1.2.826.0.1.3680043.3168 | C | 4 | 0.917 | 0.877 | 0.819 | 0.903 | 0.077 | 5.9 | 0.0 |
| 1.2.826.0.1.3680043.30640 | C | 5 | 0.894 | 0.876 | 0.845 | 0.922 | 0.069 | 7.3 | 0.0 |
| 1.2.826.0.1.3680043.28327 | C | 6 | 0.896 | 0.874 | 0.851 | 0.906 | 0.070 | 13.4 | 0.0 |
| 1.2.826.0.1.3680043.26492 | C | 6 | 0.897 | 0.886 | 0.843 | 0.907 | 0.080 | 7.8 | 0.0 |
| 1.2.826.0.1.3680043.26498 | C | 8 | 0.908 | 0.890 | 0.828 | 0.919 | 0.068 | 19.9 | 0.0 |
