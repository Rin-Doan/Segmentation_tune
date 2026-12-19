# VerSe validation: nnU-Net on the binary TotalSegmentator mask (shape only), class-agnostic labels

374 VerSe scans at 0.7 mm from /home/rindoan/Documents/PhD/Data/Verse, checkpoint /home/rindoan/Documents/PhD/Data/segmentation/experiment1/binary/checkpoint_final.pth. Input of nnunet / nnunet_raw = binary zero-shot TotalSegmentator mask (/home/rindoan/Documents/PhD/Data/segmentation/validation/zero_shot/predictions); zero_shot = TotalSegmentator on the CT. Ground truth is class-agnostic, as in training: 1 = most superior vertebra with at least 300 voxels at 1.5 mm, then +1 downwards (centroid order, so T13 / label 28 stays between T12 and L1). full = whole scans; cut = the same scans ending halfway between vertebra j and j+1 (j = 1..7), 2458 scans. nnunet = renumbered by centroid from the top, nnunet_raw = the network's own numbering. Failing vertebra = Dice < 0.9; matched = best one-to-one match (shape only); sliver_dropped = scans scored without a top vertebra that is < 25% visible; size_out = complete neighbour pairs (C3 and lower) whose ordered volumes break the size band (size_out_gt: the ground truth itself), of size_pairs. Scans that failed to run: 0.

## full scans

```
            scans  dice_ordered  dice_matched  dice_fg  top_ok  failing  failing_shape  shifted  wrong_count  sliver_dropped  size_pairs  size_out  size_out_gt
output                                                                                                                                                         
zero_shot     374        0.1934        0.9084   0.7828  0.2032     3881            711     3495          374               0        3864       582           38
nnunet        374        0.1914        0.4537   0.7771  0.2219     4256           4222     1065          351               0        3864      2822           38
nnunet_raw    374        0.1869        0.4537   0.7771  0.2139     4254           4222     1076          356               0        3864      2741           38
```

- nnunet vs zero_shot (full): ordered Dice -0.0020, better in 256, worse in 104 of 374 scans
- nnunet_raw vs zero_shot (full): ordered Dice -0.0065, better in 237, worse in 116 of 374 scans
- nnunet vs nnunet_raw (full): ordered Dice +0.0045, better in 163, worse in 104 of 374 scans

## cut scans

```
            scans  dice_ordered  dice_matched  dice_fg  top_ok  failing  failing_shape  shifted  wrong_count  sliver_dropped  size_pairs  size_out  size_out_gt
output                                                                                                                                                         
zero_shot    2458        0.8474        0.9041   0.7385  0.9642     5004           3456     2111         2454            1595       16210      1638          158
nnunet       2458        0.3635        0.5062   0.7873  0.5919    21866          21844     4015         2322             650       16210     11910          158
nnunet_raw   2458        0.3567        0.5043   0.7875  0.5342    22140          22044     4263         2357             448       16210     11472          158
```

- nnunet vs zero_shot (cut): ordered Dice -0.4839, better in 124, worse in 2334 of 2458 scans
- nnunet_raw vs zero_shot (cut): ordered Dice -0.4907, better in 119, worse in 2339 of 2458 scans
- nnunet vs nnunet_raw (cut): ordered Dice +0.0068, better in 789, worse in 789 of 2458 scans

## nnunet on full scans by number of ground-truth vertebrae

```
       scans  dice_ordered  dice_matched
n_gt                                    
<=8      113        0.1647        0.5624
9-12     111        0.4171        0.6113
13-16     36        0.0827        0.2961
>16      114        0.0325        0.2424
```

## Ordered Dice per cut (0 = full scan)

```
output  zero_shot  nnunet  nnunet_raw
cut                                  
0          0.1934  0.1914      0.1869
1          0.8503  0.3144      0.3030
2          0.8423  0.3102      0.3031
3          0.8563  0.3362      0.3323
4          0.8474  0.3477      0.3394
5          0.8395  0.3714      0.3619
6          0.8347  0.4288      0.4241
7          0.8622  0.4630      0.4611
```

