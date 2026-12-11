# VerSe validation: nnU-Net, class-agnostic labels

318 VerSe scans at 0.7 mm from /vast/s222440401/Verse_validation. Ground truth is class-agnostic, as in training: 1 = most superior vertebra with at least 300 voxels at 1.5 mm, then +1 downwards (centroid order, so T13 / label 28 stays between T12 and L1). full = whole scans; cut = the same scans ending halfway between vertebra j and j+1 (j = 1..7), 2072 scans. nnunet = renumbered by centroid from the top, nnunet_raw = the network's own numbering; zero_shot = TotalSegmentator. Failing vertebra = Dice < 0.9; sliver_dropped = scans scored without a top vertebra that is < 25% visible. Scans that failed to run: 56.

## full scans

```
            scans  dice_ordered  dice_matched  dice_fg  top_ok  failing  failing_shape  shifted  wrong_count  sliver_dropped
output                                                                                                                      
zero_shot     318        0.1970        0.9081   0.7810  0.2044     3099            585     2774          318               0
nnunet        318        0.1939        0.3265   0.4670  0.2516     3240           3229      371          291               0
nnunet_raw    318        0.1812        0.3266   0.4671  0.2075     3245           3229      406          294               0
```

- nnunet vs zero_shot (full): ordered Dice -0.0032, better in 208, worse in 94 of 318 scans
- nnunet_raw vs zero_shot (full): ordered Dice -0.0159, better in 146, worse in 124 of 318 scans
- nnunet vs nnunet_raw (full): ordered Dice +0.0127, better in 167, worse in 56 of 318 scans

## cut scans

```
            scans  dice_ordered  dice_matched  dice_fg  top_ok  failing  failing_shape  shifted  wrong_count  sliver_dropped
output                                                                                                                      
zero_shot    2072        0.8471        0.9026   0.7303  0.9624     3994           2796     1655         2068            1363
nnunet       2072        0.2512        0.3419   0.4583  0.2688    16230          16214     1323         1918             844
nnunet_raw   2072        0.2230        0.3401   0.4587  0.2423    16553          16442     1594         1943             616
```

- nnunet vs zero_shot (cut): ordered Dice -0.5959, better in 95, worse in 1976 of 2072 scans
- nnunet_raw vs zero_shot (cut): ordered Dice -0.6241, better in 89, worse in 1980 of 2072 scans
- nnunet vs nnunet_raw (cut): ordered Dice +0.0282, better in 737, worse in 749 of 2072 scans

## Ordered Dice per cut (0 = full scan)

```
output  zero_shot  nnunet  nnunet_raw
cut                                  
0          0.1970  0.1939      0.1812
1          0.8460  0.2100      0.1879
2          0.8414  0.2193      0.2015
3          0.8563  0.2592      0.2434
4          0.8523  0.2670      0.2415
5          0.8449  0.2616      0.2235
6          0.8278  0.2756      0.2317
7          0.8617  0.2755      0.2361
```

