# VerSe validation: TotalSegmentator fine-tune, class-agnostic labels

314 VerSe scans at 0.7 mm from /vast/s222440401/Verse_validation. Ground truth is class-agnostic, as in training: 1 = most superior vertebra with at least 300 voxels at 1.5 mm, then +1 downwards (centroid order, so T13 / label 28 stays between T12 and L1). full = whole scans; cut = the same scans ending halfway between vertebra j and j+1 (j = 1..7), 2044 scans. finetune = renumbered by centroid from the top, finetune_raw = the decoder's own numbering; zero_shot = TotalSegmentator. Failing vertebra = Dice < 0.9; sliver_dropped = scans scored without a top vertebra that is < 25% visible. Scans that failed to run: 60.

## full scans

```
              scans  dice_ordered  dice_matched  dice_fg  top_ok  failing  failing_shape  shifted  wrong_count  sliver_dropped
output                                                                                                                        
zero_shot       314        0.1945        0.9088   0.7813  0.2006     3062            566     2749          314               0
finetune        314        0.2041        0.3495   0.5731  0.2261     3141           3136      321          300               0
finetune_raw    314        0.1890        0.3495   0.5732  0.1975     3142           3136      344          300               0
```

- finetune vs zero_shot (full): ordered Dice +0.0096, better in 244, worse in 61 of 314 scans
- finetune_raw vs zero_shot (full): ordered Dice -0.0055, better in 219, worse in 80 of 314 scans
- finetune vs finetune_raw (full): ordered Dice +0.0150, better in 173, worse in 69 of 314 scans

## cut scans

```
              scans  dice_ordered  dice_matched  dice_fg  top_ok  failing  failing_shape  shifted  wrong_count  sliver_dropped
output                                                                                                                        
zero_shot      2044        0.8512        0.9035   0.7305  0.9618     3733           2654     1501         2040            1367
finetune       2044        0.2601        0.3602   0.5780  0.2779    16073          16029     1161         1864             977
finetune_raw   2044        0.2422        0.3556   0.5786  0.2334    16545          16384     1426         1889             625
```

- finetune vs zero_shot (cut): ordered Dice -0.5911, better in 84, worse in 1960 of 2044 scans
- finetune_raw vs zero_shot (cut): ordered Dice -0.6091, better in 80, worse in 1964 of 2044 scans
- finetune vs finetune_raw (cut): ordered Dice +0.0180, better in 838, worse in 666 of 2044 scans

## Ordered Dice per cut (0 = full scan)

```
output  zero_shot  finetune  finetune_raw
cut                                      
0          0.1945    0.2041        0.1890
1          0.8496    0.2143        0.1959
2          0.8470    0.2046        0.1797
3          0.8600    0.2395        0.2283
4          0.8568    0.2662        0.2496
5          0.8482    0.2643        0.2518
6          0.8315    0.3092        0.2932
7          0.8657    0.3502        0.3227
```

