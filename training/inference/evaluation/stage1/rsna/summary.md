# Stage 1, CT -> components -> 4-colour vertebrae: RSNA2022 (external test set)

87 of 87 studies. components run components checkpoint best (epoch 80) -> four_colour run four_colour checkpoint best (epoch 100), mirror tta True, GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds)

| step | mean | sd | median | p90 | max | share of the total |
|---|---|---|---|---|---|---|
| read the CT | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1% |
| components: resample to 1.5 mm + normalise (CPU) | 0.7 | 0.4 | 0.5 | 1.1 | 2.8 | 44% |
| components: network (sliding window, mirror tta) | 0.6 | 0.6 | 0.3 | 1.2 | 3.9 | 37% |
| components: probabilities back to 0.7 mm | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0% |
| 4-colour: crop + 1.5 mm part fractions | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0% |
| 4-colour: network (windows along the spine, mirror tta) | 0.1 | 0.0 | 0.1 | 0.1 | 0.2 | 7% |
| 4-colour: colours at 0.7 mm -> vertebrae | 0.2 | 0.0 | 0.1 | 0.2 | 0.3 | 10% |
| **total inference** | 1.5 | 1.0 | 1.1 | 2.7 | 7.2 | 100% |

Total = CT file to vertebra mask in memory, the GPU synchronised at every step. Not in it: writing the two NIfTI masks (0.1 s per study) and the scoring (0.2 s). Study size at 0.7 mm: median 17 M voxels (largest 91 M). One study after another; both networks warmed up first.

## Vertebra separation: kept ground-truth vertebrae (as four_colour/test.py)

Scored on the body / arch / spinous voxels of the ground-truth component mask (C1, C2, cut / unannotated vertebrae are 255 there, not scored). clean = one predicted vertebra holds >= 80 % of the ground-truth vertebra and not >= 20 % of another; split = >= 2 predicted vertebrae hold >= 20 % of it; merged = its main predicted vertebra holds >= 20 % of another; matched Dice = Hungarian pairing; main share = share of it in its main predicted vertebra. No level names.

| model | vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 560 | 0.925 | 0.025 | 0.052 | 0.921 | 0.899 |
| stage 1 (CT) | cervical | 430 | 0.916 | 0.026 | 0.056 | 0.914 | 0.893 |
| stage 1 (CT) | thoracic | 130 | 0.954 | 0.023 | 0.038 | 0.943 | 0.919 |
| stage 1 (CT) | lumbar | 0 | | | | | |

| model | scans | n | all clean | count ok | order ok | matched Dice |
|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 87 | 0.828 | 0.862 | 0.897 | 0.920 |

Reference rows (4-colour on ground-truth components, zero-shot TotalSegmentator on the same scans) appear here once four_colour/test.py has run; then `uv run stage1.py -s --summary-only`.

## Whole vertebrae: every ground-truth vertebra, all its voxels

C1, C2 and cut vertebrae included. Hungarian pairing on Dice with the predicted vertebrae; detected = matched Dice >= 0.5; extra = predicted vertebrae without a match. Predicted bone on unannotated bone (ground-truth component 255 without a level: the sacrum, vertebrae the ground truth left out) is free, and a predicted vertebra mostly there is not counted.

| vertebrae | n | matched Dice | detected |
|---|---|---|---|
| all | 829 | 0.670 | 0.741 |
| cervical | 609 | 0.628 | 0.701 |
| thoracic | 220 | 0.786 | 0.850 |
| lumbar | 0 | | |

| level | n | matched Dice | detected |
|---|---|---|---|
| C1 | 87 | 0.000 | 0.000 |
| C2 | 87 | 0.032 | 0.000 |
| C3 | 87 | 0.867 | 0.977 |
| C4 | 87 | 0.856 | 0.977 |
| C5 | 87 | 0.856 | 0.966 |
| C6 | 87 | 0.880 | 0.989 |
| C7 | 87 | 0.907 | 1.000 |
| T1 | 87 | 0.883 | 0.966 |
| T2 | 79 | 0.750 | 0.810 |
| T3 | 50 | 0.666 | 0.700 |
| T4 | 4 | 0.849 | 1.000 |

| scans | n | count ok | matched Dice | detected | extra vertebrae per scan | scans with extra | bone on GT background (ml) | GT vertebra missed (ml) |
|---|---|---|---|---|---|---|---|---|
| all | 87 | 0.126 | 0.669 | 0.739 | 1.16 | 46 | 8.3 | 38.9 |

## Components stage: part mask vs the ground-truth component mask

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml |
|---|---|---|---|---|---|---|---|---|---|
| all | 87 | 0.927 | 0.894 | 0.851 | 0.891 | 0.922 | 0.911 | 0.071 | 8.3 |

## Worst scans (share of clean kept vertebrae)

| scan | FOV | kept | predicted | clean | matched Dice | whole Dice | extra | parts Dice | seconds |
|---|---|---|---|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.21321 | C | 7 | 10 | 0.29 | 0.705 | 0.570 | 4 | 0.893 | 1 |
| 1.2.826.0.1.3680043.3992 | C | 6 | 6 | 0.33 | 0.657 | 0.474 | 1 | 0.891 | 1 |
| 1.2.826.0.1.3680043.16092 | C | 6 | 8 | 0.33 | 0.825 | 0.640 | 1 | 0.886 | 1 |
| 1.2.826.0.1.3680043.6125 | C | 5 | 5 | 0.40 | 0.816 | 0.490 | 5 | 0.857 | 1 |
| 1.2.826.0.1.3680043.5783 | C | 5 | 4 | 0.40 | 0.692 | 0.540 | 4 | 0.876 | 2 |
| 1.2.826.0.1.3680043.24140 | C | 7 | 8 | 0.43 | 0.739 | 0.592 | 3 | 0.884 | 1 |
| 1.2.826.0.1.3680043.32436 | C | 7 | 6 | 0.43 | 0.727 | 0.619 | 3 | 0.893 | 1 |
| 1.2.826.0.1.3680043.2243 | C | 7 | 8 | 0.57 | 0.749 | 0.600 | 3 | 0.920 | 2 |
| 1.2.826.0.1.3680043.10633 | C | 7 | 7 | 0.57 | 0.876 | 0.681 | 0 | 0.899 | 1 |
| 1.2.826.0.1.3680043.26979 | C | 6 | 5 | 0.67 | 0.732 | 0.518 | 2 | 0.861 | 1 |
| 1.2.826.0.1.3680043.26990 | C | 7 | 8 | 0.71 | 0.829 | 0.548 | 3 | 0.871 | 1 |
| 1.2.826.0.1.3680043.24617 | C | 9 | 9 | 0.78 | 0.862 | 0.680 | 4 | 0.900 | 1 |
| 1.2.826.0.1.3680043.6078 | C | 6 | 6 | 0.83 | 0.902 | 0.611 | 1 | 0.877 | 1 |
| 1.2.826.0.1.3680043.32071 | C | 6 | 6 | 0.83 | 0.902 | 0.615 | 0 | 0.891 | 1 |
| 1.2.826.0.1.3680043.23904 | C | 8 | 9 | 0.88 | 0.917 | 0.709 | 3 | 0.866 | 5 |
