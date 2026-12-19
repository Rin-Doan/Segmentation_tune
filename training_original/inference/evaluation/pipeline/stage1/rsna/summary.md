# Stage 1, CT -> shared TS encoder -> components + TS decoders -> 4-colour vertebrae: RSNA2022 (external test set)

87 of 87 studies. Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder_official checkpoint best, epoch 100) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour_official checkpoint best (epoch 60). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds)

| step | mean | sd | median | p90 | max | share of the total |
|---|---|---|---|---|---|---|
| read the CT | 0.0 | 0.0 | 0.0 | 0.1 | 0.2 | 2% |
| resample to 1.5 mm + normalise (CPU) | 0.7 | 0.4 | 0.6 | 1.2 | 2.9 | 32% |
| network: shared encoder, components decoder (mirror tta) + TS decoder | 0.8 | 0.9 | 0.5 | 1.7 | 5.5 | 37% |
| components probabilities back to 0.7 mm | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0% |
| TS probabilities (27 classes) back to 0.7 mm + C1 / C2 / S1 / sacrum mask | 0.2 | 0.1 | 0.2 | 0.3 | 0.8 | 10% |
| 4-colour: crop + 1.5 mm part fractions | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0% |
| 4-colour: network (windows along the spine, mirror tta) | 0.1 | 0.0 | 0.1 | 0.1 | 0.2 | 5% |
| 4-colour: colours at 0.7 mm -> vertebrae, + TS C1 / C2 / S1 + sacrum | 0.3 | 0.1 | 0.2 | 0.4 | 1.2 | 13% |
| **total inference** | 2.1 | 1.5 | 1.5 | 3.8 | 10.8 | 100% |

Total = CT file to vertebra mask in memory, the GPU synchronised at every step. Not in it: writing the three NIfTI masks (0.2 s per study) and the scoring (0.2 s). Study size at 0.7 mm: median 17 M voxels (largest 91 M). One study after another; both networks warmed up first.

## Vertebra separation: kept ground-truth vertebrae (as four_colour/test.py)

Scored on the body / arch / spinous voxels of the ground-truth component mask (C1, C2, cut / unannotated vertebrae are 255 there, not scored). clean = one predicted vertebra holds >= 80 % of the ground-truth vertebra and not >= 20 % of another; split = >= 2 predicted vertebrae hold >= 20 % of it; merged = its main predicted vertebra holds >= 20 % of another; matched Dice = Hungarian pairing; main share = share of it in its main predicted vertebra. No level names. count ok (fair) leaves out predicted vertebrae lying mostly (> 50 %) on ground-truth 255 bone (sacrum, C1 / C2, cut / left-out vertebrae).

| model | vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 560 | 0.843 | 0.066 | 0.061 | 0.902 | 0.874 |
| stage 1 (CT) | cervical | 430 | 0.816 | 0.081 | 0.070 | 0.892 | 0.862 |
| stage 1 (CT) | thoracic | 130 | 0.931 | 0.015 | 0.031 | 0.937 | 0.915 |
| stage 1 (CT) | lumbar | 0 | | | | | |

| model | scans | n | all clean | count ok | count ok (fair) | order ok | matched Dice |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 87 | 0.529 | 0.632 | 0.644 | 0.897 | 0.904 |

### Same scans, other inputs (87 scans scored by all; four_colour/test.py results)

| model | vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 560 | 0.843 | 0.066 | 0.061 | 0.902 | 0.874 |
| stage 1 (CT) | cervical | 430 | 0.816 | 0.081 | 0.070 | 0.892 | 0.862 |
| stage 1 (CT) | thoracic | 130 | 0.931 | 0.015 | 0.031 | 0.937 | 0.915 |
| stage 1 (CT) | lumbar | 0 | | | | | |
| 4-colour on ground-truth components (epoch 60) | all | 560 | 0.980 | 0.009 | 0.009 | 0.982 | 0.984 |
| 4-colour on ground-truth components (epoch 60) | cervical | 430 | 0.979 | 0.012 | 0.007 | 0.981 | 0.981 |
| 4-colour on ground-truth components (epoch 60) | thoracic | 130 | 0.985 | 0.000 | 0.015 | 0.986 | 0.993 |
| 4-colour on ground-truth components (epoch 60) | lumbar | 0 | | | | | |
| zero-shot TotalSegmentator | all | 560 | 0.996 | 0.000 | 0.000 | 0.953 | 0.918 |
| zero-shot TotalSegmentator | cervical | 430 | 0.995 | 0.000 | 0.000 | 0.949 | 0.912 |
| zero-shot TotalSegmentator | thoracic | 130 | 1.000 | 0.000 | 0.000 | 0.965 | 0.937 |
| zero-shot TotalSegmentator | lumbar | 0 | | | | | |

| model | scans | n | all clean | count ok | count ok (fair) | order ok | matched Dice |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 87 | 0.529 | 0.632 | 0.644 | 0.897 | 0.904 |
| 4-colour on ground-truth components (epoch 60) | all | 87 | 0.943 | 0.931 |  | 0.989 | 0.982 |
| zero-shot TotalSegmentator | all | 87 | 0.977 | 0.989 |  | 1.000 | 0.952 |

## Whole vertebrae: every ground-truth vertebra, all its voxels

C1, C2 and cut vertebrae included. Hungarian pairing on Dice with the predicted vertebrae; detected = matched Dice >= 0.5; extra = predicted vertebrae without a match. Predicted bone on unannotated bone (ground-truth component 255 without a level: the sacrum, vertebrae the ground truth left out) is free, and a predicted vertebra mostly there is not counted.

| vertebrae | n | matched Dice | detected |
|---|---|---|---|
| all | 829 | 0.857 | 0.959 |
| cervical | 609 | 0.874 | 0.984 |
| thoracic | 220 | 0.807 | 0.891 |
| lumbar | 0 | | |

| level | n | matched Dice | detected |
|---|---|---|---|
| C1 | 87 | 0.920 | 1.000 |
| C2 | 87 | 0.933 | 1.000 |
| C3 | 87 | 0.852 | 0.977 |
| C4 | 87 | 0.833 | 0.943 |
| C5 | 87 | 0.845 | 1.000 |
| C6 | 87 | 0.851 | 0.977 |
| C7 | 87 | 0.887 | 0.989 |
| T1 | 87 | 0.889 | 0.977 |
| T2 | 79 | 0.818 | 0.911 |
| T3 | 50 | 0.668 | 0.740 |
| T4 | 4 | 0.559 | 0.500 |

| scans | n | count ok | matched Dice | detected | extra vertebrae per scan | scans with extra | bone on GT background (ml) | GT vertebra missed (ml) |
|---|---|---|---|---|---|---|---|---|
| all | 87 | 0.483 | 0.857 | 0.960 | 0.87 | 38 | 10.5 | 10.5 |

## TS decoder: C1 / C2 / S1 / sacrum (removed from the 4-colour input, own vertebrae; S1 + sacrum one)

Scans with a TS vertebra used: C1 87, C2 87, S1 0, sacrum 0 of 87 (each needs >= 0.5 ml). Mean volume (ml): C1 13.5, C2 17.4, S1 0.0, sacrum 0.0; components bone removed by the mask 0.3 ml per scan; rim pieces (< 0.5 ml) joined to a TS vertebra 0.3 per scan. C1 / C2 detection: the whole-vertebra table above (levels C1, C2).

## Components stage: part mask vs the ground-truth component mask

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml |
|---|---|---|---|---|---|---|---|---|---|
| all | 87 | 0.926 | 0.892 | 0.848 | 0.889 | 0.922 | 0.910 | 0.071 | 8.4 |

## Worst scans (share of clean kept vertebrae)

| scan | FOV | kept | predicted | clean | matched Dice | whole Dice | extra | parts Dice | seconds |
|---|---|---|---|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.26990 | C | 7 | 6 | 0.29 | 0.691 | 0.723 | 0 | 0.876 | 1 |
| 1.2.826.0.1.3680043.32436 | C | 7 | 7 | 0.29 | 0.832 | 0.784 | 1 | 0.892 | 1 |
| 1.2.826.0.1.3680043.3992 | C | 6 | 11 | 0.33 | 0.732 | 0.759 | 6 | 0.892 | 1 |
| 1.2.826.0.1.3680043.16092 | C | 6 | 8 | 0.33 | 0.776 | 0.822 | 3 | 0.879 | 2 |
| 1.2.826.0.1.3680043.26498 | C | 8 | 8 | 0.38 | 0.741 | 0.747 | 1 | 0.875 | 4 |
| 1.2.826.0.1.3680043.6125 | C | 5 | 5 | 0.40 | 0.809 | 0.811 | 0 | 0.859 | 1 |
| 1.2.826.0.1.3680043.5002 | C | 6 | 9 | 0.50 | 0.864 | 0.744 | 3 | 0.897 | 3 |
| 1.2.826.0.1.3680043.23904 | C | 8 | 10 | 0.50 | 0.787 | 0.795 | 4 | 0.864 | 7 |
| 1.2.826.0.1.3680043.8744 | C | 6 | 6 | 0.50 | 0.872 | 0.859 | 0 | 0.897 | 1 |
| 1.2.826.0.1.3680043.8884 | C | 6 | 9 | 0.50 | 0.871 | 0.865 | 3 | 0.870 | 2 |
| 1.2.826.0.1.3680043.24617 | C | 9 | 8 | 0.56 | 0.765 | 0.772 | 1 | 0.898 | 2 |
| 1.2.826.0.1.3680043.18968 | C | 7 | 8 | 0.57 | 0.812 | 0.810 | 2 | 0.889 | 2 |
| 1.2.826.0.1.3680043.5783 | C | 5 | 6 | 0.60 | 0.899 | 0.677 | 2 | 0.881 | 2 |
| 1.2.826.0.1.3680043.32590 | C | 5 | 7 | 0.60 | 0.867 | 0.879 | 2 | 0.858 | 1 |
| 1.2.826.0.1.3680043.28025 | C | 8 | 9 | 0.62 | 0.857 | 0.850 | 1 | 0.899 | 1 |
