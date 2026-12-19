# Stage 1, CT -> shared TS encoder -> components + TS decoders -> 4-colour vertebrae: VerSe test

113 of 113 studies. Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder_official checkpoint best, epoch 100) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour_official checkpoint best (epoch 60). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds)

| step | mean | sd | median | p90 | max | share of the total |
|---|---|---|---|---|---|---|
| read the CT | 2.1 | 2.3 | 1.8 | 4.1 | 15.6 | 9% |
| resample to 1.5 mm + normalise (CPU) | 6.2 | 7.9 | 5.2 | 13.1 | 60.7 | 25% |
| network: shared encoder, components decoder (mirror tta) + TS decoder | 11.4 | 14.7 | 7.4 | 22.5 | 97.7 | 46% |
| components probabilities back to 0.7 mm | 0.0 | 0.1 | 0.0 | 0.1 | 0.4 | 0% |
| TS probabilities (27 classes) back to 0.7 mm + C1 / C2 / S1 / sacrum mask | 1.7 | 1.8 | 1.5 | 3.6 | 11.4 | 7% |
| 4-colour: crop + 1.5 mm part fractions | 0.0 | 0.0 | 0.0 | 0.1 | 0.2 | 0% |
| 4-colour: network (windows along the spine, mirror tta) | 0.3 | 0.2 | 0.3 | 0.5 | 0.7 | 1% |
| 4-colour: colours at 0.7 mm -> vertebrae, + TS C1 / C2 / S1 + sacrum | 2.7 | 2.6 | 2.2 | 5.5 | 15.2 | 11% |
| **total inference** | 24.6 | 29.2 | 18.8 | 49.6 | 198.9 | 100% |

Total = CT file to vertebra mask in memory, the GPU synchronised at every step. Not in it: writing the three NIfTI masks (2.7 s per study) and the scoring (1.9 s). Study size at 0.7 mm: median 174 M voxels (largest 1393 M). One study after another; both networks warmed up first.

## Vertebra separation: kept ground-truth vertebrae (as four_colour/test.py)

Scored on the body / arch / spinous voxels of the ground-truth component mask (C1, C2, cut / unannotated vertebrae are 255 there, not scored). clean = one predicted vertebra holds >= 80 % of the ground-truth vertebra and not >= 20 % of another; split = >= 2 predicted vertebrae hold >= 20 % of it; merged = its main predicted vertebra holds >= 20 % of another; matched Dice = Hungarian pairing; main share = share of it in its main predicted vertebra. No level names. count ok (fair) leaves out predicted vertebrae lying mostly (> 50 %) on ground-truth 255 bone (sacrum, C1 / C2, cut / left-out vertebrae).

| model | vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 1336 | 0.939 | 0.022 | 0.030 | 0.938 | 0.910 |
| stage 1 (CT) | cervical | 146 | 0.719 | 0.068 | 0.171 | 0.829 | 0.839 |
| stage 1 (CT) | thoracic | 736 | 0.965 | 0.018 | 0.014 | 0.947 | 0.913 |
| stage 1 (CT) | lumbar | 454 | 0.967 | 0.015 | 0.011 | 0.958 | 0.929 |

| model | scans | n | all clean | count ok | count ok (fair) | order ok | matched Dice |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 113 | 0.726 | 0.681 | 0.805 | 0.912 | 0.935 |
| stage 1 (CT) | VerSe 2019 test | 40 | 0.700 | 0.600 | 0.775 | 0.925 | 0.922 |
| stage 1 (CT) | VerSe 2020 test | 73 | 0.740 | 0.726 | 0.822 | 0.904 | 0.943 |

### Same scans, other inputs (113 scans scored by all; four_colour/test.py results)

| model | vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 1336 | 0.939 | 0.022 | 0.030 | 0.938 | 0.910 |
| stage 1 (CT) | cervical | 146 | 0.719 | 0.068 | 0.171 | 0.829 | 0.839 |
| stage 1 (CT) | thoracic | 736 | 0.965 | 0.018 | 0.014 | 0.947 | 0.913 |
| stage 1 (CT) | lumbar | 454 | 0.967 | 0.015 | 0.011 | 0.958 | 0.929 |
| 4-colour on ground-truth components (epoch 60) | all | 1336 | 0.981 | 0.009 | 0.013 | 0.987 | 0.989 |
| 4-colour on ground-truth components (epoch 60) | cervical | 146 | 0.904 | 0.041 | 0.089 | 0.942 | 0.961 |
| 4-colour on ground-truth components (epoch 60) | thoracic | 736 | 0.990 | 0.005 | 0.003 | 0.993 | 0.992 |
| 4-colour on ground-truth components (epoch 60) | lumbar | 454 | 0.991 | 0.004 | 0.004 | 0.993 | 0.995 |
| zero-shot TotalSegmentator | all | 1336 | 0.933 | 0.025 | 0.045 | 0.929 | 0.906 |
| zero-shot TotalSegmentator | cervical | 146 | 0.979 | 0.007 | 0.000 | 0.933 | 0.886 |
| zero-shot TotalSegmentator | thoracic | 736 | 0.966 | 0.016 | 0.018 | 0.943 | 0.908 |
| zero-shot TotalSegmentator | lumbar | 454 | 0.863 | 0.046 | 0.104 | 0.906 | 0.908 |

| model | scans | n | all clean | count ok | count ok (fair) | order ok | matched Dice |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 113 | 0.726 | 0.681 | 0.805 | 0.912 | 0.935 |
| 4-colour on ground-truth components (epoch 60) | all | 113 | 0.912 | 0.805 |  | 0.956 | 0.985 |
| zero-shot TotalSegmentator | all | 113 | 0.655 | 0.699 |  | 0.814 | 0.929 |

## Whole vertebrae: every ground-truth vertebra, all its voxels

C1, C2 and cut vertebrae included. Hungarian pairing on Dice with the predicted vertebrae; detected = matched Dice >= 0.5; extra = predicted vertebrae without a match. Predicted bone on unannotated bone (ground-truth component 255 without a level: the sacrum, vertebrae the ground truth left out) is free, and a predicted vertebra mostly there is not counted.

| vertebrae | n | matched Dice | detected |
|---|---|---|---|
| all | 1415 | 0.911 | 0.991 |
| cervical | 200 | 0.822 | 0.955 |
| thoracic | 752 | 0.920 | 0.996 |
| lumbar | 463 | 0.934 | 0.998 |

| level | n | matched Dice | detected |
|---|---|---|---|
| C1 | 25 | 0.896 | 1.000 |
| C2 | 25 | 0.917 | 1.000 |
| C3 | 26 | 0.725 | 0.846 |
| C4 | 26 | 0.752 | 0.962 |
| C5 | 29 | 0.797 | 0.931 |
| C6 | 31 | 0.789 | 0.935 |
| C7 | 38 | 0.871 | 1.000 |
| T1 | 56 | 0.903 | 1.000 |
| T2 | 63 | 0.907 | 1.000 |
| T3 | 56 | 0.903 | 0.982 |
| T4 | 53 | 0.907 | 1.000 |
| T5 | 50 | 0.909 | 1.000 |
| T6 | 48 | 0.924 | 1.000 |
| T7 | 51 | 0.923 | 1.000 |
| T8 | 54 | 0.924 | 1.000 |
| T9 | 68 | 0.923 | 0.985 |
| T10 | 78 | 0.922 | 0.987 |
| T11 | 86 | 0.936 | 1.000 |
| T12 | 87 | 0.936 | 1.000 |
| T13 | 2 | 0.953 | 1.000 |
| L1 | 94 | 0.942 | 1.000 |
| L2 | 91 | 0.941 | 1.000 |
| L3 | 90 | 0.934 | 0.989 |
| L4 | 88 | 0.936 | 1.000 |
| L5 | 82 | 0.926 | 1.000 |
| L6 | 18 | 0.901 | 1.000 |

| scans | n | count ok | matched Dice | detected | extra vertebrae per scan | scans with extra | bone on GT background (ml) | GT vertebra missed (ml) |
|---|---|---|---|---|---|---|---|---|
| all | 113 | 0.540 | 0.912 | 0.992 | 0.95 | 53 | 24.4 | 32.2 |

## TS decoder: C1 / C2 / S1 / sacrum (removed from the 4-colour input, own vertebrae; S1 + sacrum one)

Scans with a TS vertebra used: C1 26, C2 26, S1 88, sacrum 88 of 113 (each needs >= 0.5 ml). Mean volume (ml): C1 3.3, C2 4.2, S1 39.3, sacrum 130.4; components bone removed by the mask 64.7 ml per scan; rim pieces (< 0.5 ml) joined to a TS vertebra 92.3 per scan. C1 / C2 detection: the whole-vertebra table above (levels C1, C2).

## Components stage: part mask vs the ground-truth component mask

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml |
|---|---|---|---|---|---|---|---|---|---|
| all | 113 | 0.947 | 0.903 | 0.850 | 0.900 | 0.938 | 0.919 | 0.069 | 23.7 |

## Worst scans (share of clean kept vertebrae)

| scan | FOV | kept | predicted | clean | matched Dice | whole Dice | extra | parts Dice | seconds |
|---|---|---|---|---|---|---|---|---|---|
| sub-verse144 | T+L | 5 | 11 | 0.20 | 0.833 | 0.846 | 7 | 0.792 | 6 |
| sub-verse020 | T+L | 17 | 27 | 0.29 | 0.722 | 0.709 | 11 | 0.899 | 9 |
| sub-verse217 | C+T | 6 | 8 | 0.33 | 0.789 | 0.817 | 2 | 0.857 | 3 |
| sub-gl216_dir-ax | C+T | 7 | 7 | 0.43 | 0.705 | 0.726 | 1 | 0.877 | 2 |
| sub-verse250 | C+T | 7 | 11 | 0.43 | 0.838 | 0.841 | 4 | 0.883 | 1 |
| sub-verse059 | T+L | 6 | 9 | 0.50 | 0.785 | 0.756 | 6 | 0.887 | 2 |
| sub-gl492_dir-ax | C+T | 7 | 8 | 0.57 | 0.875 | 0.841 | 1 | 0.846 | 2 |
| sub-gl428_dir-ax | C+T | 11 | 9 | 0.64 | 0.703 | 0.711 | 0 | 0.860 | 2 |
| sub-verse766_dir-ax | C+T+L | 22 | 23 | 0.68 | 0.858 | 0.835 | 3 | 0.910 | 34 |
| sub-verse417_split-verse278 | T+L | 7 | 8 | 0.71 | 0.910 | 0.891 | 1 | 0.899 | 3 |
| sub-verse768_dir-ax | T+L | 11 | 13 | 0.73 | 0.881 | 0.862 | 2 | 0.921 | 38 |
| sub-verse053 | L | 4 | 5 | 0.75 | 0.928 | 0.897 | 0 | 0.878 | 3 |
| sub-verse648_dir-iso | C+T | 9 | 9 | 0.78 | 0.835 | 0.816 | 2 | 0.868 | 18 |
| sub-gl146_dir-ax | C+T | 10 | 10 | 0.80 | 0.800 | 0.796 | 1 | 0.870 | 2 |
| sub-verse066 | L | 5 | 6 | 0.80 | 0.934 | 0.917 | 0 | 0.903 | 5 |
