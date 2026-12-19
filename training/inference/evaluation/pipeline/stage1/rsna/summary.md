# Stage 1, CT -> shared TS encoder -> components + TS decoders -> 4-colour vertebrae: RSNA2022 (external test set)

87 of 87 studies. Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder checkpoint best, epoch 30) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour checkpoint best (epoch 100). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds)

| step | mean | sd | median | p90 | max | share of the total |
|---|---|---|---|---|---|---|
| read the CT | 0.0 | 0.0 | 0.0 | 0.1 | 0.2 | 2% |
| resample to 1.5 mm + normalise (CPU) | 0.7 | 0.4 | 0.6 | 1.2 | 2.9 | 32% |
| network: shared encoder, components decoder (mirror tta) + TS decoder | 0.8 | 0.9 | 0.5 | 1.7 | 5.5 | 37% |
| components probabilities back to 0.7 mm | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0% |
| TS probabilities (27 classes) back to 0.7 mm + C1 / C2 / S1 / sacrum mask | 0.2 | 0.1 | 0.2 | 0.3 | 0.8 | 10% |
| 4-colour: crop + 1.5 mm part fractions | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0% |
| 4-colour: network (windows along the spine, mirror tta) | 0.1 | 0.0 | 0.1 | 0.1 | 0.2 | 5% |
| 4-colour: colours at 0.7 mm -> vertebrae, + TS C1 / C2 / S1 + sacrum | 0.3 | 0.2 | 0.2 | 0.4 | 1.2 | 14% |
| **total inference** | 2.1 | 1.5 | 1.5 | 3.8 | 10.8 | 100% |

Total = CT file to vertebra mask in memory, the GPU synchronised at every step. Not in it: writing the three NIfTI masks (0.2 s per study) and the scoring (0.2 s). Study size at 0.7 mm: median 17 M voxels (largest 91 M). One study after another; both networks warmed up first.

## Vertebra separation: kept ground-truth vertebrae (as four_colour/test.py)

Scored on the body / arch / spinous voxels of the ground-truth component mask (C1, C2, cut / unannotated vertebrae are 255 there, not scored). clean = one predicted vertebra holds >= 80 % of the ground-truth vertebra and not >= 20 % of another; split = >= 2 predicted vertebrae hold >= 20 % of it; merged = its main predicted vertebra holds >= 20 % of another; matched Dice = Hungarian pairing; main share = share of it in its main predicted vertebra. No level names. count ok (fair) leaves out predicted vertebrae lying mostly (> 50 %) on ground-truth 255 bone (sacrum, C1 / C2, cut / left-out vertebrae).

| model | vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 560 | 0.918 | 0.025 | 0.046 | 0.921 | 0.894 |
| stage 1 (CT) | cervical | 430 | 0.909 | 0.026 | 0.049 | 0.913 | 0.887 |
| stage 1 (CT) | thoracic | 130 | 0.946 | 0.023 | 0.038 | 0.947 | 0.920 |
| stage 1 (CT) | lumbar | 0 | | | | | |

| model | scans | n | all clean | count ok | count ok (fair) | order ok | matched Dice |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 87 | 0.782 | 0.862 | 0.862 | 0.920 | 0.921 |

Reference rows (4-colour on ground-truth components, zero-shot TotalSegmentator on the same scans) appear here once four_colour/test.py has run; then `uv run stage1.py -s --summary-only`.

## Whole vertebrae: every ground-truth vertebra, all its voxels

C1, C2 and cut vertebrae included. Hungarian pairing on Dice with the predicted vertebrae; detected = matched Dice >= 0.5; extra = predicted vertebrae without a match. Predicted bone on unannotated bone (ground-truth component 255 without a level: the sacrum, vertebrae the ground truth left out) is free, and a predicted vertebra mostly there is not counted.

| vertebrae | n | matched Dice | detected |
|---|---|---|---|
| all | 829 | 0.862 | 0.957 |
| cervical | 609 | 0.889 | 0.989 |
| thoracic | 220 | 0.790 | 0.868 |
| lumbar | 0 | | |

| level | n | matched Dice | detected |
|---|---|---|---|
| C1 | 87 | 0.920 | 1.000 |
| C2 | 87 | 0.933 | 1.000 |
| C3 | 87 | 0.877 | 0.989 |
| C4 | 87 | 0.867 | 0.989 |
| C5 | 87 | 0.867 | 0.977 |
| C6 | 87 | 0.868 | 0.977 |
| C7 | 87 | 0.888 | 0.989 |
| T1 | 87 | 0.870 | 0.954 |
| T2 | 79 | 0.771 | 0.861 |
| T3 | 50 | 0.697 | 0.760 |
| T4 | 4 | 0.570 | 0.500 |

| scans | n | count ok | matched Dice | detected | extra vertebrae per scan | scans with extra | bone on GT background (ml) | GT vertebra missed (ml) |
|---|---|---|---|---|---|---|---|---|
| all | 87 | 0.552 | 0.862 | 0.957 | 0.74 | 34 | 10.4 | 11.0 |

## TS decoder: C1 / C2 / S1 / sacrum (removed from the 4-colour input, own vertebrae; S1 + sacrum one)

Scans with a TS vertebra used: C1 87, C2 87, S1 0, sacrum 0 of 87 (each needs >= 0.5 ml). Mean volume (ml): C1 13.5, C2 17.4, S1 0.0, sacrum 0.0; components bone removed by the mask 0.3 ml per scan; rim pieces (< 0.5 ml) joined to a TS vertebra 0.2 per scan. C1 / C2 detection: the whole-vertebra table above (levels C1, C2).

## Components stage: part mask vs the ground-truth component mask

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml |
|---|---|---|---|---|---|---|---|---|---|
| all | 87 | 0.922 | 0.890 | 0.843 | 0.885 | 0.920 | 0.905 | 0.075 | 8.3 |

## Worst scans (share of clean kept vertebrae)

| scan | FOV | kept | predicted | clean | matched Dice | whole Dice | extra | parts Dice | seconds |
|---|---|---|---|---|---|---|---|---|---|
| 1.2.826.0.1.3680043.6125 | C | 5 | 5 | 0.20 | 0.748 | 0.657 | 1 | 0.827 | 1 |
| 1.2.826.0.1.3680043.21321 | C | 7 | 9 | 0.29 | 0.687 | 0.739 | 2 | 0.889 | 2 |
| 1.2.826.0.1.3680043.5783 | C | 5 | 5 | 0.40 | 0.707 | 0.720 | 2 | 0.874 | 2 |
| 1.2.826.0.1.3680043.12292 | C | 4 | 6 | 0.50 | 0.873 | 0.745 | 4 | 0.869 | 2 |
| 1.2.826.0.1.3680043.3376 | C | 8 | 8 | 0.50 | 0.766 | 0.777 | 0 | 0.891 | 4 |
| 1.2.826.0.1.3680043.24891 | C | 7 | 9 | 0.57 | 0.766 | 0.750 | 2 | 0.876 | 1 |
| 1.2.826.0.1.3680043.24140 | C | 7 | 9 | 0.57 | 0.757 | 0.780 | 3 | 0.875 | 1 |
| 1.2.826.0.1.3680043.2243 | C | 7 | 8 | 0.57 | 0.779 | 0.810 | 2 | 0.917 | 3 |
| 1.2.826.0.1.3680043.20647 | C | 6 | 9 | 0.67 | 0.872 | 0.754 | 4 | 0.891 | 1 |
| 1.2.826.0.1.3680043.26979 | C | 6 | 7 | 0.67 | 0.862 | 0.772 | 2 | 0.846 | 1 |
| 1.2.826.0.1.3680043.32071 | C | 6 | 6 | 0.67 | 0.899 | 0.788 | 0 | 0.888 | 1 |
| 1.2.826.0.1.3680043.16092 | C | 6 | 8 | 0.67 | 0.873 | 0.869 | 2 | 0.877 | 2 |
| 1.2.826.0.1.3680043.26990 | C | 7 | 7 | 0.71 | 0.894 | 0.768 | 1 | 0.875 | 1 |
| 1.2.826.0.1.3680043.32436 | C | 7 | 7 | 0.71 | 0.882 | 0.775 | 0 | 0.885 | 1 |
| 1.2.826.0.1.3680043.10633 | C | 7 | 7 | 0.71 | 0.891 | 0.876 | 0 | 0.891 | 1 |
