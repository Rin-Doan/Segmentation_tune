# Stage 1, CT -> shared TS encoder -> components + TS decoders -> 4-colour vertebrae: VerSe test

67 of 67 studies. Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder checkpoint best, epoch 30) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour checkpoint best (epoch 100). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds)

| step | mean | sd | median | p90 | max | share of the total |
|---|---|---|---|---|---|---|
| read the CT | 2.6 | 2.7 | 2.4 | 4.6 | 16.2 | 9% |
| resample to 1.5 mm + normalise (CPU) | 7.4 | 7.7 | 6.2 | 14.1 | 43.9 | 25% |
| network: shared encoder, components decoder (mirror tta) + TS decoder | 14.0 | 16.4 | 9.2 | 26.2 | 89.5 | 47% |
| components probabilities back to 0.7 mm | 0.0 | 0.1 | 0.0 | 0.1 | 0.3 | 0% |
| TS probabilities (27 classes) back to 0.7 mm + C1 / C2 / S1 / sacrum mask | 2.1 | 1.9 | 1.8 | 4.0 | 11.0 | 7% |
| 4-colour: crop + 1.5 mm part fractions | 0.0 | 0.0 | 0.0 | 0.1 | 0.2 | 0% |
| 4-colour: network (windows along the spine, mirror tta) | 0.4 | 0.2 | 0.4 | 0.6 | 1.0 | 1% |
| 4-colour: colours at 0.7 mm -> vertebrae, + TS C1 / C2 / S1 + sacrum | 3.3 | 3.1 | 2.9 | 5.9 | 18.0 | 11% |
| **total inference** | 29.9 | 31.8 | 23.4 | 54.4 | 180.0 | 100% |

Total = CT file to vertebra mask in memory, the GPU synchronised at every step. Not in it: writing the three NIfTI masks (3.4 s per study) and the scoring (2.4 s). Study size at 0.7 mm: median 203 M voxels (largest 1326 M). One study after another; both networks warmed up first.

## Vertebra separation: kept ground-truth vertebrae (as four_colour/test.py)

Scored on the body / arch / spinous voxels of the ground-truth component mask (C1, C2, cut / unannotated vertebrae are 255 there, not scored). clean = one predicted vertebra holds >= 80 % of the ground-truth vertebra and not >= 20 % of another; split = >= 2 predicted vertebrae hold >= 20 % of it; merged = its main predicted vertebra holds >= 20 % of another; matched Dice = Hungarian pairing; main share = share of it in its main predicted vertebra. No level names. count ok (fair) leaves out predicted vertebrae lying mostly (> 50 %) on ground-truth 255 bone (sacrum, C1 / C2, cut / left-out vertebrae).

| model | vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 867 | 0.982 | 0.012 | 0.009 | 0.951 | 0.915 |
| stage 1 (CT) | cervical | 84 | 0.905 | 0.060 | 0.060 | 0.913 | 0.871 |
| stage 1 (CT) | thoracic | 482 | 0.998 | 0.000 | 0.002 | 0.955 | 0.918 |
| stage 1 (CT) | lumbar | 301 | 0.977 | 0.017 | 0.007 | 0.957 | 0.925 |

| model | scans | n | all clean | count ok | count ok (fair) | order ok | matched Dice |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 67 | 0.910 | 0.776 | 0.866 | 0.985 | 0.951 |
| stage 1 (CT) | zs_naming_error | 65 | 0.908 | 0.769 | 0.862 | 0.985 | 0.951 |
| stage 1 (CT) | same_subject | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.938 |

Reference rows (4-colour on ground-truth components, zero-shot TotalSegmentator on the same scans) appear here once four_colour/test.py has run; then `uv run stage1.py -s --summary-only`.

## Whole vertebrae: every ground-truth vertebra, all its voxels

C1, C2 and cut vertebrae included. Hungarian pairing on Dice with the predicted vertebrae; detected = matched Dice >= 0.5; extra = predicted vertebrae without a match. Predicted bone on unannotated bone (ground-truth component 255 without a level: the sacrum, vertebrae the ground truth left out) is free, and a predicted vertebra mostly there is not counted.

| vertebrae | n | matched Dice | detected |
|---|---|---|---|
| all | 905 | 0.924 | 0.996 |
| cervical | 109 | 0.877 | 0.982 |
| thoracic | 491 | 0.929 | 0.998 |
| lumbar | 305 | 0.934 | 0.997 |

| level | n | matched Dice | detected |
|---|---|---|---|
| C1 | 12 | 0.896 | 1.000 |
| C2 | 12 | 0.919 | 1.000 |
| C3 | 13 | 0.867 | 1.000 |
| C4 | 14 | 0.851 | 1.000 |
| C5 | 17 | 0.854 | 0.941 |
| C6 | 19 | 0.872 | 0.947 |
| C7 | 22 | 0.889 | 1.000 |
| T1 | 31 | 0.917 | 1.000 |
| T2 | 36 | 0.918 | 1.000 |
| T3 | 35 | 0.894 | 0.971 |
| T4 | 34 | 0.919 | 1.000 |
| T5 | 34 | 0.921 | 1.000 |
| T6 | 34 | 0.926 | 1.000 |
| T7 | 35 | 0.929 | 1.000 |
| T8 | 38 | 0.933 | 1.000 |
| T9 | 48 | 0.937 | 1.000 |
| T10 | 53 | 0.940 | 1.000 |
| T11 | 57 | 0.941 | 1.000 |
| T12 | 53 | 0.942 | 1.000 |
| T13 | 3 | 0.951 | 1.000 |
| L1 | 60 | 0.944 | 1.000 |
| L2 | 60 | 0.941 | 1.000 |
| L3 | 59 | 0.928 | 0.983 |
| L4 | 59 | 0.934 | 1.000 |
| L5 | 47 | 0.923 | 1.000 |
| L6 | 20 | 0.928 | 1.000 |

| scans | n | count ok | matched Dice | detected | extra vertebrae per scan | scans with extra | bone on GT background (ml) | GT vertebra missed (ml) |
|---|---|---|---|---|---|---|---|---|
| all | 67 | 0.552 | 0.926 | 0.997 | 0.72 | 30 | 24.1 | 37.2 |

## TS decoder: C1 / C2 / S1 / sacrum (removed from the 4-colour input, own vertebrae; S1 + sacrum one)

Scans with a TS vertebra used: C1 12, C2 13, S1 59, sacrum 60 of 67 (each needs >= 0.5 ml). Mean volume (ml): C1 2.3, C2 3.1, S1 44.8, sacrum 149.9; components bone removed by the mask 52.3 ml per scan; rim pieces (< 0.5 ml) joined to a TS vertebra 71.3 per scan. C1 / C2 detection: the whole-vertebra table above (levels C1, C2).

## Components stage: part mask vs the ground-truth component mask

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml |
|---|---|---|---|---|---|---|---|---|---|
| all | 67 | 0.949 | 0.903 | 0.847 | 0.900 | 0.940 | 0.917 | 0.071 | 23.5 |

## Worst scans (share of clean kept vertebrae)

| scan | FOV | kept | predicted | clean | matched Dice | whole Dice | extra | parts Dice | seconds |
|---|---|---|---|---|---|---|---|---|---|
| sub-verse525_dir-sag | L | 6 | 9 | 0.50 | 0.818 | 0.802 | 2 | 0.884 | 12 |
| sub-verse650_dir-iso | C+T | 7 | 7 | 0.57 | 0.866 | 0.834 | 0 | 0.867 | 11 |
| sub-verse417_split-verse278 | T+L | 7 | 11 | 0.71 | 0.908 | 0.892 | 4 | 0.890 | 3 |
| sub-verse766_dir-ax | C+T+L | 22 | 23 | 0.73 | 0.867 | 0.847 | 4 | 0.906 | 34 |
| sub-verse573 | C+T+L | 21 | 22 | 0.95 | 0.954 | 0.919 | 1 | 0.908 | 174 |
| sub-verse582_dir-iso | C+T+L | 21 | 23 | 0.95 | 0.956 | 0.927 | 1 | 0.907 | 77 |
| sub-gl279_dir-ax | T+L | 15 | 16 | 1.00 | 0.949 | 0.804 | 0 | 0.898 | 8 |
| sub-verse410_split-verse227 | C+T | 6 | 6 | 1.00 | 0.930 | 0.897 | 0 | 0.878 | 4 |
| sub-verse647_dir-sag | C+T | 7 | 7 | 1.00 | 0.945 | 0.906 | 0 | 0.874 | 1 |
| sub-gl144 | C+T | 8 | 8 | 1.00 | 0.943 | 0.908 | 0 | 0.888 | 2 |
| sub-verse644 | C+T+L | 22 | 22 | 1.00 | 0.947 | 0.909 | 1 | 0.875 | 15 |
| sub-verse646_dir-iso | C+T+L | 18 | 18 | 1.00 | 0.945 | 0.909 | 0 | 0.879 | 48 |
| sub-verse544_dir-ax | T+L | 12 | 12 | 1.00 | 0.945 | 0.913 | 0 | 0.884 | 13 |
| sub-verse642_dir-sag | C+T+L | 20 | 24 | 1.00 | 0.937 | 0.914 | 4 | 0.884 | 16 |
| sub-verse559 | C+T+L | 21 | 21 | 1.00 | 0.947 | 0.915 | 1 | 0.899 | 21 |
