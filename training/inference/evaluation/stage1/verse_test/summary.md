# Stage 1, CT -> components -> 4-colour vertebrae: VerSe test

96 of 96 studies. components run components checkpoint best (epoch 80) -> four_colour run four_colour checkpoint best (epoch 100), mirror tta True, GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds)

| step | mean | sd | median | p90 | max | share of the total |
|---|---|---|---|---|---|---|
| read the CT | 1.8 | 1.1 | 1.9 | 3.1 | 6.6 | 9% |
| components: resample to 1.5 mm + normalise (CPU) | 7.1 | 6.6 | 6.7 | 12.5 | 44.3 | 35% |
| components: network (sliding window, mirror tta) | 9.8 | 10.3 | 8.5 | 18.2 | 64.6 | 48% |
| components: probabilities back to 0.7 mm | 0.0 | 0.1 | 0.0 | 0.1 | 0.5 | 0% |
| 4-colour: crop + 1.5 mm part fractions | 0.0 | 0.0 | 0.0 | 0.1 | 0.3 | 0% |
| 4-colour: network (windows along the spine, mirror tta) | 0.4 | 0.2 | 0.4 | 0.6 | 1.0 | 2% |
| 4-colour: colours at 0.7 mm -> vertebrae | 1.0 | 1.3 | 0.7 | 1.5 | 10.0 | 5% |
| **total inference** | 20.2 | 18.9 | 18.7 | 35.1 | 127.2 | 100% |

Total = CT file to vertebra mask in memory, the GPU synchronised at every step. Not in it: writing the two NIfTI masks (2.1 s per study) and the scoring (2.4 s). Study size at 0.7 mm: median 226 M voxels (largest 1326 M). One study after another; both networks warmed up first.

## Vertebra separation: kept ground-truth vertebrae (as four_colour/test.py)

Scored on the body / arch / spinous voxels of the ground-truth component mask (C1, C2, cut / unannotated vertebrae are 255 there, not scored). clean = one predicted vertebra holds >= 80 % of the ground-truth vertebra and not >= 20 % of another; split = >= 2 predicted vertebrae hold >= 20 % of it; merged = its main predicted vertebra holds >= 20 % of another; matched Dice = Hungarian pairing; main share = share of it in its main predicted vertebra. No level names.

| model | vertebrae | n | clean | split | merged | matched Dice | main share |
|---|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 1326 | 0.983 | 0.010 | 0.011 | 0.953 | 0.921 |
| stage 1 (CT) | cervical | 134 | 0.910 | 0.052 | 0.052 | 0.913 | 0.874 |
| stage 1 (CT) | thoracic | 739 | 0.999 | 0.000 | 0.001 | 0.957 | 0.922 |
| stage 1 (CT) | lumbar | 453 | 0.980 | 0.013 | 0.015 | 0.959 | 0.933 |

| model | scans | n | all clean | count ok | order ok | matched Dice |
|---|---|---|---|---|---|---|
| stage 1 (CT) | all | 96 | 0.906 | 0.594 | 0.958 | 0.954 |
| stage 1 (CT) | zs_naming_error | 92 | 0.902 | 0.587 | 0.957 | 0.955 |
| stage 1 (CT) | same_subject | 4 | 1.000 | 0.750 | 1.000 | 0.935 |

Reference rows (4-colour on ground-truth components, zero-shot TotalSegmentator on the same scans) appear here once four_colour/test.py has run; then `uv run stage1.py -s --summary-only`.

## Whole vertebrae: every ground-truth vertebra, all its voxels

C1, C2 and cut vertebrae included. Hungarian pairing on Dice with the predicted vertebrae; detected = matched Dice >= 0.5; extra = predicted vertebrae without a match. Predicted bone on unannotated bone (ground-truth component 255 without a level: the sacrum, vertebrae the ground truth left out) is free, and a predicted vertebra mostly there is not counted.

| vertebrae | n | matched Dice | detected |
|---|---|---|---|
| all | 1380 | 0.904 | 0.970 |
| cervical | 170 | 0.703 | 0.782 |
| thoracic | 750 | 0.929 | 0.997 |
| lumbar | 460 | 0.937 | 0.993 |

| level | n | matched Dice | detected |
|---|---|---|---|
| C1 | 17 | 0.000 | 0.000 |
| C2 | 17 | 0.053 | 0.000 |
| C3 | 20 | 0.833 | 0.950 |
| C4 | 21 | 0.856 | 1.000 |
| C5 | 26 | 0.866 | 0.962 |
| C6 | 29 | 0.880 | 0.966 |
| C7 | 40 | 0.897 | 1.000 |
| T1 | 51 | 0.919 | 1.000 |
| T2 | 58 | 0.920 | 1.000 |
| T3 | 55 | 0.905 | 0.982 |
| T4 | 54 | 0.921 | 1.000 |
| T5 | 54 | 0.922 | 1.000 |
| T6 | 54 | 0.926 | 1.000 |
| T7 | 55 | 0.930 | 1.000 |
| T8 | 59 | 0.933 | 1.000 |
| T9 | 69 | 0.936 | 1.000 |
| T10 | 77 | 0.929 | 0.987 |
| T11 | 82 | 0.943 | 1.000 |
| T12 | 76 | 0.944 | 1.000 |
| T13 | 6 | 0.948 | 1.000 |
| L1 | 87 | 0.946 | 1.000 |
| L2 | 87 | 0.944 | 1.000 |
| L3 | 86 | 0.936 | 0.988 |
| L4 | 86 | 0.935 | 0.988 |
| L5 | 74 | 0.924 | 0.986 |
| L6 | 40 | 0.928 | 1.000 |

| scans | n | count ok | matched Dice | detected | extra vertebrae per scan | scans with extra | bone on GT background (ml) | GT vertebra missed (ml) |
|---|---|---|---|---|---|---|---|---|
| all | 96 | 0.458 | 0.908 | 0.972 | 0.73 | 42 | 26.6 | 41.7 |

## Components stage: part mask vs the ground-truth component mask

| scans | n | body | arch | spinous | mean part | bone | part accuracy | missed | fp ml |
|---|---|---|---|---|---|---|---|---|---|
| all | 96 | 0.952 | 0.906 | 0.853 | 0.904 | 0.942 | 0.924 | 0.065 | 26.6 |

## Worst scans (share of clean kept vertebrae)

| scan | FOV | kept | predicted | clean | matched Dice | whole Dice | extra | parts Dice | seconds |
|---|---|---|---|---|---|---|---|---|---|
| sub-verse650_dir-iso | C+T | 7 | 7 | 0.71 | 0.887 | 0.693 | 1 | 0.871 | 8 |
| sub-verse766_dir-ax | C+T+L | 22 | 23 | 0.73 | 0.870 | 0.776 | 4 | 0.911 | 23 |
| sub-verse597_dir-iso | T+L | 8 | 14 | 0.75 | 0.861 | 0.844 | 7 | 0.911 | 19 |
| sub-verse586_dir-iso | T+L | 17 | 21 | 0.82 | 0.881 | 0.869 | 5 | 0.917 | 35 |
| sub-verse593_dir-sag | C+T+L | 21 | 25 | 0.90 | 0.930 | 0.907 | 4 | 0.896 | 36 |
| sub-verse531 | C+T+L | 21 | 22 | 0.90 | 0.942 | 0.914 | 1 | 0.908 | 21 |
| sub-verse588 | C+T+L | 22 | 22 | 0.91 | 0.910 | 0.888 | 0 | 0.904 | 22 |
| sub-verse631 | C+T+L | 23 | 25 | 0.91 | 0.931 | 0.835 | 2 | 0.903 | 23 |
| sub-verse559 | C+T+L | 21 | 21 | 0.95 | 0.947 | 0.917 | 1 | 0.903 | 15 |
| sub-verse410_split-verse227 | C+T | 6 | 6 | 1.00 | 0.931 | 0.669 | 0 | 0.882 | 3 |
| sub-verse406_split-verse214 | C+T | 7 | 8 | 1.00 | 0.935 | 0.701 | 1 | 0.880 | 2 |
| sub-verse403_split-verse208 | C+T | 7 | 7 | 1.00 | 0.931 | 0.706 | 1 | 0.869 | 2 |
| sub-verse647_dir-sag | C+T | 7 | 7 | 1.00 | 0.940 | 0.706 | 0 | 0.877 | 1 |
| sub-gl144 | C+T | 8 | 8 | 1.00 | 0.942 | 0.743 | 0 | 0.894 | 1 |
| sub-gl279_dir-ax | T+L | 15 | 16 | 1.00 | 0.947 | 0.801 | 0 | 0.900 | 6 |
