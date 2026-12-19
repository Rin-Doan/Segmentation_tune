# Stage 1, CT -> shared TS encoder -> components + TS decoders -> 4-colour vertebrae

VerSe test: Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder checkpoint best, epoch 30) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour checkpoint best (epoch 100). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.
RSNA2022 (external test set): Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder checkpoint best, epoch 30) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour checkpoint best (epoch 100). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds, CT file to vertebra mask in memory)

| set | studies | mean | sd | median | p90 | max |
|---|---|---|---|---|---|---|
| VerSe test | 67 | 29.9 | 31.8 | 23.4 | 54.4 | 180.0 |
| RSNA2022 (external test set) | 87 | 2.1 | 1.5 | 1.5 | 3.8 | 10.8 |
| both | 154 | 14.2 | 25.1 | 3.1 | 38.5 | 180.0 |

## Scores

| set | studies | clean kept vertebrae | all-clean scans | count ok | count ok (fair) | matched Dice | whole Dice | whole detected | extra per scan | parts mean Dice | bone Dice |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VerSe test | 67 | 0.982 | 0.910 | 0.776 | 0.866 | 0.951 | 0.926 | 0.997 | 0.72 | 0.900 | 0.940 |
| RSNA2022 (external test set) | 87 | 0.918 | 0.782 | 0.862 | 0.862 | 0.921 | 0.862 | 0.957 | 0.74 | 0.885 | 0.920 |

Details, the steps of the time and the reference rows: <test set>/summary.md.
