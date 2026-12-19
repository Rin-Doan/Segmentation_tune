# Stage 1, CT -> shared TS encoder -> components + TS decoders -> 4-colour vertebrae

VerSe test: Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder_official checkpoint best, epoch 100) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour_official checkpoint best (epoch 60). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.
RSNA2022 (external test set): Shared frozen TotalSegmentator encoder (96 tensors identical in the components checkpoint) -> TS decoder (27 classes, no tta) + components decoder (run components_frozen_encoder_official checkpoint best, epoch 100) -> TS C1 / C2 / S1 / sacrum out of the 4-colour input, added as their own vertebrae -> four_colour run four_colour_official checkpoint best (epoch 60). Mirror tta True (components, four_colour), GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds, CT file to vertebra mask in memory)

| set | studies | mean | sd | median | p90 | max |
|---|---|---|---|---|---|---|
| VerSe test | 113 | 24.6 | 29.2 | 18.8 | 49.6 | 198.9 |
| RSNA2022 (external test set) | 87 | 2.1 | 1.5 | 1.5 | 3.8 | 10.8 |
| both | 200 | 14.8 | 24.6 | 3.2 | 39.3 | 198.9 |

## Scores

| set | studies | clean kept vertebrae | all-clean scans | count ok | count ok (fair) | matched Dice | whole Dice | whole detected | extra per scan | parts mean Dice | bone Dice |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VerSe test | 113 | 0.939 | 0.726 | 0.681 | 0.805 | 0.935 | 0.912 | 0.992 | 0.95 | 0.900 | 0.938 |
| RSNA2022 (external test set) | 87 | 0.843 | 0.529 | 0.632 | 0.644 | 0.904 | 0.857 | 0.960 | 0.87 | 0.889 | 0.922 |

Details, the steps of the time and the reference rows: <test set>/summary.md.
