# Stage 1, CT -> components -> 4-colour vertebrae: test sets

VerSe test: components run components checkpoint best (epoch 80) -> four_colour run four_colour checkpoint best (epoch 100), mirror tta True, GPU NVIDIA GB10. Input = the CT only.
RSNA2022 (external test set): components run components checkpoint best (epoch 80) -> four_colour run four_colour checkpoint best (epoch 100), mirror tta True, GPU NVIDIA GB10. Input = the CT only.

## Inference time per study (seconds, CT file to vertebra mask in memory)

| test set | studies | mean | sd | median | p90 | max |
|---|---|---|---|---|---|---|
| VerSe test | 96 | 20.2 | 18.9 | 18.7 | 35.1 | 127.2 |
| RSNA2022 (external test set) | 87 | 1.5 | 1.0 | 1.1 | 2.7 | 7.2 |
| both | 183 | 11.3 | 16.6 | 2.8 | 27.0 | 127.2 |

## Scores

| test set | studies | clean kept vertebrae | all-clean scans | count ok | matched Dice | whole Dice | whole detected | extra per scan | parts mean Dice | bone Dice |
|---|---|---|---|---|---|---|---|---|---|---|
| VerSe test | 96 | 0.983 | 0.906 | 0.594 | 0.954 | 0.908 | 0.972 | 0.73 | 0.904 | 0.942 |
| RSNA2022 (external test set) | 87 | 0.925 | 0.828 | 0.862 | 0.920 | 0.669 | 0.739 | 1.16 | 0.891 | 0.922 |

Details, the steps of the time and the reference rows: <test set>/summary.md.
