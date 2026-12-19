# Vertebra pipeline: CT -> stage 1 (vertebrae) -> stage 2 (levels)

Stage 1 = stage1.py (shared frozen TotalSegmentator encoder, TS decoder + components decoder, 4 colours); stage 2 = stage2.py (landmark models, level model run level_no_sacrum_official, checkpoint best). Details: stage1/<set>/summary.md, stage2/<run>/<checkpoint>/<set>/summary.md.

| set | studies | stage 1: count ok | stage 1: clean kept vertebrae | stage 1: GT vertebrae detected | levels: vertebrae right | levels: scans all right | levels: transitional scans right | level model on GT vertebrae: scans all right | TotalSegmentator: scans all right |
|---|---|---|---|---|---|---|---|---|---|
| VerSe test | 113 | 0.681 | 0.939 | 0.991 | 1283/1415 (90.7 %) | 80/113 (70.8 %) | 13/21 (61.9 %) | 106/113 (93.8 %) | 76/113 (67.3 %) |
| RSNA2022 (external test set) | 87 | 0.632 | 0.843 | 0.959 | 781/829 (94.2 %) | 53/87 (60.9 %) | - | 87/87 (100.0 %) | 87/87 (100.0 %) |

## Time per study (seconds, CT file to level map in memory; stage 1 and stage 2 each time their own steps)

| set | studies | stage 1 mean | stage 2 mean | total mean | total median | total p90 | total max |
|---|---|---|---|---|---|---|---|
| VerSe test | 113 | 24.6 | 23.2 | 47.7 | 37.4 | 96.7 | 359.4 |
| RSNA2022 (external test set) | 87 | 2.1 | 2.3 | 4.4 | 3.2 | 8.0 | 21.0 |

Stage 2 resamples the CT to 1.5 mm again for the landmark models (stage 1 already does it for the TotalSegmentator encoder): sharing it would save the "landmarks: CT to 1.5 mm" step.
