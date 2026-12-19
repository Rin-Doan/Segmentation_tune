# Vertebra pipeline: CT -> stage 1 (vertebrae) -> stage 2 (levels)

Stage 1 = stage1.py (shared frozen TotalSegmentator encoder, TS decoder + components decoder, 4 colours); stage 2 = stage2.py (landmark models, level model run level_no_sacrum, checkpoint best). Details: stage1/<set>/summary.md, stage2/<run>/<checkpoint>/<set>/summary.md.

| set | studies | stage 1: count ok | stage 1: clean kept vertebrae | stage 1: GT vertebrae detected | levels: vertebrae right | levels: scans all right | levels: transitional scans right | level model on GT vertebrae: scans all right | TotalSegmentator: scans all right |
|---|---|---|---|---|---|---|---|---|---|
| VerSe test | 67 | 0.537 | 0.983 | 0.996 | 801/905 (88.5 %) | 48/67 (71.6 %) | 22/26 (84.6 %) | 55/67 (82.1 %) | 2/67 (3.0 %) |
| RSNA2022 (external test set) | 87 | 0.862 | 0.920 | 0.957 | 781/829 (94.2 %) | 51/87 (58.6 %) | - | 87/87 (100.0 %) | 87/87 (100.0 %) |

## Time per study (seconds, CT file to level map in memory; stage 1 and stage 2 each time their own steps)

| set | studies | stage 1 mean | stage 2 mean | total mean | total median | total p90 | total max |
|---|---|---|---|---|---|---|---|
| VerSe test | 67 | 29.8 | 28.4 | 58.2 | 47.9 | 106.6 | 329.3 |
| RSNA2022 (external test set) | 87 | 2.2 | 2.3 | 4.6 | 3.3 | 8.3 | 21.5 |

Stage 2 resamples the CT to 1.5 mm again for the landmark models (stage 1 already does it for the TotalSegmentator encoder): sharing it would save the "landmarks: CT to 1.5 mm" step.
