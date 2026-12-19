# Vertebra pipeline: CT -> stage 1 (vertebrae) -> stage 2 (levels)

Stage 1 = stage1.py (shared frozen TotalSegmentator encoder, TS decoder + components decoder, 4 colours); stage 2 = stage2.py (landmark models, level model run level_exp2_split, checkpoint best). Details: stage1/<set>/summary.md, stage2/<run>/<checkpoint>/<set>/summary.md.

| set | studies | stage 1: count ok | stage 1: clean kept vertebrae | stage 1: GT vertebrae detected | levels: vertebrae right | levels: scans all right | levels: transitional scans right | level model on GT vertebrae: scans all right | TotalSegmentator: scans all right |
|---|---|---|---|---|---|---|---|---|---|
| VerSe test | 67 | 0.537 | 0.983 | 0.996 | 810/905 (89.5 %) | 50/67 (74.6 %) | 22/26 (84.6 %) | 57/67 (85.1 %) | 2/67 (3.0 %) |
| RSNA2022 (external test set) | 87 | 0.862 | 0.920 | 0.957 | 780/829 (94.1 %) | 51/87 (58.6 %) | - | 87/87 (100.0 %) | 87/87 (100.0 %) |

Time: not measured in this run (stage 2 reused the landmark maps and level caches of an earlier run, whose summary has the times).
