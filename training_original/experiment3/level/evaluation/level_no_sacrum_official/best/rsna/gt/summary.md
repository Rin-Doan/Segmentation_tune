# rsna, gt vertebrae: level model vs zero-shot TotalSegmentator

Run level_no_sacrum_official, checkpoint best (epoch 15), decoder: skip only at a gap (SKIP_GAP 1.3). 87 scans, 829 ground-truth vertebrae. Right = the level of the vertebra mask holding >= 50% of the ground-truth vertebra (TotalSegmentator: its label covering >= 50%).

| | level model | zero-shot TotalSegmentator |
|---|---|---|
| vertebrae right | 829/829 (100.0 %) | 829/829 (100.0 %) |
| scans all right | 87/87 (100.0 %) | 87/87 (100.0 %) |
| vertebrae missed | 0/829 (0.0 %) | 0/829 (0.0 %) |
| off by 1 level | 0/829 (0.0 %) | 0/829 (0.0 %) |
| off by 2 levels | 0/829 (0.0 %) | 0/829 (0.0 %) |
| mean probability of the true level | 1.000 | - |
| sub-columns (3 per scan): vertebrae right | 1399/1416 (98.8 %) | - |

## By region

| | vertebrae | model right | TotalSegmentator right |
|---|---|---|---|
| C | 609 | 609/609 (100.0 %) | 609/609 (100.0 %) |
| T | 220 | 220/220 (100.0 %) | 220/220 (100.0 %) |

## By level

| | vertebrae | model right | TotalSegmentator right |
|---|---|---|---|
| C1 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| C2 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| C3 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| C4 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| C5 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| C6 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| C7 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| T1 | 87 | 87/87 (100.0 %) | 87/87 (100.0 %) |
| T2 | 79 | 79/79 (100.0 %) | 79/79 (100.0 %) |
| T3 | 50 | 50/50 (100.0 %) | 50/50 (100.0 %) |
| T4 | 4 | 4/4 (100.0 %) | 4/4 (100.0 %) |
