# verse_test: level model vs zero-shot TotalSegmentator

Run level_no_sacrum, checkpoint best (epoch 45), decoder: skip only at a gap (SKIP_GAP 1.3).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 664/905 (73.4 %) | 2/67 (3.0 %) | 0/26 (0.0 %) | - |
| level model, gt vertebrae | 832/905 (91.9 %) | 55/67 (82.1 %) | 22/26 (84.6 %) | 1411/1599 (88.2 %) |
| level model, stage1 vertebrae | 803/905 (88.7 %) | 46/67 (68.7 %) | 20/26 (76.9 %) | - |
