# verse_test: level model vs zero-shot TotalSegmentator

Run level_no_sacrum_official, checkpoint best (epoch 15), decoder: skip only at a gap (SKIP_GAP 1.3).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 1310/1415 (92.6 %) | 77/113 (68.1 %) | 0/21 (0.0 %) | - |
| level model, gt vertebrae | 1377/1415 (97.3 %) | 106/113 (93.8 %) | 19/21 (90.5 %) | 2198/2322 (94.7 %) |
