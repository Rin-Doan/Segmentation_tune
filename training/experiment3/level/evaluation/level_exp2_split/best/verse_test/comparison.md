# verse_test: level model vs zero-shot TotalSegmentator

Run level_exp2_split, checkpoint best (epoch 45), decoder: skip only at a gap (SKIP_GAP 1.3).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 664/905 (73.4 %) | 2/67 (3.0 %) | 0/26 (0.0 %) | - |
| level model, gt vertebrae | 833/905 (92.0 %) | 57/67 (85.1 %) | 23/26 (88.5 %) | 1417/1599 (88.6 %) |
| level model, stage1 vertebrae | 813/905 (89.8 %) | 49/67 (73.1 %) | 20/26 (76.9 %) | - |
