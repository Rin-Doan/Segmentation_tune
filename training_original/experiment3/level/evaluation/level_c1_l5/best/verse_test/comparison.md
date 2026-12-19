# verse_test: level model vs zero-shot TotalSegmentator

Run level_c1_l5, checkpoint best (epoch 80).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 664/905 (73.4 %) | 2/67 (3.0 %) | 0/26 (0.0 %) | - |
| level model, gt vertebrae | 749/905 (82.8 %) | 38/67 (56.7 %) | 20/26 (76.9 %) | 1320/1599 (82.6 %) |
| level model, stage1 vertebrae | 722/905 (79.8 %) | 30/67 (44.8 %) | 18/26 (69.2 %) | - |
