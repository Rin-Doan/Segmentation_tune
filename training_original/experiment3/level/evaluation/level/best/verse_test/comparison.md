# verse_test: level model vs zero-shot TotalSegmentator

Run level, checkpoint best (epoch 15).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 664/905 (73.4 %) | 2/67 (3.0 %) | 0/26 (0.0 %) | - |
| level model, gt vertebrae | 808/905 (89.3 %) | 44/67 (65.7 %) | 20/26 (76.9 %) | 1446/1661 (87.1 %) |
| level model, stage1 vertebrae | 785/905 (86.7 %) | 36/67 (53.7 %) | 17/26 (65.4 %) | - |
