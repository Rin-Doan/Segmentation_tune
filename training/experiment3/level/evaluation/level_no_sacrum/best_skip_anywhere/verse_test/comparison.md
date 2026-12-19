# verse_test: level model vs zero-shot TotalSegmentator

Run level_no_sacrum, checkpoint best (epoch 45), decoder: skip anywhere.

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 664/905 (73.4 %) | 2/67 (3.0 %) | 0/26 (0.0 %) | - |
| level model, gt vertebrae | 795/905 (87.8 %) | 39/67 (58.2 %) | 18/26 (69.2 %) | 1397/1599 (87.4 %) |
| level model, stage1 vertebrae | 760/905 (84.0 %) | 31/67 (46.3 %) | 16/26 (61.5 %) | - |
