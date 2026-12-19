# rsna: level model vs zero-shot TotalSegmentator

Run level_c1_l5, checkpoint best (epoch 80).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 829/829 (100.0 %) | 87/87 (100.0 %) | - | - |
| level model, gt vertebrae | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 1414/1416 (99.9 %) |
| level model, stage1 vertebrae | 782/829 (94.3 %) | 50/87 (57.5 %) | - | - |
