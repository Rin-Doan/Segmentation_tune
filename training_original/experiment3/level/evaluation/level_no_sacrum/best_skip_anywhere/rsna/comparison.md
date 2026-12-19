# rsna: level model vs zero-shot TotalSegmentator

Run level_no_sacrum, checkpoint best (epoch 45), decoder: skip anywhere.

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 829/829 (100.0 %) | 87/87 (100.0 %) | - | - |
| level model, gt vertebrae | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 1404/1416 (99.2 %) |
| level model, stage1 vertebrae | 783/829 (94.5 %) | 50/87 (57.5 %) | - | - |
