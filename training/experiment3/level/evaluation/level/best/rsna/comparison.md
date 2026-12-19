# rsna: level model vs zero-shot TotalSegmentator

Run level, checkpoint best (epoch 15).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 829/829 (100.0 %) | 87/87 (100.0 %) | - | - |
| level model, gt vertebrae | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 1392/1416 (98.3 %) |
| level model, stage1 vertebrae | 781/829 (94.2 %) | 50/87 (57.5 %) | - | - |
