# rsna: level model vs zero-shot TotalSegmentator

Run level_exp2_split, checkpoint best (epoch 45), decoder: skip only at a gap (SKIP_GAP 1.3).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 829/829 (100.0 %) | 87/87 (100.0 %) | - | - |
| level model, gt vertebrae | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 1412/1416 (99.7 %) |
| level model, stage1 vertebrae | 776/829 (93.6 %) | 50/87 (57.5 %) | - | - |
