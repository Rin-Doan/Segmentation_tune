# rsna: level model vs zero-shot TotalSegmentator

Run level_no_sacrum_official, checkpoint best (epoch 15), decoder: skip only at a gap (SKIP_GAP 1.3).

| | vertebrae right | scans all right | transitional scans right | sub-columns: vertebrae right |
|---|---|---|---|---|
| zero-shot TotalSegmentator | 829/829 (100.0 %) | 87/87 (100.0 %) | - | - |
| level model, gt vertebrae | 829/829 (100.0 %) | 87/87 (100.0 %) | - | 1399/1416 (98.8 %) |
