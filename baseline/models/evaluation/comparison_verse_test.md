# Baselines vs the pipeline: verse_test

Every method scored by common/evaluate.py from its level maps (uint8 VerSe numbers, 0.7 mm). Right = the predicted label on >= 50% of a ground-truth vertebra is its level; whole = label-blind Hungarian Dice (detected >= 0.5); Dice / Hausdorff / id rate = VerSe metrics of the same label. Trained on the official VerSe split (train 141 / val 120), tested on the 113 scans of this set.

| method | checkpoint | scans | vertebrae right | scans all right | transitional scans right | vertebrae missed | Dice (same label) | Hausdorff (mm) | id rate | whole Dice | detected | count ok | extra / scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pipeline (stage 1 + level model, training_original) | best | 113 | 1283/1415 (90.7 %) | 80/113 (70.8 %) | 13/21 (61.9 %) | 11/1415 (0.8 %) | 0.840 | 7.9 | 1291/1415 (91.2 %) | 0.909 | 1396/1415 (98.7 %) | 65/113 (57.5 %) | 0.52 |
| TotalSegmentator, zero-shot | final | 113 | 1309/1415 (92.5 %) | 77/113 (68.1 %) | 0/21 (0.0 %) | 2/1415 (0.1 %) | 0.856 | 8.3 | 1305/1415 (92.2 %) | 0.907 | 1391/1415 (98.3 %) | 0/113 (0.0 %) | 3.31 |
| TotalSegmentator, fine-tuned | final | 113 | 1300/1415 (91.9 %) | 80/113 (70.8 %) | 7/21 (33.3 %) | 18/1415 (1.3 %) | 0.863 | 8.2 | 1310/1415 (92.6 %) | 0.912 | 1388/1415 (98.1 %) | 18/113 (15.9 %) | 1.68 |
| MedNeXt L (kernel 3) | final | 113 | 1289/1415 (91.1 %) | 77/113 (68.1 %) | 6/21 (28.6 %) | 13/1415 (0.9 %) | 0.855 | 8.4 | 1293/1415 (91.4 %) | 0.909 | 1386/1415 (98.0 %) | 27/113 (23.9 %) | 1.35 |
| Swin UNETR | final | 113 | 1256/1415 (88.8 %) | 70/113 (61.9 %) | 5/21 (23.8 %) | 16/1415 (1.1 %) | 0.822 | 20.8 | 1263/1415 (89.3 %) | 0.882 | 1377/1415 (97.3 %) | 13/113 (11.5 %) | 1.98 |
| SLoRD (MedNeXt L coarse) | final | 113 | 1170/1415 (82.7 %) | 52/113 (46.0 %) | 6/21 (28.6 %) | 151/1415 (10.7 %) | 0.732 | 20.0 | 1287/1415 (91.0 %) | 0.786 | 1351/1415 (95.5 %) | 27/113 (23.9 %) | 1.60 |
| Payer et al. 2020 | final | 113 | 1317/1415 (93.1 %) | 94/113 (83.2 %) | 17/21 (81.0 %) | 30/1415 (2.1 %) | 0.869 | 5.6 | 1317/1415 (93.1 %) | 0.913 | 1383/1415 (97.7 %) | 55/113 (48.7 %) | 0.49 |
