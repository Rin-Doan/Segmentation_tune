# Baselines vs the pipeline: rsna

Every method scored by common/evaluate.py from its level maps (uint8 VerSe numbers, 0.7 mm). Right = the predicted label on >= 50% of a ground-truth vertebra is its level; whole = label-blind Hungarian Dice (detected >= 0.5); Dice / Hausdorff / id rate = VerSe metrics of the same label. Trained on the official VerSe split (train 141 / val 120), tested on the 87 scans of this set. RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

| method | checkpoint | scans | vertebrae right | scans all right | transitional scans right | vertebrae missed | Dice (same label) | Hausdorff (mm) | id rate | whole Dice | detected | count ok | extra / scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pipeline (stage 1 + level model, training_original) | best | 87 | 719/742 (96.9 %) | 75/87 (86.2 %) | - | 1/742 (0.1 %) | 0.869 | 6.2 | 722/742 (97.3 %) | 0.883 | 733/742 (98.8 %) | 74/87 (85.1 %) | 0.18 |
| TotalSegmentator, zero-shot | final | 87 | 742/742 (100.0 %) | 87/87 (100.0 %) | - | 0/742 (0.0 %) | 0.926 | 3.6 | 742/742 (100.0 %) | 0.926 | 742/742 (100.0 %) | 38/87 (43.7 %) | 0.77 |
| TotalSegmentator, fine-tuned | best | 87 | 732/742 (98.7 %) | 78/87 (89.7 %) | - | 10/742 (1.3 %) | 0.911 | 4.8 | 738/742 (99.5 %) | 0.911 | 734/742 (98.9 %) | 47/87 (54.0 %) | 0.72 |
| TotalSegmentator, fine-tuned | final | 87 | 728/742 (98.1 %) | 73/87 (83.9 %) | - | 14/742 (1.9 %) | 0.917 | 3.6 | 731/742 (98.5 %) | 0.917 | 729/742 (98.2 %) | 58/87 (66.7 %) | 0.51 |
| nnU-Net ResEnc L | final | 87 | 739/742 (99.6 %) | 84/87 (96.6 %) | - | 3/742 (0.4 %) | 0.943 | 3.2 | 742/742 (100.0 %) | 0.943 | 740/742 (99.7 %) | 49/87 (56.3 %) | 0.66 |
| MedNeXt L (kernel 3) | best | 87 | 740/742 (99.7 %) | 85/87 (97.7 %) | - | 2/742 (0.3 %) | 0.944 | 2.5 | 741/742 (99.9 %) | 0.945 | 741/742 (99.9 %) | 47/87 (54.0 %) | 0.64 |
| MedNeXt L (kernel 3) | final | 87 | 740/742 (99.7 %) | 85/87 (97.7 %) | - | 2/742 (0.3 %) | 0.944 | 2.5 | 741/742 (99.9 %) | 0.944 | 741/742 (99.9 %) | 43/87 (49.4 %) | 0.69 |
| Swin UNETR | best | 87 | 736/742 (99.2 %) | 84/87 (96.6 %) | - | 3/742 (0.4 %) | 0.933 | 5.7 | 738/742 (99.5 %) | 0.935 | 741/742 (99.9 %) | 41/87 (47.1 %) | 0.78 |
| Swin UNETR | final | 87 | 736/742 (99.2 %) | 84/87 (96.6 %) | - | 3/742 (0.4 %) | 0.933 | 5.7 | 738/742 (99.5 %) | 0.935 | 741/742 (99.9 %) | 41/87 (47.1 %) | 0.78 |
| SLoRD (MedNeXt L coarse) | best | 87 | 440/742 (59.3 %) | 0/87 (0.0 %) | - | 302/742 (40.7 %) | 0.642 | 17.7 | 737/742 (99.3 %) | 0.642 | 650/742 (87.6 %) | 44/87 (50.6 %) | 1.69 |
| SLoRD (MedNeXt L coarse) | final | 87 | 457/742 (61.6 %) | 0/87 (0.0 %) | - | 285/742 (38.4 %) | 0.644 | 17.4 | 738/742 (99.5 %) | 0.644 | 650/742 (87.6 %) | 43/87 (49.4 %) | 1.70 |
| Payer et al. 2020 | final | 87 | 721/742 (97.2 %) | 70/87 (80.5 %) | - | 16/742 (2.2 %) | 0.895 | 3.4 | 721/742 (97.2 %) | 0.900 | 725/742 (97.7 %) | 63/87 (72.4 %) | 0.17 |
