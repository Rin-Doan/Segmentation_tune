# Baselines vs the pipeline: verse_test

Every method scored by common/evaluate.py from its level maps (uint8 VerSe numbers, 0.7 mm). Right = the predicted label on >= 50% of a ground-truth vertebra is its level; whole = label-blind Hungarian Dice (detected >= 0.5); Dice / Hausdorff / id rate = VerSe metrics of the same label. Trained on the official VerSe split (train 141 / val 120), tested on the 113 scans of this set.

| method | checkpoint | scans | vertebrae right | scans all right | transitional scans right | vertebrae missed | Dice (same label) | Hausdorff (mm) | id rate | whole Dice | detected | count ok | extra / scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pipeline (stage 1 + level model, training_original) | best | 113 | 1283/1415 (90.7 %) | 80/113 (70.8 %) | 13/21 (61.9 %) | 11/1415 (0.8 %) | 0.840 | 7.9 | 1291/1415 (91.2 %) | 0.909 | 1396/1415 (98.7 %) | 65/113 (57.5 %) | 0.52 |
