# Baselines vs the pipeline: rsna

Every method scored by common/evaluate.py from its level maps (uint8 VerSe numbers, 0.7 mm). Right = the predicted label on >= 50% of a ground-truth vertebra is its level; whole = label-blind Hungarian Dice (detected >= 0.5); Dice / Hausdorff / id rate = VerSe metrics of the same label. Trained on the official VerSe split (train 141 / val 120), tested on the 87 scans of this set.

| method | checkpoint | scans | vertebrae right | scans all right | transitional scans right | vertebrae missed | Dice (same label) | Hausdorff (mm) | id rate | whole Dice | detected | count ok | extra / scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pipeline (stage 1 + level model, training_original) | best | 87 | 781/829 (94.2 %) | 53/87 (60.9 %) | - | 5/829 (0.6 %) | 0.847 | 6.7 | 789/829 (95.2 %) | 0.863 | 800/829 (96.5 %) | 57/87 (65.5 %) | 0.18 |
