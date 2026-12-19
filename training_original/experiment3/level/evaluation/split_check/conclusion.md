# Split check: does training on transitional spines help the level model? (2026-12-17)

**Question.** Experiment 3's split moved about half of experiment 2's transitional-anatomy test subjects into train and val. Moved: 20 L6, 4 11T and 3 T13 scans, plus 2 other scans of those subjects. The reason was to help the level model learn abnormal levels. Does it?

**Test.** Two runs with the same recipe (37 landmark features, gated skip decoder), compared on the 67 VerSe test scans that neither run saw.
- with = `level_no_sacrum`, trained on experiment 3's split (train 245 / val 62).
- without = `level_exp2_split`, trained on experiment 2's split (train 222 / val 56). It saw 6 L6 spines in train and 4 in val, and no T13 or 11T spine.
- Both used best checkpoint epoch 45. The without run was stopped at epoch 50, so it had the same learning-rate schedule and the same choice range as the with run's best.

**Result: no gain** (numbers in `report.md`, per scan in `per_scan.csv`).

| VerSe test | with | without |
|---|---|---|
| GT vertebrae: all scans right | 55/67 | 57/67 |
| GT vertebrae: transitional scans right | 22/26 | 23/26 |
| GT vertebrae: T13 / 11T scans right | 2/3 / 3/3 | 2/3 / 2/3 |
| pipeline (stage 1 masks): all scans right | 48/67 | 50/67 |
| pipeline: transitional scans right | 22/26 | 22/26 |
| RSNA pipeline | 51/87 | 51/87 |

The paired tests are not significant: GT vertebrae 2 vs 4 discordant scans (p = 0.69), pipeline 1 vs 3 (p = 0.63).

**Why: more examples moved the prior, not the evidence.** The six scans where the two runs disagree on GT vertebrae:
- **With wrong, without right:**
  - 505 and 614 (L6) and 529 (normal): the 11T route was taken, so T12 was called T11.
  - 067 (normal): the 12th rib was missed, so T12 was called L1 and L5 was called L6.
- **Without wrong, with right:**
  - 636 (11T): the first rib was counted on C7, so every level was one too high.
  - 024 (normal): the 11T route was taken.

The without run never saw a T13 or 11T spine, yet got 2 of the 3 scans of each group right. The CRF's tied transitional states and the rib and hip evidence already give the model these routes without examples. The 4-lumbar spines show the same: none are in train or val of either split, and both runs get 10 of 11 right. The errors that remain come from the rib evidence: the 12th rib is missed (`rib_check/`), or the first rib is counted on C7.

**Caveats.**
- One seed per run.
- Only 3 T13 and 3 11T test scans.
- "Without" is not zero: 6 + 4 L6 examples.
- Experiment 2's val set reaches 1.000 from epoch 5, so its checkpoint choice comes down to the sub-column score.

**Decision.** The reason for the split is not supported by this test, so experiment 2 was not moved to experiment 3's split and `experiment2/split.csv` was kept. The cost of the split is real: it halves the transitional test cases. Experiment 2's test set had 39 L6, 6 T13 and 7 11T scans; experiment 3's has 19, 3 and 3.
