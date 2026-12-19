# Level model: where it is wrong and why

Run `level`, best checkpoint (epoch 15). The test sets are VerSe test (67 scans) and RSNA (87 scans), each in two modes:
- **GT vertebrae:** the ground-truth vertebra masks.
- **stage-1 vertebrae:** experiment 2's stage-1 instances.

A vertebra counts as right when the mask holding ≥ 50 % of it gets its level (test.py's rule). Every wrong vertebra and its cause is listed in `causes.csv`. The scripts are in `scripts/`. The CPU re-run they use reproduces test.py exactly, with 0 differences on all four set/mode pairs.

## Overview

| test set | mode | vertebrae right | scans all right | wrong: level model | wrong: stage-1 segmentation |
|---|---|---|---|---|---|
| VerSe test | GT vertebrae | 808/905 (89.3 %) | 44/67 | 97 (23 scans) | 0 |
| VerSe test | stage-1 | 785/905 (86.7 %) | 36/67 | 97 (22 scans) | 23 (11 scans) |
| RSNA | GT vertebrae | 829/829 (100 %) | 87/87 | 0 (sub-columns: 24 of 1416) | 0 |
| RSNA | stage-1 | 781/829 (94.2 %) | 50/87 | 0 | 48 (37 scans) |

For comparison, val (VerSe, 62 scans) scores 98.8 % of vertebrae right. The VerSe test set is experiment 2's set of zero-shot TotalSegmentator naming errors, so it is built from the cases where TotalSegmentator's view of the spine, including its rib masks, goes wrong.

## VerSe test, GT vertebrae: 97 wrong vertebrae in 23 scans

| cause | vertebrae | scans | scans |
|---|---|---|---|
| Last thoracic rib not found, so the last thoracic vertebra is called L1 | 34 | 5 | 067, 507, 531, 582 (T13), 596 |
| Four lumbar vertebrae on the sacrum (none in train/val), the last one called L5 | 25 | 9 | 252, 503, 524, 552, 591, 594, 601, 627, 803 |
| 11 thoracic vertebrae (3 in train): last rib-bearing called T12, a mid-thoracic level skipped | 19 | 4 | 544, 559, 636, 642 |
| Rib found on L1, so L1 is called T12 | 9 | 1 | 088 |
| First rib counted on C7, so the thoracic count is one too high | 5 | 1 | 646 |
| Tiny TotalSegmentator fragment taken as a vertebra | 2 (+2) | 1 (+1) | 635 (+616) |
| Top of the scan: partial vertebrae, skipped level | 1 | 1 | 024 |

**1. Rib features at the thoracolumbar junction (43 vertebrae, 6 scans).** Rib-bearing means a TotalSegmentator rib piece ≥ 15 mm long within 8 mm of the vertebra.
- In 067, 507, 531, 582 and 596, the 12th rib (13th in 582) is missing from the rib mask or ends 9–24 mm away. The level head then calls the last thoracic vertebra L1 with p = 1.0, and the column is made consistent with the sacrum by adding an L6.
- In 088, a 26 mm rib on L1 makes it "T12", and the whole column moves one level up.
- The 8 mm rule misses a nearby rib often: the last thoracic vertebra has no rib in 25 % of train, 38 % of val and 19 % of test, and in nearly every such case a rib lies 8–15 mm away. The model usually copes from shape. These five are the cases where it doesn't.

See `figures/missed_12th_rib_sub-verse067.png`.

**2. Four lumbar vertebrae on the sacrum (25 vertebrae, 9 of the 12 such scans).** In 12 test spines the ground truth's L4 sits directly on the sacrum. In these spines the sacrum token is one vertebra taller than usual (median 160 mm and 254 ml, against 138 mm and 215 ml). TotalSegmentator calls this vertebra L5 in all 12, so experiment 2 put all of them in its test set. The re-split balanced T13, L6 and 11T but did not know this group, so train and val have none.
- The level head calls the vertebra on the sacrum L5 in the 9 wrong scans and L4 in the 3 right ones.
- The CRF has no L4→S1 route, only the generic skip. It places the missing level wherever the emissions are weakest: T8 in 252, L1 in 524 and 591, L2 in 627, L4 in the others.

See `figures/four_lumbar_sub-verse803.png`.

**3. Eleven thoracic vertebrae (19 vertebrae, all 4 such test scans).** The last rib-bearing vertebra is called T12 with p ≥ 0.97 (3 training examples of 11T). The conflict with the count from C7 is absorbed by skipping a mid-thoracic level, not by taking the 11T route. In 544, 636 and 642 the first rib is also counted on C7, which makes the rib count look normal.

See `figures/first_rib_at_C7_11T_sub-verse636.png`.

**4. First rib counted on C7 (646, and a contributing cause in item 3).** T1's rib passes within 8 mm of C7, so C7 is "rib-bearing". "Rib-bearing vertebrae above" is then one too high for every thoracic vertebra, and the level head's T8–T11 come out one level high.
- C7 is flagged in 41 % of test C7s against 19 % in train.
- In 14 of the 16 train cases, it is the same rib piece as T1's.

**5. Fragments.** In 635 a 0.9 ml TotalSegmentator piece next to T10's spinous process becomes its own token and takes a level (`figures/fragment_token_sub-verse635.png`). Fragments under 3 ml inside the column: 6 in the 67 test scans against 5 in the 245 train scans. Dropping them fixes 635 and changes nothing else (val unchanged).

**The common mechanism: the skip.** 19 of the 23 wrong scans decode with a skipped level, although no vertebra is missing with GT vertebrae. Both wrong val scans (506, 814) skip T7→T9 too. A skip costs only log 0.02, so a confident local cue can override the count from the top, and the missing level goes into the mid-thoracic region, where T6–T9 look alike. The local cues involved are "L5 sits on the sacrum", "the last rib-bearing vertebra is T12" and "no rib means L1".

**Confidence.** Wrong vertebrae have a median maximum probability of 1.00 (86 % above 0.9). In this test set the probabilities do not flag the errors.

## VerSe test, stage-1 vertebrae: 120 wrong in 31 scans

- **97, level model:** the same scans and causes as with GT vertebrae.
- **23, stage-1 segmentation:**
  - 6 L5s replaced by the TotalSegmentator sacrum, because TotalSegmentator calls them S1 (the known stage-1 rule: 070, 417, 564, 615, 635, 642).
  - 12 counts shifted by merged, split or extra instances (gl279: T2+T3 and L2+L3 merged; 644: extra instance between L2 and L3; 586).
  - 5 merges or leaks (gl279, 586, 597, 766).

## RSNA, GT vertebrae: all 829 right

Sub-columns are 98.3 % right. Every view that shows the C7–T1 junction is 100 % right. Views with neither C1/C2 nor C7–T1 (e.g. C3–C5 alone) are 90.4 % right, and some of their wrong guesses still have p = 1.0. A few C1/C2 views have an inserted skip (17960, 8330, 23904).

## RSNA, stage-1 vertebrae: 48 wrong in 37 scans, all stage-1 segmentation

- **25:** the bottom vertebra of the scan (mostly a partly visible T2 or T3) lies mostly inside the instance above it.
- **11:** counts shifted by merged, split or extra instances, e.g. 23904 (extra instance between C6 and C7) and 24140 (a fragment below C2).
- **7:** merged pairs (C3+C4, C4+C5), where one vertebra of the pair is necessarily wrong.
- **5:** missed, because no instance holds ≥ 50 % of the vertebra.

Judged against the vertebra each stage-1 instance mostly contains, the level model labels 795/807 instances right (98.5 %). The other 12 are the count shifts.

## What-if decodes (diagnostic only, not for model selection)

| | val vertebrae / sub-columns | VerSe test GT | VerSe test stage-1 | RSNA GT sub-columns | RSNA stage-1 |
|---|---|---|---|---|---|
| as trained (skip anywhere, p 0.02) | 98.8 / 97.9 % | 89.3 % (44/67 scans) | 86.7 % (36/67) | 98.3 % | 94.2 % |
| no skip | 100 / 98.5 % | 91.9 % (56/67)* | 89.3 % (52/67)* | – | 92.4 % |
| skip only where the gap is > 1.45× or the token is > 1.6× the median height | 100 / 98.5 % | 92.4 % (56/67) | 89.1 % (46/67) | 98.9 % | 92.3 % |
| drop fragments < 3 ml | 98.8 % | 89.5 % (45/67) | 86.7 % | – | – |

\* "No skip" partly gains by naming the sacrum token "L5". The gated version keeps every sacrum token as S1.

The gated skip fixes 12 VerSe test scans: 4-lumbar, 11T, 646, 024 and 596. It makes 591, 616 and 642 worse. On RSNA stage-1 it loses 16 vertebrae, because the cervical merges there need a skip that the geometry does not show (a merged C4+C5 token is no taller than C2).

## What would fix what

1. **Split.** Add a "4 lumbar" anatomy class (L4 directly above the sacrum token) and move about half of the 12 scans to train and val, as was done for T13, L6 and 11T. This changes the test set again.
2. **CRF.**
   - Add an L4→S1 route: a state L4* with junction "last lumbar", like L5*/L6.
   - Make the skip depend on evidence. A fixed geometric gate helps VerSe and val but hurts RSNA stage-1, so the skip score should be learned per gap, from the two neighbouring crops.
3. **Rib features.** These need a cache rebuild and retraining.
   - Give each rib piece to one vertebra (the nearest contact), so T1's rib no longer marks C7.
   - Count contact up to about 15 mm rather than 8 mm, and keep the distance as a feature.
4. **Fragments.** Drop TotalSegmentator pieces under 3 ml unless they touch the scan edge.
5. **Stage 1.** The RSNA bottom-vertebra merges and the TotalSegmentator S1 rule belong to experiment 2, not to the level model.
6. **Probabilities.** Do not use them to flag errors until 1–3 are done and they are re-checked.
