# Why stage 1 loses the vertebra count, and how to fix it

Question: four_colour on ground-truth (GT) component masks gets **count ok 0.896** on VerSe test; stage 1
(the same four_colour checkpoint on the components model's mask) gets **0.594**. The two masks look alike
(bone Dice 0.942, part Dice 0.904). Why does the count drop so much?

Everything below uses the same four_colour checkpoint (best, epoch 100), mirror tta, and the scoring of
four_colour/test.py and stage1.py (`score_instances` on the kept GT part voxels). Code and CSVs are in this folder.

## 1. What fails: extra pieces, not merged or missed vertebrae

| VerSe test (96 scans) | GT input | stage 1 |
|---|---|---|
| count ok | 0.896 | 0.594 |
| scans failing the count | 10 | 39 |
| of those: exactly +1 | | 33 |
| of those: still all clean | | 33 |
| GT vertebrae with no matched prediction | | 0 (all scans) |

The 39 failures come only from **extra** predicted vertebrae. Separation is still good: clean 0.983, and no vertebra
is lost. `extras.py` describes every extra by where its voxels lie (56 extras in the 39 scans):

| home of the extra | n | what it is | takes from the kept vertebra (median) |
|---|---|---|---|
| GT 255 bone without a level | 24 | the sacrum / S1 (bone the GT left out) | 0.86 ml (1.3 % of it) |
| GT 255 bone with a level | 6 | L6 (5) or T6 that the component GT left 255 | 1.2 ml |
| kept GT vertebra | 26 | a small piece of a kept vertebra in a different colour, touching its neighbours | 1.0 ml (1.5 %), 24 of 26 < 3 ml |

34 of the 38 extras on 255 bone sit at the lumbosacral junction. They spill into L5 (18), L6 (10) or L4 (4).

Why a sacrum instance counts at all: `count ok` counts every predicted vertebra with >= 0.5 ml on kept voxels. A
sacrum instance that takes 1 % of L5 is therefore an "extra vertebra", even though L5 stays clean. With GT input
this cannot happen, because that bone is not in the input.

## 2. Ablation: which difference between the two masks matters (`ablation.py`)

The same model on mixtures of the two masks (P = stage 1 mask, G = GT component mask, 255 = ignore). All variants
use one crop (around G and P together), so only the input content differs.

| input to four_colour | count ok | count ok fair* | all clean | kept fragments | extras on 255 bone | + merge < 3 ml: count ok / fair* |
|---|---|---|---|---|---|---|
| G kept parts (= test.py input) | **0.896** | 0.896 | 0.948 | 22 | 0 | **0.979** / 0.979 |
| P (stage 1) | 0.490 | 0.771 | 0.823 | 49 | 38 | 0.542 / 0.865 |
| P minus the voxels G marks 255 | **0.896** | 0.896 | 0.906 | 17 | 0 | 0.938 / 0.938 |
| P, only on G's kept bone | 0.938 | 0.938 | 0.927 | 9 | 0 | |
| G's labels on P's bone inside G's kept bone | 0.948 | 0.948 | 0.927 | 8 | 0 | |
| **G kept parts + P's bone on G's 255 voxels** | **0.458** | 0.719 | 0.875 | 58 | 39 | 0.510 / 0.896 |

\* fair = predicted vertebrae lying mostly (> 50 %) on GT 255 bone are not counted (stage1.py's whole scoring
already treats that bone as free).

- Remove only the bone that G marks 255 from the stage 1 mask, and the count is back at the GT level (0.896).
- Add only that bone to the perfect GT mask, and the count falls as low as stage 1 (0.458).
- The components model's part-label errors, missed bone and false-positive bone elsewhere cost nothing on VerSe
  (0.938 / 0.948, even above GT input).

**The whole drop comes from bone that the GT component mask leaves 255, which the components model predicts anyway.**

## 3. Why that bone breaks four_colour

- four_colour training: "Ignored voxels are 0 (no bone) in the input" (cache_scan: `x` = kept parts only), and they
  are IGNORE in the target. The network has never seen a sacrum, an L6 left 255, a cut vertebra, C1 or C2.
- components training: the same voxels are 255 = ignore, so it is untrained there and predicts bone on most of them
  (the sacrum, cut and left-out vertebrae). It predicts none on C1 and C2, so the top of the spine is unaffected.
- At the lumbosacral junction this does two things:
  1. The sacrum becomes its own instance, and its colour boundary with L5 is slightly off (median 0.9 ml), which
     counts as an extra (section 1).
  2. It **changes the colours of the 2-3 vertebrae above it**. Kept fragments by level, G vs G + 255 bone:
     L3 0 -> 8, L4 0 -> 17, L5 0 -> 12, L6 0 -> 3, while cervical and thoracic stay the same. Some are not slivers
     but 10-20 ml wrong-colour patches (sub-verse612 L4: 27 %; sub-verse559 L3 and L4). See
     `results/figures/sub-verse559.png` and `sub-verse612.png`: in L4 the colour changes along a horizontal line,
     and L3 has a band of another colour.
     The fair count cannot remove these, which is why G + 255 bone stays at fair 0.719 (0.896 after merging).
     All clean also drops (0.948 -> 0.875; split 6 -> 12, merged 10 -> 15).
- The 8 scans without lumbar vertebrae lose nothing (count ok 0.75 -> 0.75), because there is no sacrum.

The window alignment agreement drops in a few scans (worst-window agreement < 0.9: 7 stage 1 scans vs 3 with GT
input). But 30 of the 39 failing scans still align at >= 0.95. The new bone changes what the network predicts
near it; it is not mainly a window-alignment failure.

## 4. RSNA (external test, C1-T4, no sacrum)

| input | count ok | fair | all clean | + merge < 3 ml |
|---|---|---|---|---|
| G kept parts | 0.977 | 0.977 | 0.977 | 1.000 |
| P (stage 1) | 0.908 | 0.920 | 0.874 | 0.920 |
| P minus G's 255 voxels | 0.954 | 0.954 | 0.908 | 0.966 |
| P, only on G's kept bone | 0.966 | 0.966 | 0.943 | |
| G + P's bone on 255 | 0.943 | 0.966 | 0.943 | 0.966 |

The drop is smaller and has two causes of about equal size: the unseen bone (a T1 / T3 that the GT left 255, and
a cut vertebra at the bottom), and part-label errors in the cervical spine (most extra pieces are in C3-C5). These cause real separation errors there (all clean 0.977 -> 0.908
even without the 255 bone).

## 5. The count is also noisy

- The GT-input failures are almost all 1-2 ml colour fragments: merging pieces < 3 ml lifts GT input from 0.896
  to 0.979 (RSNA 0.977 -> 1.000).
- The crop alone moves the count. GT input: stage1-style crop (around the input bone) 0.927 vs the shared crop
  0.896. Stage 1 input: 0.594 vs 0.490.
- Moving the 1.5 mm grid by 1 or 2 voxels at 0.7 mm (shared crop): GT input 0.896 / 0.927 / 0.927 (4 scans
  change); stage 1 input 0.490 / 0.521 / 0.521, fair 0.771 at all three (7-8 scans change). That is about +-3
  points of noise, far smaller than the 0.3-0.4 gap between the two inputs.

So stage 1 and GT input should be compared on the same crop, ideally averaged over grid shifts, and with small
pieces merged.

## 6. Fixes

**A. Merge small pieces at inference (no retraining).** Pieces < 3 ml that touch another vertebra join the
one they share the most boundary with. Real vertebrae are >= 5.5 ml (the smallest kept: 6.4 ml). On the saved
stage 1 masks (`postproc.py`, stage 1's own crop):

| stage 1, VerSe test | count ok | fair | whole count ok | whole detected | whole Dice |
|---|---|---|---|---|---|
| as now | 0.594 | 0.865 | 0.458 | 0.972 | 0.908 |
| merge < 3 ml | 0.656 | **0.958** | 0.635 | 0.972 | 0.907 |

In the code, this means raising colour_instances' merge size from MIN_INST_ML = 0.5 ml to 3 ml, while keeping
0.5 ml as the counting threshold in score_instances. It helps GT input just as much (0.896 -> 0.979). Merging
cannot fix the large wrong-colour patches of section 3.

**B. Score stage 1 fairly.** With GT input, four_colour is never asked about the sacrum or the cut and left-out
vertebrae. In stage 1 it is, and producing an instance for them is correct: a later naming stage can use the sacrum.
So the kept count should not count predicted vertebrae that lie mostly on GT 255 bone, as the whole scoring
already does. This changes no prediction; it makes the two numbers comparable (0.594 -> 0.865, 0.958 with A).

**C. Fix the cause: train four_colour with that bone in the input** (train on what stage 1 gives it).
- Run the components model on VerSe train + val (278 scans, about 1.5 h). Use its prediction **only on GT 255
  voxels**: it never saw labels there, so its output on train scans looks like its output on test scans.
- Training input = GT kept parts + predicted parts on GT 255 voxels (the "G + 255 bone" row, at training time).
- Target: kept voxels as now. 255 voxels with a GT level (L6, T13, cut vertebrae, geometry failures, C1/C2 when
  predicted) get their slot colour. The sacrum (no level, below the last lumbar) gets the next slot (VERSE_ORDER
  already has S1 / sacrum slots), or IGNORE.
- Keep the existing corruptions. Optionally use the full predicted mask in part of the windows, for the RSNA
  part-label errors.
- Expected: G + 255 bone behaves like G (section 2 says the bone is the whole effect). Cost: about 1.5 h of
  inference + about 5.5 h of training (100 epochs). Check on VerSe val first, then stage 1 on both test sets.

**D. Alternative to C: remove the bone before four_colour.** Give the components model a sacrum class (labels from
the zero-shot TS sacrum) and drop that class from the four_colour input. Measured ceiling: "P minus G's 255 voxels"
= 0.896 (0.938 with A). Drawbacks: the sacrum disappears from the output, though it is the natural anchor for
naming the levels later; the other 255 bone (cut, left-out vertebrae) cannot be learned as a class; and it needs
new labels and a components retraining.

Recommended order: A + B now (minutes, no training), then C.

## Files

- `extras.py` -> `results/extras.csv`, `extras_scans.csv`: the stage 1 extras and where they lie
- `ablation.py` -> `results/ablation_<set>_<crop>_s<shift>[_m3].csv` (+ `ablation_extras_...`): input mixtures
- `postproc.py` -> `results/postproc_verse_test.csv`: merge rules on the saved stage 1 masks
- `figure.py` -> `results/figures/<scan>.png`: G vs G + 255 bone, sagittal
