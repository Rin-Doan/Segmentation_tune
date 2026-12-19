# TotalSegmentator: zero-shot and fine-tuned

**Paper:** J. Wasserthal, H.-C. Breit, M. T. Meyer, M. Pradella, D. Hinck, A. W. Sauter, T. Heye, D. T. Boll,
J. Cyriac, S. Yang, M. Bach, M. Segeroth. *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT
Images.* Radiology: Artificial Intelligence 5(5), e230024 (2023). https://arxiv.org/abs/2208.05868

**Code:** https://github.com/wasserth/TotalSegmentator.
- The weights are TotalSegmentator v2's vertebrae model:
  `Dataset292_TotalSegmentator_part2_vertebrae_1532subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres`, in
  `<data>/totalsegmentator_weights/` (`common/config.py` PATHS 'ts').
- This is the model the TotalSegmentator tool runs for the vertebrae today. The paper describes v1: 104
  structures, 1,204 CTs.

Two rows of the comparison:

| row | what | training |
|---|---|---|
| `totalsegmentator_zs` | the model as TotalSegmentator runs it: 1.5 mm, no mirroring, tile step 0.5 | none |
| `totalsegmentator_ft` | the same network fine-tuned on the 141 train scans (`../common/trainers/nnUNetTrainerTSFinetune.py`) | nnU-Net's recipe from TotalSegmentator's weights |

Run order of both rows, with what to check after each job: [RUN.md](RUN.md).

## Zero-shot

Level maps of VerSe test (113) and RSNA2022 (87):
- TotalSegmentator's classes are mapped to VerSe numbers.
- S1 (26) and sacrum (27) are kept, as in training_original's TotalSegmentator rows. The scoring does not count
  them as extra vertebrae when they lie on unannotated bone.
- Results go to `../evaluation/results/totalsegmentator_zs/final/<set>/`.

```bash
cd baseline/models/totalsegmentator && sbatch zero_shot.sh     # 1 GPU, no training, no prepare step needed
```

## Fine-tuned

| | |
|---|---|
| start | every weight of Dataset292. The output layer is mapped class by class: C1 … L5 from TotalSegmentator's rows, L6 starts as L5 and T13 as T12; its S1 / sacrum rows are dropped because VerSe labels neither |
| plans | `nnUNetPlans_TS`: TotalSegmentator's own plans (1.5 mm, patch 128³, batch 2, PlainConvUNet, its CT normalisation), moved onto `Dataset701_VerSeOfficial` |
| trainer | nnU-Net's `nnUNetTrainer` recipe (SGD lr 1e-2, poly, 1000 epochs × 250 iterations, Dice + CE with deep supervision), **without mirroring**, as TotalSegmentator was trained (`nnUNetTrainerNoMirroring`) |
| data | the 141 train + 120 val scans of `../split.csv`; fold 0 = the official split |
| hardware | 2 V100 per job (DDP, 1 sample per GPU); 1-day jobs chained with exit 75 |
| test | checkpoint_final, no mirroring TTA (as trained), tile step 0.5 |

```bash
cd baseline/models && sbatch prepare_nnunet.sh      # once (includes the nnUNetPlans_TS preprocessing)
cd totalsegmentator && sbatch training.sh
sbatch test.sh
```

## Notes

- Fine-tuning uses the same recipe as training from scratch (lr 1e-2, no warm-up, no frozen layers). This is
  what `nnUNetv2_train -pretrained_weights` does.
- Both rows see the same prepared scans as every model here, clipped to [-200, 1800] HU, not raw CT. Air and lung
  therefore appear as -200 HU, unlike in TotalSegmentator's training data. This matters for the zero-shot row;
  the fine-tune can adapt to it.
- **Job handling and prediction** as described in `../nnunet_resenc_l/README.md`.

## Outputs

- Fine-tune: `<out>/nnUNet/nnUNet_results/Dataset701_VerSeOfficial/nnUNetTrainerTSFinetune__nnUNetPlans_TS__3d_fullres/fold_0/`
- `<out>/predictions/totalsegmentator_{zs,ft}/final/<set>/`
- `../evaluation/results/totalsegmentator_{zs,ft}/final/<set>/`
