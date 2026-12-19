# Swin UNETR

**Papers:**
- A. Hatamizadeh, V. Nath, Y. Tang, D. Yang, H. R. Roth, D. Xu. *Swin UNETR: Swin Transformers for Semantic
  Segmentation of Brain Tumors in MRI Images.* BrainLes workshop, MICCAI 2021 (LNCS 12962, 2022).
  https://arxiv.org/abs/2201.01266
- Y. Tang, D. Yang, W. Li, H. R. Roth, B. Landman, D. Xu, V. Nath, A. Hatamizadeh. *Self-Supervised Pre-Training
  of Swin Transformers for 3D Medical Image Analysis.* CVPR 2022. https://arxiv.org/abs/2111.14791

**Code:**
- https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR/BTCV
- https://monai.io/research/swin-unetr
- The model is `monai.networks.nets.SwinUNETR`, added to MONAI in 2022
  (https://github.com/Project-MONAI/MONAI/pull/4074). MONAI 1.5.1 from the project environment.

## What runs here

`../common/trainers/nnUNetTrainerSwinUNETR.py` follows the MedNeXt code base's Swin UNETR baseline
(`nnUNetTrainerV2_SwinUNETR_128x128x128`). nnU-Net Revisited integrates SwinUNETR into the nnU-Net framework the
same way.

| | |
|---|---|
| network | MONAI SwinUNETR, feature_size 48, no gradient checkpointing, no deep supervision |
| optimiser | AdamW lr 1e-4, weight decay 3e-5, eps 1e-4; poly decay; 1000 epochs × 250 iterations |
| plans | `nnUNetPlans_1mm128`: 1.0 mm isotropic, patch 128³, batch 2 |
| data | `Dataset701_VerSeOfficial` (the 141 train + 120 val scans of `../split.csv`); fold 0 = the official split |
| loss, augmentation | nnU-Net v2's (Dice + CE, mirroring, rotation, scaling, intensity …) |
| hardware | 2 V100 per job (DDP, 1 sample per GPU); 1-day jobs chained with exit 75 |
| test | checkpoint_final, mirroring TTA (as trained), tile step 0.5 |

Reference cost from nnU-Net Revisited (Table 1, one A100): 13.1 GB VRAM and 15 h of training.

## Run (cluster, `-c` is the default)

Step by step, with what to check after each job: [RUN.md](RUN.md).

```bash
cd baseline/models && sbatch prepare_nnunet.sh      # once, shared with the other nnU-Net baselines
cd swin_unetr && sbatch training.sh
sbatch test.sh
```

## Differences from the papers

1. **nnU-Net framework instead of MONAI's BTCV script** (its data loading, augmentation, loss and sliding
   window), as in the MedNeXt and nnU-Net Revisited comparisons. The BTCV script's settings (1.5 × 1.5 × 2.0 mm,
   patch 96³) were made for abdominal organs.
2. **From scratch, without the self-supervised pre-trained weights** (CVPR 2022). nnU-Net Revisited trains
   every method from scratch; it names pre-training only for the proposed method as a benchmarking pitfall. Here,
   no trained baseline uses outside data, apart from TotalSegmentator, which is the explicit pre-trained baseline.
3. **One model on the official split** (train 141 / val 120), not a cross-validation ensemble.
4. **Job handling and prediction** as described in `../nnunet_resenc_l/README.md`.

## Outputs

- `<out>/nnUNet/nnUNet_results/Dataset701_VerSeOfficial/nnUNetTrainerSwinUNETR__nnUNetPlans_1mm128__3d_fullres/fold_0/`
- `<out>/predictions/swin_unetr/final/<set>/`
- `../evaluation/results/swin_unetr/final/<set>/`
