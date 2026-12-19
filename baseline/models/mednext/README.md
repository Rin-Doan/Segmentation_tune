# MedNeXt L, kernel 3

**Paper:** S. Roy, G. Koehler, C. Ulrich, M. Baumgartner, J. Petersen, F. Isensee, P. F. Jaeger, K. Maier-Hein.
*MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation.* MICCAI 2023.
https://arxiv.org/abs/2303.09975

**Code:** https://github.com/MIC-DKFZ/MedNeXt (Apache-2.0).
- The architecture is vendored in `../common/trainers/mednextv1/`, from commit 0b78ed8, with its LICENSE.
- Changes there are marked `baseline:`. Gradient checkpointing uses `use_reentrant=False`, which DDP and current
  torch need; the computation is unchanged.

## What runs here

The official trainer is nnU-Net v1's `nnUNetTrainerV2_MedNeXt_L_kernel3`. It is ported to nnU-Net v2 as
`../common/trainers/nnUNetTrainerMedNeXtL3.py`:

| | |
|---|---|
| network | MedNeXt L: n_channels 32, expansion ratios [3, 4, 8, 8, 8, 8, 8, 4, 3], blocks [3, 4, 8, 8, 8, 8, 8, 4, 3], kernel 3, residual up/down-sampling, gradient checkpointing outside the blocks; 61.8 M parameters (paper) |
| deep supervision | all 5 outputs, weights 1, 1/2, …, 1/16, normalised (as the v1 trainer) |
| optimiser | AdamW lr 1e-3, weight decay 3e-5, eps 1e-4; poly decay; 1000 epochs × 250 iterations |
| plans | `nnUNetPlans_1mm128`: 1.0 mm isotropic, patch 128³, batch 2 (the paper's setting) |
| data | `Dataset701_VerSeOfficial` (the 141 train + 120 val scans of `../split.csv`); fold 0 = the official split |
| loss, augmentation | nnU-Net v2's (Dice + CE, mirroring, rotation, scaling, intensity …) |
| hardware | 2 V100 per job (DDP, 1 sample per GPU); 1-day jobs chained with exit 75 |
| test | checkpoint_final, mirroring TTA (as trained), tile step 0.5 |

Reference cost from nnU-Net Revisited (Table 1, one A100): 17.3 GB VRAM and 68 h of training.

## Run (cluster, `-c` is the default)

Step by step, with what to check after each job: [RUN.md](RUN.md).

```bash
cd baseline/models && sbatch prepare_nnunet.sh      # once, shared with the other nnU-Net baselines
cd mednext && sbatch training.sh
sbatch test.sh                                       # also the coarse input of ../slord/test.sh
```

## Differences from the paper

1. **Framework:** MedNeXt was written for nnU-Net v1. Here it runs in nnU-Net v2, like the other baselines, so
   the data augmentation and sampling are v2's. The network, loss weights, optimiser and schedule are those of
   the v1 trainer. k3 needs no UpKern initialisation (UpKern is only for k5).
2. **One model on the official split** (train 141 / val 120), not a 5-fold ensemble, as every baseline here.
3. **Job handling and prediction** as described in `../nnunet_resenc_l/README.md`: checkpoints every 5 epochs,
   stop and resume across jobs, no torch.compile, and bounded-memory prediction.

## Outputs

- `<out>/nnUNet/nnUNet_results/Dataset701_VerSeOfficial/nnUNetTrainerMedNeXtL3__nnUNetPlans_1mm128__3d_fullres/fold_0/`
- `<out>/predictions/mednext_l_k3/final/<set>/`
- `../evaluation/results/mednext_l_k3/final/<set>/`
