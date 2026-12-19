# nnU-Net ResEnc L

**Papers:**
- F. Isensee, T. Wald, C. Ulrich, M. Baumgartner, S. Roy, K. Maier-Hein, P. F. Jäger. *nnU-Net Revisited: A Call
  for Rigorous Validation in 3D Medical Image Segmentation.* MICCAI 2024. https://arxiv.org/abs/2404.09556
- F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein. *nnU-Net: a self-configuring method for
  deep learning-based biomedical image segmentation.* Nature Methods 18, 203–211 (2021).
  https://doi.org/10.1038/s41592-020-01008-z

**Code:** https://github.com/MIC-DKFZ/nnUNet (nnunetv2 2.8.1 from the project environment, unmodified). The
ResEnc presets are nnU-Net's own `nnUNetPlannerResEncL` / `nnUNetResEncUNetLPlans`.

## What runs here

| | |
|---|---|
| data | `Dataset701_VerSeOfficial`: the 141 train + 120 val scans of `../split.csv`, prepared CT at 0.7 mm (HU clipped to [-200, 1800]); fold 0 = the official split |
| plans | `nnUNetResEncUNetLPlans`, 3d_fullres. The planner targets a 24 GB GPU at the data's 0.7 mm spacing. On the smoke subset it chose patch 256 × 192 × 128, batch 2, ResidualEncoderUNet with blocks (1, 3, 4, 6, 6, 6); the cluster run plans on all 261 scans |
| trainer | `nnUNetTrainerBaseline` = nnU-Net's `nnUNetTrainer` (SGD lr 1e-2, Nesterov momentum 0.99, weight decay 3e-5, poly decay, 1000 epochs × 250 iterations, Dice + CE with deep supervision, nnU-Net's augmentation including mirroring). Only the job handling differs; see below |
| hardware | 2 V100 per job (DDP: the batch of 2 is split, 1 per GPU); 1-day jobs chained with exit 75 |
| test | checkpoint_final, mirroring TTA (as trained), tile step 0.5, Gaussian weighting |

Reference cost from nnU-Net Revisited (Table 1, one A100): 22.7 GB VRAM and 35 h of training on their datasets.

## Run (cluster, `-c` is the default)

Step by step, with what to check after each job: [RUN.md](RUN.md).

```bash
cd baseline/models && sbatch prepare_nnunet.sh      # once, shared with MedNeXt, Swin UNETR, TotalSegmentator
cd nnunet_resenc_l && sbatch training.sh            # resumes by itself; exit 75 queues the next job
sbatch test.sh                                       # after training: VerSe test + RSNA level maps and scores
```

## Differences from the paper

1. **One model on the official split**: train 141 scans, val 120 scans (nnU-Net's validation pseudo-Dice and
   checkpoint_best). nnU-Net Revisited reports a 5-fold cross-validation and nnU-Net ensembles the folds; here,
   every method is one model trained on the same official split, tested on held-out test sets.
2. **Job handling** (`common/trainers/nnUNetTrainerBaseline.py`). Training itself is unchanged.
   - checkpoint_latest is saved every 5 epochs instead of 50.
   - The trainer stops before the job's time ends and the next job resumes.
   - There is no torch.compile.
   - nnU-Net's final validation is skipped; `test.py` evaluates on the test sets instead.
3. **Prediction in bounded memory** (`common/nnunet_predict.py`). This lets the largest scans (1.4 G voxels at
   0.7 mm) fit; nnU-Net's own export would need > 100 GB.
   - nnU-Net's preprocessing and sliding window run on overlapping slabs with half-patch margins (one slab when
     the logits fit in `--slab-gb`).
   - The logits are interpolated to the 0.7 mm grid as nnU-Net's export does, but only where a neighbour is not
     background. Where all 8 neighbours are background, the interpolation cannot change the class.
   - Check: with TotalSegmentator's model on 2 scans (one RSNA, one VerSe), 0.02 % and 0.27 % of the foreground
     voxels differ from nnU-Net's own `predict_single_npy_array` export.

## Outputs

- `<out>/nnUNet/nnUNet_results/Dataset701_VerSeOfficial/nnUNetTrainerBaseline__nnUNetResEncUNetLPlans__3d_fullres/fold_0/`
- `<out>/predictions/nnunet_resenc_l/final/<set>/`
- `../evaluation/results/nnunet_resenc_l/final/<set>/`
