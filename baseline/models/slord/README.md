# SLoRD: Structural Low-Rank Descriptors (stage 2 on the MedNeXt baseline)

**Paper:** X. You, Y. Lou, M. Zhang, J. Yang, Y. Gu. *SLoRD: Structural Low-Rank Descriptors for Shape Consistency
in Vertebrae Segmentation.* IEEE Journal of Biomedical and Health Informatics, 2025,
https://doi.org/10.1109/jbhi.2025.3574279; preprint https://arxiv.org/abs/2407.08555 (v3 used here).

**Code:** https://github.com/AlexYouXin/SLoRD-VerSe (first_stage/, second_stage/, contour_descriptors/). It was
read at commit 0d1f5de (2025-07-06) and re-implemented here.
- The repository has no licence file, so no code is copied.
- It lacks the encoder module (`vit_seg_modeling_resnet_skip`), so it does not run as released.

## Method

SLoRD is a two-stage method:
1. **Stage 1:** any multi-class segmentation network gives a coarse level map.
2. **Stage 2:** a network refines that map, in windows of three consecutive vertebrae. For each of the three
   vertebrae it predicts:
   - a **spherical centroid** (Eq. 6: the mask voxel closest on average to the outer boundary, with a small pull
     toward the tip of the spinous process);
   - **k = 200 coefficients** of a low-rank contour basis. A contour is the radius ρ on a 5° angle grid
     (72 θ × 37 φ = 2,664 directions) around the centroid. The basis is the SVD of the contours of all training
     vertebrae (Eq. 3–5).

   Training losses: Dice + cross-entropy on the binary mask of the three vertebrae, MSE on the centroids, and,
   after epoch 100, a contour loss (Eq. 9–10). The contour loss is the mean distance from each predicted contour
   point to the nearest outer-boundary point of the true vertebra.

Inference (Sec. III-D):
- Each coarse instance gives Gaussian position prompts (Eq. 7–8).
- Windows are centred on each instance. The predicted contours are filled.
- Binarised attention (Eq. 12–13) keeps the coarse foreground and relabels it by the filled contours.

Here, stage 1 is the **MedNeXt L k3 baseline** of this comparison (`../mednext`). Its level maps of each test set
are refined. Results are reported as `slord`.

## Run order (cluster, `-c` is the default; main project environment, as the nnU-Net baselines)

Step by step, with what to check after each job: [RUN.md](RUN.md).

```bash
cd baseline/models/slord
sbatch prepare.sh     # 1 mm volumes + geometry of the 261 train/val scans, basis from train only (CPU; resumable)
sbatch training.sh    # 2 GPUs (DDP), 400 epochs; exit 75 -> the next job resumes from checkpoint_latest
# after ../mednext/test.sh has written the MedNeXt level maps of verse_test and rsna:
sbatch test.sh        # refined level maps + scores (checkpoint_final)
```

Other options:
- `test.py --checkpoint best` uses the checkpoint with the lowest val contour distance.
- `test.py --coarse totalsegmentator_zs` refines another model's maps. Results go to `slord_on_<model>`.

## Settings

| | here | paper / authors' code |
|---|---|---|
| grid | 1 mm isotropic, from the prepared 0.7 mm scans | 0.8262 × 0.8262 × 1 mm (VerSe 2020), 1 × 1 × 1.998 mm (VerSe 2019) |
| patch | 128 × 128 × 112 voxels (I, P, L) = mm, centred on the middle vertebra's spherical centroid + random shift in [-5, 5] voxels, 3 repeats per triplet per epoch | code: 112 × 128 × 64 voxels; shift [-5, 5], 3 repeats (paper) |
| input | CT / 1000 (HU clipped to [-200, 1800]) + 3 Gaussian prompts; augmentation: intensity shift ±0.1 and scale × U(0.9, 1.1), each with p = 0.5 | same (code: intensity shift ±0.1 and scale × U(0.9, 1.1), p = 0.5 each; its rotations and flips are commented out) |
| descriptor | 5° grid, 2,664 directions, R0 = √300, basis rank k = 200 from the **train** vertebrae only | s = 5°, k = 200 |
| network | encoder1 + ResNetV2 (2, 3, 3 units) + mask / coefficient / centre decoders as in second_stage/networks; 10.55 M parameters | "encoder of 3D UNet with only 5.15 M parameters" |
| loss | 0.5 CE + 0.5 Dice (class weights 0.2 / 0.8) + centroid MSE + contour loss from epoch 101 (weights 1, 1) | same (code: lamb1 = lamb2 = 1, contour after epoch 100) |
| optimiser | AdamW 5e-4, weight decay 1e-5, 10-epoch linear warm-up, cosine decay, 400 epochs, AMP | paper: AdamW 5e-4, wd 1e-5, warm-up + cosine, 400 epochs; code: lr 1e-5, cosine warm restarts every 25 epochs |
| batch | 16 = 2 GPUs × 8 (DDP); on GPUs < 28 GB 2 × 4 with gradient accumulation | 16 = 2 V100 × 8 (DataParallel) |
| checkpoint tested | checkpoint_final (best = lowest val contour distance, also saved) | not stated |

## Differences from the paper, and why

1. **Stage 1 is our MedNeXt L k3** (61.8 M parameters, the MedNeXt baseline of this comparison). The paper's
   stage 1 was smaller: the paper gives 10.53 M parameters; the code builds the MedNeXt-M configuration
   (exp_r 2–4, 3–4 blocks, kernel 3, no deep supervision). It used patch 128 × 160 × 96, 1,000 epochs, batch 2.
   With our setup, SLoRD's gain is measured over the strongest MedNeXt of the comparison.
2. **Training prompts come from the ground truth.**
   - Each prompt is the centre of mass with N(0, 2) voxel jitter (clipped to ±5) and extents × U(0.9, 1.1).
   - The paper builds training prompts from the coarse predictions of several stage-1 checkpoints, to simulate
     imprecise boundaries. The noise does the same here without extra stage-1 runs on the training scans.
   - At test time the prompts come from the MedNeXt maps, as in the paper.
3. **One 1 mm grid** for the mixed VerSe 2019 + 2020 split. The paper used one anisotropic grid per release. On
   this grid, the 128 × 128 × 112 mm patch holds three lumbar vertebrae with context.
4. **Rebuilt encoder.** The ResNetV2 the code imports is not in the repository. It is rebuilt as TransUNet's
   ResNetV2 in 3D (pre-activation bottlenecks, weight-standardised convolutions, GroupNorm), with the widths the
   released decoders need. This gives 10.55 M parameters, against the paper's 5.15 M.
5. **Contour fill.**
   - ρ is found by ray casting: the farthest mask point along each direction, as the paper defines it. The code
     instead bins boundary voxels by angle.
   - A contour is filled as the voxels within ρ of the centre in their direction. For a star-shaped contour,
     this is the volume that the paper's marching cubes + voxelisation encloses.
   - A voxel inside several contours goes to the one it is deepest in (smallest r / ρ). The paper does not
     state a rule for overlaps.
6. **Normalised coefficients.**
   - The coefficient head predicts z-scored coefficients (mean and standard deviation of the train
     vertebrae); they are de-normalised before the basis.
   - As in Eq. 11, the coefficients have no loss of their own; they are trained through the contour loss.
7. **Learning rate as the paper states** (5e-4, warm-up, cosine). The released code's lr of 1e-5 with warm
   restarts is not used.
8. **Shared test protocol:** checkpoint_final, VerSe official test (113) and RSNA2022 (87), scored by
   `common/evaluate.py`, as every baseline.

## Checks done (DGX Spark)

- **Representation ceiling.** Inputs: sub-verse207 (C1–T1), coarse map = ground truth, and network outputs =
  the true spherical centroids and contours. The inference geometry (windows → contours → fill → binarised
  attention) then gives:
  - per-vertebra Dice 0.914 (C1, a ring that is not star-shaped from its centroid) to 0.972;
  - 94.8 % of the ground-truth foreground kept;
  - 92.7 % of the foreground with the right label.

  A trained model cannot exceed this. The rank-200 basis adds its reconstruction error, which `prepare.py`
  writes to `prepared/basis.json` for the val vertebrae.
- On a smoke subset, prepare, training (including a resume after the time budget stopped a run) and test ran
  end to end. The test used zero-shot TotalSegmentator maps as the coarse input: no MedNeXt was trained here.
- **Not run here:** DDP on the cluster's V100s. Estimate: ~263 iterations per epoch and 4–5 min per epoch on
  2 GPUs, so 400 epochs ≈ 30 h (2 chained jobs).

## Files

| file | what |
|---|---|
| geometry.py | spherical centroid, descriptor ρ, basis, contour fill |
| data.py | 1 mm volumes, per-vertebra geometry, triplet patches, Gaussian prompts |
| network.py | the stage-2 network |
| prepare.py / .sh | data preparation + basis (CPU) |
| training.py / .sh | training (2 GPUs, DDP) |
| test.py / .sh | refinement of the coarse level maps + scores |

Outputs:
- `<out>/slord/prepared/` (~3–6 GB);
- `<out>/slord/runs/slord/` (log.txt, history.json, checkpoint_{latest,best,final}.pth);
- `<out>/predictions/slord/<checkpoint>/<set>/`;
- `../evaluation/results/slord/<checkpoint>/<set>/`.
