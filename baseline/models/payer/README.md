# Payer et al. 2020: SpatialConfiguration-Net + U-Net (coarse to fine)

**Paper:** C. Payer, D. Štern, H. Bischof, M. Urschler. *Coarse to Fine Vertebrae Localization and Segmentation
with SpatialConfiguration-Net and U-Net.* VISAPP 2020 (Proc. 15th VISIGRAPP, vol. 5), pp. 124–133.
https://www.scitepress.org/Papers/2020/89752, DOI 10.5220/0008975201240133. It is the authors' method for the VerSe
challenges (overview: Sekuboyina et al., Med. Image Anal. 2021, https://arxiv.org/abs/2001.09193); the same code was
their VerSe 2020 entry.

**Code:** https://github.com/christianpayer/MedicalDataAugmentationTool-VerSe (folder verse2020/), on the
framework https://github.com/christianpayer/MedicalDataAugmentationTool. Both are copied into `vendor/`
(GPL-3.0; commits and changes in [PATCHES.md](PATCHES.md)). The authors' trained weights (their docker/ folder) are
**not** used: all three networks are trained here on our split.

## Method (as the authors' code runs it)

| stage | network | input | output |
|---|---|---|---|
| 1. spine localization | U-Net, 5 levels, 96 filters (5.7 M parameters) | whole CT at 8 mm | heatmap of the spine → bounding box |
| 2. vertebrae localization | SpatialConfiguration-Net, 4 levels, 96 filters, spatial part at 1/4 (7.0 M) | the box (+64 mm) at 2 mm, tiles of up to 128 × 128 × 448 voxels | 26 landmark heatmaps (C1–L6, T13) → local maxima → graph post-processing (anatomical order, the inter-vertebra distance and direction statistics) |
| 3. vertebrae segmentation | U-Net, 5 levels, 96 filters (5.7 M) | 128 × 128 × 96 mm crop at 1 mm around each landmark + its heatmap | binary mask of that vertebra; masks are resampled to the input grid and merged by maximum probability |

Training: batch 1, Adam 1e-4 decayed exponentially (×0.1 over the run), mixed precision, gradient clipping at a
multiple of the moving-average gradient norm.
- Iterations: 10,000 (spine localization), then 50,000 for each of the other two stages.
- Augmentation: translation, rotation, scaling, flip, elastic deformation, and intensity shift, scale and gamma.
- Losses:
  - stages 1 and 2: L2 on heatmaps (heatmap σ 3);
  - stage 3: sigmoid cross-entropy.
- The final networks are the ones at the last iteration.

## Setup: own environment

The code needs TensorFlow with Keras 2. This folder is therefore its own uv project (`pyproject.toml`, `uv.lock`,
`.python-version` = 3.11):
- `tensorflow[and-cuda]==2.15.1` on x86_64, which brings the CUDA 12.2 libraries from pip;
- numpy 1.26, SimpleITK 2.3, and the code's other packages.

Install it once on a login node, which has internet (several GB, mostly the CUDA libraries):

```bash
cd /home/s222440401/project/segmentation/baseline/models/payer
UV_CACHE_DIR=/vast/s222440401/.cache/uv \
UV_PROJECT_ENVIRONMENT=/vast/s222440401/segmentation/baseline/payer_venv \
uv sync
```

The SLURM scripts run `uv run <script>.py -c` in this folder with
`UV_PROJECT_ENVIRONMENT=/vast/s222440401/segmentation/baseline/payer_venv`, not the main environment and not a
`.venv` under the home directory.
The scripts import `../common` (config, evaluate, jobs), which needs only numpy, scipy and nibabel.

## Run order (cluster, `-c` is the default)

Step by step, with what to check after each job: [RUN.md](RUN.md).

```bash
cd baseline/models/payer
sbatch prepare.sh            # CPU work, 8 workers; estimated under 2 h; resumable
sbatch training.sh           # the three stages in order, one GPU; exit 75 -> next job resumes
#   or side by side: sbatch training.sh --stage spine_localization   (likewise vertebrae_localization,
#   vertebrae_segmentation)
sbatch test.sh               # after all three stages: VerSe test + RSNA2022 label maps and scores
```

The first GPU run happens on the cluster, because the DGX Spark (aarch64) has no CUDA build of TensorFlow 2.15. A
short check before the real run:

```bash
sbatch training.sh --iters 300 --hours 2
```

It writes to `runs/<stage>_iters300/`, so the real runs are not touched. Look at `train.csv` for the iteration
times and at the job log for GPU memory errors, then delete those folders. `test.sh --iters 300 --limit 3` tests
that short run and writes its results as `payer_iters300`.

## What happens where

**prepare.py** (`<out>/payer/verse2020_dataset/`, about a third of the size of the prepared VerSe images, ~30 GB)
- Writes every train (141) and val (120) scan of `split.csv` in the authors' format (see data.py): RAI orientation,
  origin 0, identity direction, smoothing σ 0.75 mm, clamping (their preprocess.py), int16 CT and uint8 `_seg`.
  The source is the same prepared 0.7 mm scans that every baseline uses (HU clipped to [-200, 1800]), so no
  resampling is involved.
- Landmarks are the centres of mass of the ground-truth labels (whole vertebra). Every label of a scan is included.
- `setup/cv/0/train.txt` and `val.txt` hold our train and val split.
- `units_distances.pickle` holds the landmark-graph statistics (direction and mean distance of each allowed
  transition). They come from the train ground truth. A transition with fewer than 3 train pairs keeps the
  authors' value. For C6→T1, T11→L1 and T13→L1, the statistics of the regular step into the same vertebra are used,
  as in the authors' pickle. `possible_successors.pickle` is the authors' own file.
- The inference inputs are written the same way: `images_verse_test/` (113 scans) and `images_rsna/` (87).

**training.py** runs the authors' three training scripts, with their hyperparameters, in `<out>/payer/runs/<stage>/`:
- Output files: `weights/ckpt-<iteration>` (every 5,000 iterations and at the end), `train.csv` (every 100
  iterations) and `done.json`.
- Resume: when a job runs out of time it saves and exits 75, and the next job continues from that checkpoint. The
  optimizer state, the loss scale and the gradient-norm average are all restored.
- A watchdog exits 75 when no `train.csv` has changed for 60 min (a hung job).

**test.py** runs the authors' inference scripts in the order of their Docker pipeline:
- **Stage 1:** spine localization on every scan of the set.
- **Stage 2:** vertebrae localization and post-processing on every scan.
- **Stage 3:** segmentation, one scan at a time. Each scan's label map is converted back to the 0.7 mm (I, P, L)
  grid and saved to `<out>/predictions/payer/final/<set>/`.

After that, `common/evaluate.py` scores the set into `evaluation/results/payer/final/<set>/`.
- A scan where a stage found nothing gets an empty map. `run.json` lists it, and it is scored as missed.
- Resumable: done scans are skipped; when a job is restarted, stages 1–2 are run again for the scans that are left.

## Differences from the paper / the authors' runs

1. **Data and split:** the training data is our 141 train scans, at 0.7 mm and clipped to [-200, 1800] HU, which
   is the same input every baseline gets. The authors trained on the VerSe 2020 training set, using 3-fold CV plus
   a run on all of it.
   - Val (120 scans) is not used: the authors pick no checkpoint, the final iteration is used, and their
     in-training test on val only logged scores.
   - Test sets: VerSe official test (113) and RSNA2022 (87, external).
2. **Padding:** outside the scan, the resampling pads with -200 HU (air in the clipped CT) instead of -1024 HU.
   This avoids an artificial edge where the scan ends.
3. **Landmark-graph statistics** come from our train ground truth instead of the authors' pickle (see prepare.py).
   On the ground-truth landmarks of 3 smoke-test scans, the post-processing made the same decisions with either pickle.
4. **Software:** TensorFlow 2.15 instead of 2.2, with the API renames in PATCHES.md. The Adam optimizer is
   `tf.keras.optimizers.legacy.Adam`, which is TF 2.2's Adam.
5. **Data loading:** there is no separate Pyro data server. Augmentation runs in tf.data threads of the training
   process; with 4 threads it takes 0.15–0.5 s per sample even on the largest scans.
6. **Inference:** the same code and settings as the authors' Docker image:
   - mixed precision on GPU, channels_last;
   - input smoothing σ 0.75 mm in their Dataset on top of preprocess.py's;
   - no test-time augmentation.

   The only difference is that the output goes to our evaluation grid, not to the original VerSe image.

## Checks done (DGX Spark, CPU TensorFlow, smoke subset of 4 train / 2 val / 1 VerSe test / 1 RSNA scans)

- **prepare:** labels round-trip exactly, and the landmark CSV coordinates match SimpleITK's physical points of
  the label centroids. Inter-vertebra distances match the raw VerSe files to within 0.2 mm (2 scans checked).
- **training:** all three stages run.
  - A run stopped by the time budget (exit 75) resumes correctly: iteration counter, Adam moments (correlation
    0.9999 with the saved ones) and the gradient-norm average are all restored.
  - Checkpoints restore into the inference networks with `assert_existing_objects_matched`.
- **Stage-3 geometry:** with ground-truth landmarks and a stand-in network that returns the landmark heatmap, the
  label map converted back to our grid puts each vertebra's ball within 0.02 mm of that vertebra's ground-truth
  centroid.
- **Whole chain** (`test.py`), including evaluation and empty-scan handling: it runs. The networks were barely
  trained, so they found nothing.
- **Landmark graph:** the post-processing drops landmarks that do not fit the learned distances. On ground-truth
  landmarks it kept 6 of 8 vertebrae of sub-verse207 and 4 of 5 of sub-verse014, with either pickle: these
  subjects' vertebrae are ~0.8× as far apart as the mean. That is the method's behaviour (the raw VerSe files have
  the same distances), so small subjects can lose end vertebrae in this baseline.
- **Not run here:** the GPU path (channels_first, mixed precision on a V100). Estimates, not measurements:
  - each network should fit in a 16 GB V100 at batch 1;
  - the CPU smoke test of the SCN used 24–42 GB RAM;
  - training time ~0.5 h (stage 1) and several hours each for stages 2 and 3.

## Files

| file | what |
|---|---|
| data.py | folders, conversion to the authors' format, setup files, landmark-graph statistics, loader of vendor/ |
| prepare.py / .sh | data preparation (CPU) |
| training.py / .sh | the three trainings (GPU) |
| test.py / .sh | inference chain + evaluation (GPU) |
| vendor/ | the authors' code (GPL-3.0), PATCHES.md |
| pyproject.toml, uv.lock, .python-version | the environment |
