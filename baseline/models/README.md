# Baselines for training_original

Published vertebra segmentation and labelling methods, trained and tested here so that they can be compared with
the pipeline of `../../training_original`: stage 1 plus the level model.
- **Same data:** the prepared scans training_original uses.
- **Same split:** the official VerSe 2019 + 2020 split.
- **Same scoring:** `common/evaluate.py`, which applies training_original's rules plus the VerSe challenge metrics.

The models and their sources are listed in `../baseline/Model.docx`; the papers are in `../baseline/paper/`.

## The methods

| row (results name) | folder | paper | code | trained here |
|---|---|---|---|---|
| `nnunet_resenc_l` | [nnunet_resenc_l/](nnunet_resenc_l/README.md) | nnU-Net Revisited, MICCAI 2024, https://arxiv.org/abs/2404.09556; nnU-Net, Nature Methods 2021, https://doi.org/10.1038/s41592-020-01008-z | https://github.com/MIC-DKFZ/nnUNet | yes, from scratch (2 GPUs) |
| `mednext_l_k3` | [mednext/](mednext/README.md) | MedNeXt, MICCAI 2023, https://arxiv.org/abs/2303.09975 | https://github.com/MIC-DKFZ/MedNeXt | yes, from scratch (2 GPUs) |
| `swin_unetr` | [swin_unetr/](swin_unetr/README.md) | Swin UNETR, BrainLes 2021, https://arxiv.org/abs/2201.01266; CVPR 2022, https://arxiv.org/abs/2111.14791 | https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR/BTCV, https://monai.io/research/swin-unetr, https://github.com/Project-MONAI/MONAI/pull/4074 | yes, from scratch (2 GPUs) |
| `slord` | [slord/](slord/README.md) | SLoRD, IEEE JBHI 2025, https://doi.org/10.1109/jbhi.2025.3574279, https://arxiv.org/abs/2407.08555 | https://github.com/AlexYouXin/SLoRD-VerSe | stage 2 (2 GPUs); stage 1 = `mednext_l_k3` |
| `payer` | [payer/](payer/README.md) | Payer et al., VISAPP 2020, https://www.scitepress.org/Papers/2020/89752, DOI 10.5220/0008975201240133 | https://github.com/christianpayer/MedicalDataAugmentationTool-VerSe (+ MedicalDataAugmentationTool) | yes, 3 networks (1 GPU, TensorFlow, own environment) |
| `totalsegmentator_zs` | [totalsegmentator/](totalsegmentator/README.md) | TotalSegmentator, Radiology: AI 2023, https://arxiv.org/abs/2208.05868 | https://github.com/wasserth/TotalSegmentator | no (zero-shot) |
| `totalsegmentator_ft` | [totalsegmentator/](totalsegmentator/README.md) | as above | as above | fine-tuned from its weights (2 GPUs) |
| `pipeline` | `../../training_original` | — | — | training_original's own runs (stage 1 + level model, checkpoint best) |

Swin UNETR, MedNeXt and nnU-Net ResEnc L run inside nnU-Net v2 with their published trainers. This follows how
MedNeXt and nnU-Net Revisited compare them. Each folder's README gives the settings, its differences from the
paper and why.

## Common rules

- **Split:** `split.csv` is a frozen copy of training_original's split (experiment3/level/split.csv, whose `split`
  column is experiment2/split.csv's):
  - train **141**, val **120**, test **113** scans of the official VerSe 2019 + 2020 split;
  - **RSNA2022** (87 studies) is an external test set only.

  Every script calls `check_split()` first and stops (exit 2) when the copy and training_original's files
  disagree. Test scans are never in a training or validation list.
- **Data:** the prepared scans of training_original:
  - 0.7 mm isotropic, array layout (I, P, L);
  - CT in HU clipped to [-200, 1800];
  - ground truth in VerSe numbers (L6 = 25, T13 = 28).

  Every model gets the same scans and resamples them as its method does.
- **One model per method,** trained on train and validated on val. There are no cross-validation ensembles.
  The **final checkpoint** is tested. Test-time augmentation follows how each model was trained: mirroring for
  the nnU-Net models, none for TotalSegmentator and Payer.
- **Scores:** every method writes level maps (uint8 VerSe numbers on the 0.7 mm grid) to
  `<out>/predictions/<row>/<checkpoint>/<set>/`. `common/evaluate.py` then scores them into
  `evaluation/results/<row>/<checkpoint>/<set>/` (per_vertebra.csv, per_scan.csv, summary.md):
  - levels right per vertebra and per scan, and transitional scans;
  - label-blind whole-vertebra Dice and detection;
  - VerSe Dice, Hausdorff distance and identification rate.
  - RSNA2022: the most caudal ground-truth vertebra of each study is left out of the scores.

  `evaluation/evaluate.py --compare` writes the tables `evaluation/comparison_<set>.md`. They already hold the
  pipeline's row.

## Running on the cluster (`-c`, the default of every script)

Cluster layout:
- code: `/home/s222440401/project/segmentation/baseline/models`
- data: `/vast/s222440401/{Verse_validation,agg_data,totalsegmentator_weights}`
- outputs and job logs: `/vast/s222440401/segmentation/baseline` (`logs/`, `evaluation/`, `nnUNet/`, `predictions/`)

Each baseline has one `run.sh` that prepares, trains and tests. Submit it from that folder
(`cd <folder> && sbatch run.sh`):
- 3-day `batch-short` jobs, V100s, 100 GB, 10 CPUs. Training still uses 2 GPUs, so the same job keeps those
  2 GPUs for the test step.
- `common/slurm_job.sh` activates the `segmentation` conda environment and runs `uv run <script>.py -c`.
- Job logs go to `/vast/s222440401/segmentation/baseline/logs/`.
- The older `prepare.sh` / `training.sh` / `test.sh` files are still there if a step has to be rerun alone.
- Exit codes:
  - **75**: the job's time ran out after saving. The script queues itself again (at most 40 times), and the
    next job resumes.
  - **2**: setup problem (missing input or split mismatch).
  - **0**: done.
- A watchdog ends a hung training with exit 75 when its log has not changed for 60 min (`--watchdog-min`).
- On the Spark, the same scripts run with `-s` (DGX Spark paths). Run one GPU job at a time there.

Launch (one file per baseline; later steps inside the job skip work that is already done):

| jobs | needs |
|---|---|
| `sbatch run.sh` in nnunet_resenc_l, mednext, swin_unetr, totalsegmentator, slord (2 GPUs) · `payer/run.sh` (1 GPU) | the prepared scans; nnU-Net models also read TotalSegmentator's weights |
| `totalsegmentator/zero_shot.sh` (1 GPU) | only TotalSegmentator's weights; can run at any time |
| `slord/run.sh` test step | MedNeXt level maps, so submit `slord/run.sh` again after `mednext/run.sh` if the first SLoRD job stopped at test |

Each baseline folder has a `RUN.md` with its own steps in order: the commands, what each job needs, how to
tell it is done, and what to do when a job stops. See [nnunet_resenc_l](nnunet_resenc_l/RUN.md),
[mednext](mednext/RUN.md), [swin_unetr](swin_unetr/RUN.md), [totalsegmentator](totalsegmentator/RUN.md),
[slord](slord/RUN.md) and [payer](payer/RUN.md).

The trainings are independent of each other and can run side by side.
- Payer runs in its own uv environment, TensorFlow 2.15 (`payer/pyproject.toml`). The cluster copy of that
  environment is `/vast/s222440401/segmentation/baseline/payer_venv`. If it is missing, run this once on a login
  node:
  `cd payer && UV_CACHE_DIR=/vast/s222440401/.cache/uv UV_PROJECT_ENVIRONMENT=/vast/s222440401/segmentation/baseline/payer_venv uv sync`
- Every other model uses the project environment (`/home/s222440401/project/.venv`).

## Disk (cluster, `<out>` = /vast/s222440401/segmentation/baseline)

| what | rough size |
|---|---|
| `nnUNet/nnUNet_raw` (261 scans) | ~65 GB |
| `nnUNet/nnUNet_preprocessed`: 0.7 mm (ResEnc L) / 1.0 mm (MedNeXt, Swin UNETR) / 1.5 mm (TotalSegmentator) | ~70–140 / ~25–50 / ~8–15 GB |
| `payer/verse2020_dataset` | ~30 GB |
| `slord/prepared` | ~3–6 GB |
| checkpoints, predictions, scores | a few GB per model |

## Checks done on the DGX Spark

Each model ran on a smoke subset (4 train, 2 val, 1 VerSe test scan; Payer also 1 RSNA study), with paths
redirected to a scratch folder:
- prepare → a few training iterations → test → scores, every model.
- Stopping for time (exit 75) and resuming: tested for the shared nnU-Net trainer (with the TotalSegmentator
  fine-tune), for SLoRD and for Payer.

Further checks:
- **Data loading hang:** nnU-Net's data loading processes could hang at start (1 start in 8) when forked after
  torch had used its thread pool. This was fixed as nnU-Net's own launcher does (`common/jobs.py`), and 12 of 12
  starts then ran.
- **Prediction:** the memory-bounded nnU-Net prediction matches nnU-Net's own export to within 0.3 % of the
  foreground voxels. Zero-shot TotalSegmentator through it reproduces the earlier zero-shot maps (Dice 0.97–0.98).
- **SLoRD and Payer:** see their READMEs (geometry ceiling, resume state, landmark round trip).

Not tested here:
- DDP on 2 V100s.
- TensorFlow on a GPU: the Spark has no CUDA build of TensorFlow 2.15.
- **The cluster's torch build.** This cluster's project environment currently has torch 2.8.0+cu128. Before the
  first job, run this on a V100 node (`srun` needs `--qos=interactive`; `batch-short` is for `sbatch` only):

  ```bash
  uv run python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"
  ```

  It must list `sm_70`. If it does not, the first training job fails within minutes with "no kernel image is
  available for execution on the device" (exit 1, nothing queued). Payer is not affected: its own environment
  uses TensorFlow 2.15 with CUDA 12.2.

## Files

| path | what |
|---|---|
| split.csv | frozen copy of training_original's split |
| prepare_nnunet.py / .sh | raw dataset, plans and preprocessing of the four nnU-Net models |
| common/config.py | paths (-c / -s), split, labels, NIfTI helpers, time budget |
| common/evaluate.py | scoring of level maps |
| common/nnunet_setup.py, nnunet_train.py, nnunet_predict.py | nnU-Net side: dataset, plans, training launcher, memory-bounded prediction |
| common/trainers/ | nnU-Net v2 trainers (baseline job handling, MedNeXt L k3, Swin UNETR, TotalSegmentator fine-tune) and the vendored MedNeXt architecture |
| common/jobs.py, slurm_job.sh | thread settings, watchdog, DDP port; SLURM chain |
| evaluation/evaluate.py | scoring of any method + comparison tables |
| <model>/ | training.py / test.py and their .sh scripts, README.md |
