# Run order: MedNeXt L (kernel 3)

On the cluster. Code is `/home/s222440401/project/segmentation/baseline/models`. Submit every job
from its own folder. `<out>` = `/vast/s222440401/segmentation/baseline`. Settings and paper: [README.md](README.md).

| step | folder | command | GPUs | needs |
|---|---|---|---|---|
| 0 | `baseline/models` | torch check (once per cluster) | 1, a few minutes | — |
| 1 | `baseline/models` | `sbatch prepare_nnunet.sh` | (CPU work) | prepared scans, TotalSegmentator weights folder |
| 2 | `mednext` | `sbatch training.sh` | 2 | step 1 |
| 3 | `mednext` | `sbatch test.sh` | 1 | step 2 |
| 4 | `baseline/models` | `uv run evaluation/evaluate.py -c --compare` | — | step 3 |

SLoRD refines this model's level maps, so `../slord/test.sh` waits for step 3.

## 0. Check that torch runs on the V100s (once per cluster)

Skip this if you did it for another baseline. Run it on a V100 node, with the same environment lines as the job
scripts:

```bash
srun --gres=gpu:v100:1 --qos=interactive --time=00:10:00 --mem=8G --pty bash
module purge; module load Anaconda3; source activate; conda activate segmentation
cd /home/s222440401/project/segmentation/baseline/models
uv run python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.get_device_name(0))"
exit
```

The list must contain `sm_70`. If it does not, the environment needs a CUDA 12 build of torch before any training.
The Spark's torch, 2.14.1+cu130, has no `sm_70`.

## 1. Prepare the nnU-Net data (shared by the four nnU-Net baselines)

```bash
cd baseline/models
sbatch prepare_nnunet.sh
```

- **Run it once** for ResEnc L, MedNeXt, Swin UNETR and the TotalSegmentator fine-tune.
  - Skip it if `<out>/nnUNet/nnUNet_preprocessed/Dataset701_VerSeOfficial/nnUNetPlans_1mm128.3d_fullres.ready`
    exists.
  - Do not submit it twice at the same time.
- **To start sooner:** `sbatch prepare_nnunet.sh --plans nnUNetPlans_1mm128` prepares only the 1 mm plans of
  MedNeXt and Swin UNETR. A later run without `--plans` adds the others and skips what is done.
- **Done when** `<out>/logs/prepare_nnunet_<jobid>.out` shows `nnUNetPlans_1mm128: ready` and `exit 0`.
- **Writes** ~65 GB of raw data plus ~25–50 GB preprocessed at 1 mm (~100–200 GB for all three plans).

## 2. Train

```bash
cd baseline/models/mednext
sbatch training.sh
```

- **Jobs:** 2 V100s (DDP), 1000 epochs. Each job trains for at most 23 h, saves `checkpoint_latest.pth`, exits 75
  and queues the next job itself, up to 40 times.
- **Duration:** expect the longest chain of the baselines. nnU-Net Revisited reports 68 h on one A100.
- **Progress:**
  - `squeue -u $USER` (job name `bl_mednext`);
  - `<out>/logs/mednext_training_<jobid>.out` (one per job);
  - nnU-Net's `training_log_*.txt` and `progress.png` in
    `<out>/nnUNet/nnUNet_results/Dataset701_VerSeOfficial/nnUNetTrainerMedNeXtL3__nnUNetPlans_1mm128__3d_fullres/fold_0/`.
- **Done when** the log shows `MedNeXt L (kernel 3): training finished` and `checkpoint_final.pth` is in that
  `fold_0/`.

## 3. Test

```bash
cd baseline/models/mednext
sbatch test.sh
```

- **Jobs:** 1 V100. Predicts level maps for VerSe test (113 scans) then RSNA2022 (87), and scores each set.
  Resumes by itself; job name `bl_mednext_test`.
- **Done when** both `<out>/evaluation/results/mednext_l_k3/final/verse_test/summary.md` and
  `<out>/evaluation/results/mednext_l_k3/final/rsna/summary.md` exist.
- **Level maps:** `<out>/predictions/mednext_l_k3/final/<set>/`. These are SLoRD's input; once both sets are
  complete, `../slord/test.sh` can run.
- **Optional:** `sbatch test.sh --checkpoint best` uses the val-selected checkpoint (`.../best/...` folders).

## 4. Compare with the pipeline and the other baselines

```bash
cd baseline/models
uv run evaluation/evaluate.py -c --compare
```

This writes `evaluation/comparison_verse_test.md` and `evaluation/comparison_rsna.md`. No GPU needed.

## If a job stops

| end of the job log | meaning | what to do |
|---|---|---|
| `exit 75` | time budget used up after saving, or the watchdog ended a hung job (no log change for 60 min) | nothing: the next job is already queued |
| `exit 2` | setup problem: an earlier step not done, an input missing, or the split does not match training_original | read the last lines, fix, `sbatch` the same script again |
| `exit 1` or another code | error | read `*_<jobid>.err`, fix, `sbatch` the same script again |
| no `exit` line | SLURM ended the job (time, memory, node) | `sbatch` the same script again |

Every step resumes from what it saved:
- prepare skips finished scans;
- training continues from `checkpoint_latest.pth`;
- test skips scans that have a level map.

To stop a chain, `scancel` its running or queued job: a cancelled job queues nothing.
