# Run order: TotalSegmentator (zero-shot and fine-tuned)

On the cluster. Code is `/home/s222440401/project/segmentation/baseline/models`. Submit every job
from its own folder. `<out>` = `/vast/s222440401/segmentation/baseline`. Settings and paper: [README.md](README.md).

There are two rows with separate chains. The zero-shot row needs no training and can run at any time.

| step | folder | command | GPUs | needs |
|---|---|---|---|---|
| 0 | `baseline/models` | torch check (once per cluster) | 1, a few minutes | — |
| **zero-shot** | | | | |
| Z1 | `totalsegmentator` | `sbatch zero_shot.sh` | 1 | TotalSegmentator weights |
| **fine-tuned** | | | | |
| F1 | `baseline/models` | `sbatch prepare_nnunet.sh` | (CPU work) | prepared scans, TotalSegmentator weights folder |
| F2 | `totalsegmentator` | `sbatch training.sh` | 2 | F1 |
| F3 | `totalsegmentator` | `sbatch test.sh` | 1 | F2 |
| **both** | | | | |
| 4 | `baseline/models` | `uv run evaluation/evaluate.py -c --compare` | — | Z1 and / or F3 |

**Weights:** TotalSegmentator v2's vertebrae model, in
`/vast/s222440401/totalsegmentator_weights/Dataset292_TotalSegmentator_part2_vertebrae_1532subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres/`.
- It must contain `plans.json`, `dataset.json` and `fold_0/checkpoint_final.pth`.
- Without them, Z1 and F2 stop with exit 2, and F1 cannot write TotalSegmentator's plans.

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

The list must contain `sm_70`. If it does not, the environment needs a CUDA 12 build of torch before any job.
The Spark's torch, 2.14.1+cu130, has no `sm_70`.

## Z1. Zero-shot

```bash
cd baseline/models/totalsegmentator
sbatch zero_shot.sh
```

- **Jobs:** 1 V100, no training. Predicts level maps for VerSe test (113 scans) then RSNA2022 (87), and scores each
  set. Resumes by itself; job name `bl_ts_zs`, log `<out>/logs/totalsegmentator_zero_shot_<jobid>.out`.
- **Done when** both `<out>/evaluation/results/totalsegmentator_zs/final/verse_test/summary.md` and
  `<out>/evaluation/results/totalsegmentator_zs/final/rsna/summary.md` exist.
- **Level maps:** `<out>/predictions/totalsegmentator_zs/final/<set>/`.

## F1. Prepare the nnU-Net data (shared by the four nnU-Net baselines)

```bash
cd baseline/models
sbatch prepare_nnunet.sh
```

- **Run it once** for ResEnc L, MedNeXt, Swin UNETR and this fine-tune.
  - Skip it if `<out>/nnUNet/nnUNet_preprocessed/Dataset701_VerSeOfficial/nnUNetPlans_TS.3d_fullres.ready` exists.
  - Do not submit it twice at the same time.
- **To start sooner:** `sbatch prepare_nnunet.sh --plans nnUNetPlans_TS` prepares only TotalSegmentator's 1.5 mm
  plans. A later run without `--plans` adds the others and skips what is done.
- **Done when** `<out>/logs/prepare_nnunet_<jobid>.out` shows `nnUNetPlans_TS: ready` and `exit 0`.
- **Writes** ~65 GB of raw data plus ~8–15 GB preprocessed at 1.5 mm (~100–200 GB for all three plans).

## F2. Fine-tune

```bash
cd baseline/models/totalsegmentator
sbatch training.sh
```

- **Start:** the first job loads TotalSegmentator's weights; the log says `TotalSegmentator weights loaded`.
- **Jobs:** 2 V100s (DDP), 1000 epochs, no mirroring. Each job trains for at most 23 h, saves
  `checkpoint_latest.pth`, exits 75 and queues the next job itself, up to 40 times.
- **Progress:**
  - `squeue -u $USER` (job name `bl_ts_ft`);
  - `<out>/logs/totalsegmentator_training_<jobid>.out` (one per job);
  - nnU-Net's `training_log_*.txt` and `progress.png` in
    `<out>/nnUNet/nnUNet_results/Dataset701_VerSeOfficial/nnUNetTrainerTSFinetune__nnUNetPlans_TS__3d_fullres/fold_0/`.
- **Done when** the log shows `TotalSegmentator, fine-tuned: training finished` and `checkpoint_final.pth` is in
  that `fold_0/`.

## F3. Test the fine-tuned model

```bash
cd baseline/models/totalsegmentator
sbatch test.sh
```

- **Jobs:** 1 V100. VerSe test then RSNA2022: level maps, then scores. Resumes by itself; job name `bl_ts_ft_test`.
- **Done when** both `<out>/evaluation/results/totalsegmentator_ft/final/verse_test/summary.md` and
  `<out>/evaluation/results/totalsegmentator_ft/final/rsna/summary.md` exist.
- **Level maps:** `<out>/predictions/totalsegmentator_ft/final/<set>/`.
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
| `exit 2` | setup problem: weights or an earlier step missing, or the split does not match training_original | read the last lines, fix, `sbatch` the same script again |
| `exit 1` or another code | error | read `*_<jobid>.err`, fix, `sbatch` the same script again |
| no `exit` line | SLURM ended the job (time, memory, node) | `sbatch` the same script again |

Every step resumes from what it saved:
- prepare skips finished scans;
- training continues from `checkpoint_latest.pth`;
- tests skip scans that have a level map.

To stop a chain, `scancel` its running or queued job: a cancelled job queues nothing.
