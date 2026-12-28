# Run order: SLoRD

On the cluster. Code is `/home/s222440401/project/segmentation/baseline/models`. Submit every job
from its own folder. `<out>` = `/vast/s222440401/segmentation/baseline`. Settings and paper: [README.md](README.md).

SLoRD refines the level maps of the MedNeXt baseline. Its own preparation and training do not depend on MedNeXt
and can run alongside it; only its test waits for MedNeXt's test.

| step | folder | command | GPUs | needs |
|---|---|---|---|---|
| 0 | `baseline/models` | torch check (once per cluster) | 1, a few minutes | — |
| 1 | `slord` | `sbatch prepare.sh` | (CPU work) | prepared scans |
| 2 | `slord` | `sbatch training.sh` | 2 | step 1 |
| M | `mednext` | MedNeXt chain, [../mednext/RUN.md](../mednext/RUN.md) steps 1–3 | | |
| 3 | `slord` | `sbatch test.sh` | 1 | steps 2 and M |
| 4 | `baseline/models` | `uv run evaluation/evaluate.py -c --compare` | — | step 3 |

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

## 1. Prepare

```bash
cd baseline/models/slord
sbatch prepare.sh
```

- **What it does:**
  - resamples the 141 train + 120 val scans to 1 mm around their ground truth;
  - computes each vertebra's spherical centroid, contour descriptor and boundary points;
  - builds the low-rank basis from the train vertebrae only.
- **Jobs:** CPU work, resumable; job name `bl_slord_prep`, log `<out>/logs/slord_prepare_<jobid>.out`.
- **Done when** the log shows `SLoRD data ready` and `exit 0`. `<out>/slord/prepared/` then holds `basis.npz` and
  `basis.json`, which has the basis's reconstruction error on the val vertebrae. Size: ~3–6 GB.

## 2. Train

```bash
cd baseline/models/slord
sbatch training.sh
```

- **Jobs:** 2 V100s (DDP), batch 16, 400 epochs. Each job trains for at most 23 h, saves `checkpoint_latest.pth`,
  exits 75 and queues the next job itself, up to 40 times.
  - The line `SLoRD: ... M parameters, ... 2 GPU(s) x batch 8 (a x b) ...` at the start of each job shows the
    batch split. On GPUs under 28 GB each GPU runs 2 micro-batches of 4 (`2 x 4`).
- **Duration:** estimate ~30 h, so about 2 jobs.
- **Progress:**
  - `squeue -u $USER` (job name `bl_slord`);
  - `<out>/logs/slord_training_<jobid>.out`;
  - `<out>/slord/runs/slord/log.txt`, and `history.json` (val mask Dice, centroid error in mm and contour distance
    in mm, every 5 epochs).
  - The contour loss starts at epoch 101, so the training loss jumps there. That is expected.
- **Done when** the log shows `SLoRD: training finished` and `<out>/slord/runs/slord/checkpoint_final.pth` exists.
  `checkpoint_best.pth` is the epoch with the lowest val contour distance.

## M. MedNeXt (the coarse model)

Follow [../mednext/RUN.md](../mednext/RUN.md) steps 1–3. SLoRD's test needs MedNeXt's level maps of every scan in:
- `<out>/predictions/mednext_l_k3/final/verse_test/` (113);
- `<out>/predictions/mednext_l_k3/final/rsna/` (87).

## 3. Test

```bash
cd baseline/models/slord
sbatch test.sh
```

- **Jobs:** 1 V100. Refines MedNeXt's level maps of VerSe test then RSNA2022, and scores each set. Resumes by itself;
  job name `bl_slord_test`.
- **If MedNeXt's maps are incomplete,** it stops at once with
  `... coarse level maps missing ...: run the mednext_l_k3 test first` (exit 2).
- **Done when** both `<out>/evaluation/results/slord/final/verse_test/summary.md` and
  `<out>/evaluation/results/slord/final/rsna/summary.md` exist.
- **Level maps:** `<out>/predictions/slord/final/<set>/`.
- **Optional:**
  - `sbatch test.sh --checkpoint best` uses SLoRD's best checkpoint.
  - `sbatch test.sh --coarse totalsegmentator_zs` refines zero-shot TotalSegmentator's maps instead. Its results
    go to `slord_on_totalsegmentator_zs`.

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
| `exit 2` | setup problem: an earlier step not done, MedNeXt maps missing, or the split does not match training_original | read the last lines, fix, `sbatch` the same script again |
| `exit 1` or another code | error | read `*_<jobid>.err`, fix, `sbatch` the same script again |
| no `exit` line | SLURM ended the job (time, memory, node) | `sbatch` the same script again |

Every step resumes from what it saved:
- prepare skips finished scans;
- training continues from `checkpoint_latest.pth`;
- test skips scans that have a level map.

To stop a chain, `scancel` its running or queued job: a cancelled job queues nothing.
