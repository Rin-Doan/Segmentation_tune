# Run order: Payer et al. 2020

On the cluster. Code is `/home/s222440401/project/segmentation/baseline/models`. Submit every job
from its own folder. `<out>` = `/vast/s222440401/segmentation/baseline`. Settings and paper: [README.md](README.md).

Payer runs in its own environment (TensorFlow 2.15,
`/vast/s222440401/segmentation/baseline/payer_venv`), not the project's torch environment. The torch
check of the other baselines does not apply.

| step | folder | command | GPUs | needs |
|---|---|---|---|---|
| 0 | `payer` | `uv sync` on a login node (once) | — | internet |
| 1 | `payer` | `sbatch prepare.sh` | (CPU work) | step 0, prepared scans |
| 2 | `payer` | `sbatch training.sh --iters 300 --hours 2` (short GPU check, optional) | 1 | step 1 |
| 3 | `payer` | `sbatch training.sh` | 1 | step 1 |
| 4 | `payer` | `sbatch test.sh` | 1 | step 3 |
| 5 | `baseline/models` | `uv run evaluation/evaluate.py -c --compare` | — | step 4 |

## 0. Install the environment (once, login node)

```bash
module purge; module load Anaconda3; source activate; conda activate segmentation    # as the job scripts, for uv
cd /home/s222440401/project/segmentation/baseline/models/payer
export UV_CACHE_DIR=/vast/s222440401/.cache/uv
export UV_PROJECT_ENVIRONMENT=/vast/s222440401/segmentation/baseline/payer_venv
uv sync
uv run python -c "import tensorflow as tf; print(tf.__version__)"                       # 2.15.1
```

- `uv sync` installs TensorFlow 2.15.1 and the CUDA 12.2 libraries from pip into
  `/vast/s222440401/segmentation/baseline/payer_venv`, plus Python 3.11 if the node has none. That is several GB,
  so run it where there is internet. Skip this if that folder already has `bin/python`.
- The jobs then run `uv run` in this folder and use that environment.

## 1. Prepare

```bash
cd baseline/models/payer
sbatch prepare.sh
```

- **What it writes,** in the authors' format (RAI, smoothed, int16) under `<out>/payer/verse2020_dataset/`:
  - the 141 train + 120 val scans with labels and landmarks;
  - the test inputs `images_verse_test/` (113) and `images_rsna/` (87);
  - the setup files.
- **Jobs:** CPU work, 8 workers, resumable; job name `bl_payer_prep`, log
  `<out>/logs/payer_prepare_<jobid>.out`.
- **Done when** the log ends with a JSON block containing `"complete": true` and `exit 0`, and
  `<out>/payer/verse2020_dataset/prepare.json` exists. Size: ~30 GB.

## 2. Short GPU check (optional, recommended)

The GPU path has not run before: the Spark has no CUDA TensorFlow. This 300-iteration run of each stage writes to
separate folders and does not touch the real run.

```bash
cd baseline/models/payer
sbatch training.sh --iters 300 --hours 2
```

Check:
- The log must show `TensorFlow 2.15.1, GPU; stages to train: ...`. If it shows `no GPU`, TensorFlow does not
  see the V100: fix this before step 3.
- There must be no out-of-memory errors.
- Look at the iteration times in `<out>/payer/runs/<stage>_iters300/train.csv`.

Optionally, also test the short run: `sbatch test.sh --iters 300 --limit 3`.

Then delete the check's outputs:
- `<out>/payer/runs/*_iters300`;
- `<out>/payer/inference/final_iters300`;
- `<out>/predictions/payer_iters300`;
- `<out>/evaluation/results/payer_iters300`.

## 3. Train the three networks

```bash
cd baseline/models/payer
sbatch training.sh
```

- **Stages,** in order on one V100: spine localization (10,000 iterations), vertebrae localization (50,000) and
  vertebrae segmentation (50,000).
- **Jobs:** each job trains for at most 23 h, saves, exits 75 and queues the next job itself, up to 40 times. Job
  name `bl_payer`.
- **Side by side instead:** the stages train independently, so three chains can run at once, one GPU each:

  ```bash
  sbatch training.sh --stage spine_localization
  sbatch training.sh --stage vertebrae_localization
  sbatch training.sh --stage vertebrae_segmentation
  ```

- **Progress:**
  - `<out>/logs/payer_training_<jobid>.out` (`=== <stage>: iteration ...` lines);
  - `<out>/payer/runs/<stage>/train.csv` (every 100 iterations);
  - checkpoints `<out>/payer/runs/<stage>/weights/ckpt-<iteration>` (every 5,000).
- **Done when** all three `done.json` files exist:
  - `<out>/payer/runs/spine_localization/done.json`;
  - `<out>/payer/runs/vertebrae_localization/done.json`;
  - `<out>/payer/runs/vertebrae_segmentation/done.json`.

  A rerun then prints `... trained already`.

## 4. Test

```bash
cd baseline/models/payer
sbatch test.sh
```

- **What it does:** runs the authors' inference chain on VerSe test then RSNA2022. Each stage (spine, landmarks,
  segmentation) runs over the scans; each level map is converted to our grid, then the set is scored. Resumes by
  itself; job name `bl_payer_test`.
- **It stops at once (exit 2)** if a `done.json` is missing (`not every stage is trained`) or if a test input is
  missing (`... inputs missing ...: run prepare.py`).
- **Done when** both `<out>/evaluation/results/payer/final/verse_test/summary.md` and
  `<out>/evaluation/results/payer/final/rsna/summary.md` exist.
- **Outputs:**
  - level maps: `<out>/predictions/payer/final/<set>/`;
  - work files of the stages: `<out>/payer/inference/final/<set>/`.
- **Empty scans:** a scan where a stage found nothing gets an empty map and is scored as missed. The log lists
  these scans (`<set>: N scans with an empty label map`), as does `run.json`.

## 5. Compare with the pipeline and the other baselines

```bash
cd baseline/models
uv run evaluation/evaluate.py -c --compare
```

This step uses the project environment, not Payer's. It writes `evaluation/comparison_verse_test.md` and
`evaluation/comparison_rsna.md`.

## If a job stops

| end of the job log | meaning | what to do |
|---|---|---|
| `exit 75` | time budget used up after saving, or the watchdog ended a hung training (no `train.csv` change for 60 min) | nothing: the next job is already queued |
| `exit 2` | setup problem: an earlier step not done, an input missing, or the split does not match training_original | read the last lines, fix, `sbatch` the same script again |
| `exit 1` or another code | error | read `*_<jobid>.err`, fix, `sbatch` the same script again |
| no `exit` line | SLURM ended the job (time, memory, node) | `sbatch` the same script again |

Every step resumes from what it saved:
- prepare skips finished scans;
- training continues from the last checkpoint in `weights/` (optimizer state included);
- test skips scans that have a level map.

To stop a chain, `scancel` its running or queued job: a cancelled job queues nothing.
