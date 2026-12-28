#!/bin/bash
#SBATCH --job-name="bl_payer"
#SBATCH --output=/vast/s222440401/segmentation/baseline/logs/payer_training_%j.out
#SBATCH --error=/vast/s222440401/segmentation/baseline/logs/payer_training_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# Train Payer et al.'s three networks (spine localization, vertebrae localization, vertebrae segmentation; one GPU,
# batch 1, TensorFlow). Uses this folder's uv environment, data.py and vendor/verse2020/training/main_*.py.
# Runs prepare.py first when /vast/s222440401/segmentation/baseline/payer/verse2020_dataset/prepare.json is missing.
# Submit from this folder: sbatch training.sh [extra arguments of training.py],
# e.g. one job per stage side by side: sbatch training.sh --stage spine_localization.
# Exit 75 queues the next job (../common/slurm_job.sh), which resumes.
cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
source /home/s222440401/project/segmentation/baseline/models/common/slurm_job.sh
begin_job
ensure_payer_env
ensure_prepared /vast/s222440401/segmentation/baseline/payer/verse2020_dataset/prepare.json prepare.py training.sh "$@"
run_and_requeue training.py training.sh "$@"
