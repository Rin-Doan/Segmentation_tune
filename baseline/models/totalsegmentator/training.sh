#!/bin/bash
#SBATCH --job-name="bl_ts_ft"
#SBATCH --output=/vast/s222440401/segmentation/baseline/logs/totalsegmentator_training_%j.out
#SBATCH --error=/vast/s222440401/segmentation/baseline/logs/totalsegmentator_training_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:2
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# Fine-tune TotalSegmentator's vertebrae model (nnU-Net v2, DDP on the 2 GPUs).
# Runs ../prepare_nnunet.py --plans nnUNetPlans_TS when those plans are not ready, then training.py
# (training.py loads the weights in /vast/s222440401/totalsegmentator_weights).
# Submit from this folder: sbatch training.sh [extra arguments of training.py].
# Exit 75 queues the next job (../common/slurm_job.sh), which resumes.
cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
source /home/s222440401/project/segmentation/baseline/models/common/slurm_job.sh
begin_job
ensure_nnunet_plans nnUNetPlans_TS training.sh "$@"
run_and_requeue training.py training.sh "$@"
