#!/bin/bash
#SBATCH --job-name="bl_prepare"
#SBATCH --output=/vast/s222440401/segmentation/baseline/logs/prepare_nnunet_%j.out
#SBATCH --error=/vast/s222440401/segmentation/baseline/logs/prepare_nnunet_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# One-time data preparation of the nnU-Net baselines (CPU work: the GPU line only keeps the job on the same partition
# as the trainings). Shared by nnU-Net ResEnc L, MedNeXt, Swin UNETR and the TotalSegmentator fine-tune.
# Reads the prepared scans and TotalSegmentator weights under /vast/s222440401; writes
# /vast/s222440401/segmentation/baseline/nnUNet/.
# Submit from this folder: sbatch prepare_nnunet.sh [--plans NAME ...]
cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
source /home/s222440401/project/segmentation/baseline/models/common/slurm_job.sh
begin_job
run_and_requeue prepare_nnunet.py prepare_nnunet.sh "$@"
