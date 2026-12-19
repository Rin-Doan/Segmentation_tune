#!/bin/bash
#SBATCH --job-name="bl_prepare"
#SBATCH --output=prepare_nnunet_%j.out
#SBATCH --error=prepare_nnunet_%j.err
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
# as the trainings; drop it if CPU-only jobs are allowed). Submit from this folder: sbatch prepare_nnunet.sh
source common/slurm_job.sh
run_and_requeue prepare_nnunet.py prepare_nnunet.sh "$@"
