#!/bin/bash
#SBATCH --job-name="bl_payer_prep"
#SBATCH --output=prepare_%j.out
#SBATCH --error=prepare_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# Payer et al. data preparation (the authors' input format + setup files; CPU work: the GPU line only keeps the job on
# the same partition as the trainings). Needs this folder's own environment: run `uv sync` here once on a login node
# (README.md). Submit from this folder: sbatch prepare.sh [extra arguments of prepare.py]. Exit 75 (time used up)
# queues the next job (../common/slurm_job.sh), which resumes.
source ../common/slurm_job.sh
run_and_requeue prepare.py prepare.sh "$@"
