#!/bin/bash
#SBATCH --job-name="bl_ts_ft"
#SBATCH --output=training_%j.out
#SBATCH --error=training_%j.err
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
# Submit from this folder: sbatch training.sh [extra arguments of training.py]. Runs uv run training.py -c; when the job's time runs out the
# script saves, exits 75 and this file queues the next job (../common/slurm_job.sh), which resumes.
source ../common/slurm_job.sh
run_and_requeue training.py training.sh "$@"
