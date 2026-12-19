#!/bin/bash
#SBATCH --job-name="bl_ts_zs"
#SBATCH --output=zero_shot_%j.out
#SBATCH --error=zero_shot_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# Zero-shot TotalSegmentator (no training): level maps + scores of VerSe test and RSNA.
# Submit from this folder: sbatch zero_shot.sh [extra arguments of zero_shot.py]. Runs uv run zero_shot.py -c; when the job's time runs out the
# script saves, exits 75 and this file queues the next job (../common/slurm_job.sh), which resumes.
source ../common/slurm_job.sh
run_and_requeue zero_shot.py zero_shot.sh "$@"
