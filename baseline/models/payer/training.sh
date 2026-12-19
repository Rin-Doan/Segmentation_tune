#!/bin/bash
#SBATCH --job-name="bl_payer"
#SBATCH --output=training_%j.out
#SBATCH --error=training_%j.err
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
# batch 1, TensorFlow) after prepare.sh. Submit from this folder: sbatch training.sh [extra arguments of training.py],
# e.g. one job per stage side by side: sbatch training.sh --stage spine_localization (vertebrae_localization,
# vertebrae_segmentation). Exit 75 (time used up) queues the next job (../common/slurm_job.sh), which resumes.
source ../common/slurm_job.sh
run_and_requeue training.py training.sh "$@"
