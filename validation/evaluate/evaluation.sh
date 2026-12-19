#!/bin/bash
#SBATCH --job-name="ts_zero_shot_verse"
#SBATCH --output=evaluation.out
#SBATCH --error=evaluation.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au

module purge
module load Anaconda3
source activate
conda activate segmentation

uv run evaluation.py -c
