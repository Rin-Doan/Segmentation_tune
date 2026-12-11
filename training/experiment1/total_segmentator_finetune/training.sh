#!/bin/bash
#SBATCH --job-name="total_segmentator_finetune"  
#SBATCH --output=total_segmentator_finetune.out
#SBATCH --error=total_segmentator_finetune.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:2
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au

module purge
module load Anaconda3
source activate 
conda activate segmentation

uv run finetune.py -c