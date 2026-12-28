#!/bin/bash
#SBATCH --job-name="bl_ts_zs"
#SBATCH --output=/vast/s222440401/segmentation/baseline/logs/totalsegmentator_zero_shot_%j.out
#SBATCH --error=/vast/s222440401/segmentation/baseline/logs/totalsegmentator_zero_shot_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=3-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# Zero-shot TotalSegmentator (no training, no prepare step): zero_shot.py reads the weights in
# /vast/s222440401/totalsegmentator_weights and writes level maps + scores of VerSe test and RSNA, then
# ../evaluation/evaluate.py --compare updates the comparison tables.
# Submit from this folder: sbatch zero_shot.sh [extra arguments of zero_shot.py].
cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
source /home/s222440401/project/segmentation/baseline/models/common/slurm_job.sh
begin_job
run_test_and_compare zero_shot.py zero_shot.sh "$@"
