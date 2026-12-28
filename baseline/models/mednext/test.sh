#!/bin/bash
#SBATCH --job-name="bl_mednext_test"
#SBATCH --output=/vast/s222440401/segmentation/baseline/logs/mednext_test_%j.out
#SBATCH --error=/vast/s222440401/segmentation/baseline/logs/mednext_test_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# Test MedNeXt L kernel 3: test.py writes level maps + scores of VerSe test and RSNA, then
# ../evaluation/evaluate.py --compare updates the comparison tables.
# These maps are also SLoRD's coarse input (../slord/test.sh).
# Submit from this folder: sbatch test.sh [extra arguments of test.py].
cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
source /home/s222440401/project/segmentation/baseline/models/common/slurm_job.sh
begin_job
run_test_and_compare test.py test.sh "$@"
