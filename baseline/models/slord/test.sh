#!/bin/bash
#SBATCH --job-name="bl_slord_test"
#SBATCH --output=test_%j.out
#SBATCH --error=test_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# Test SLoRD on the MedNeXt L k3 level maps (run mednext/test.sh first): level maps + scores of VerSe test and RSNA.
# Submit from this folder: sbatch test.sh [extra arguments of test.py]. Exit 75 (time used up) queues the next job.
source ../common/slurm_job.sh
run_and_requeue test.py test.sh "$@"
