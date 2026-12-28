#!/bin/bash
#SBATCH --job-name="bl_payer"
#SBATCH --output=/vast/s222440401/segmentation/baseline/logs/payer_run_%j.out
#SBATCH --error=/vast/s222440401/segmentation/baseline/logs/payer_run_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=3-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# One job for Payer et al.: prepare if needed, train the three stages, then test + compare.
# Extra arguments go to training.py. Submit from this folder: sbatch run.sh
# Exit 75 queues the same script again; finished steps are skipped.
cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
source /home/s222440401/project/segmentation/baseline/models/common/slurm_job.sh
begin_job
ensure_payer_env
ensure_prepared /vast/s222440401/segmentation/baseline/payer/verse2020_dataset/prepare.json prepare.py run.sh "$@"
run_step training.py run.sh "$@"
run_step test.py run.sh
compare_results
