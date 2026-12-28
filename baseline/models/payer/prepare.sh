#!/bin/bash
#SBATCH --job-name="bl_payer_prep"
#SBATCH --output=/vast/s222440401/segmentation/baseline/logs/payer_prepare_%j.out
#SBATCH --error=/vast/s222440401/segmentation/baseline/logs/payer_prepare_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --exclude=v100-f-07
#SBATCH --time=1-00:00:00
#SBATCH --qos=batch-short
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --mail-type=ALL
#SBATCH --mail-user=s222440401@deakin.edu.au
# Payer et al. data preparation (the authors' input format + setup files; CPU work: the GPU line only keeps the job
# on the same partition as the trainings). Uses this folder's own uv environment (pyproject.toml) and data.py.
# If /vast/s222440401/segmentation/baseline/payer_venv is missing the job runs uv sync first.
# Submit from this folder: sbatch prepare.sh [extra arguments of prepare.py].
# Exit 75 queues the next job (../common/slurm_job.sh), which resumes.
cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
source /home/s222440401/project/segmentation/baseline/models/common/slurm_job.sh
begin_job
ensure_payer_env
run_and_requeue prepare.py prepare.sh "$@"
