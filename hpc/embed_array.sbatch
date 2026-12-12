#!/bin/bash -l
# Optional: compute the Universal Brain Model embeddings of the full study in 8 parallel jobs
# (a Slurm job array) instead of one long job. Each task takes every 8th night; finished nights
# are skipped, so a task that hits its time limit can simply be resubmitted.
#
#   jid=$(sbatch --parsable hpc/embed_array.sbatch)
#   sbatch --dependency=afterok:$jid hpc/full.sbatch    # the rest, once all 8 tasks are done
#
# The number of tasks comes from --array below (0-7 = 8 tasks); change it in one place only.
#SBATCH --job-name=sleep-embed
#SBATCH --array=0-7
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
##SBATCH --gres=gpu:1
##SBATCH --partition=<partition>
##SBATCH --account=<account>
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/activate.sh

sleep-ubm run --config configs/default.yaml --stages embed \
  --n-jobs "${SLURM_CPUS_PER_TASK:-16}" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}"
