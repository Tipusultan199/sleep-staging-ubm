#!/bin/bash -l
# Real data, small (configs/quick.yaml): 12 HMC and 8 Sleep-EDF nights, the "tiny" Universal
# Brain Model, 3 folds. Checks the data, the model and every stage: about 10 min on 8 CPUs.
# Needs the data from hpc/prepare.sh. Submit from the project folder:  sbatch hpc/quick.sbatch
#SBATCH --job-name=sleep-quick
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --gres=gpu:1
##SBATCH --partition=<partition>
##SBATCH --account=<account>
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/activate.sh

sleep-ubm run --config configs/quick.yaml --n-jobs "${SLURM_CPUS_PER_TASK:-8}"
echo "Quick run finished: results/quick/RESULTS.md"
