#!/bin/bash -l
# Environment check in a few minutes, no download: the unit tests, then every stage of the
# pipeline on synthetic recordings with a stand-in encoder (configs/smoke.yaml).
# Submit from the project folder:  sbatch hpc/smoke.sbatch
#SBATCH --job-name=sleep-smoke
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
## Uncomment and edit if your cluster needs them (see docs/HPC.md):
##SBATCH --partition=<partition>
##SBATCH --account=<account>
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/activate.sh

python -m pytest -q -p no:cacheprovider
sleep-ubm run --config configs/smoke.yaml --n-jobs "${SLURM_CPUS_PER_TASK:-4}"
echo "Smoke run finished: results/smoke/RESULTS.md (synthetic numbers, not results)."
