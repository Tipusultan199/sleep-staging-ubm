#!/bin/bash -l
# The full study (configs/default.yaml): all 151 HMC nights with the "base" Universal Brain
# Model, 5-fold CV over participants, YASA, label efficiency, electrode faults on 40 nights and
# external validation on 153 Sleep-EDF nights. It also writes the headline results into
# README.md. Needs the data from hpc/prepare.sh.
#
# Computing the embeddings (about 1.6 million windows) takes most of the time: 42 min on one
# GPU, about a day on 32 CPUs. With a GPU in your OnDemand session, embed there first (docs/
# HPC.md, step 7); this job then takes about 42 min. Every night is saved as soon as it is
# done: if the job hits its time limit, submit it again and it continues where it stopped.
# To spread the embeddings over several jobs first, see hpc/embed_array.sbatch.
#
# Submit from the project folder:  sbatch hpc/full.sbatch
#SBATCH --job-name=sleep-full
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
## With a GPU (much faster), uncomment the next line and set the partition if needed:
##SBATCH --gres=gpu:1
##SBATCH --partition=<partition>
##SBATCH --account=<account>
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/activate.sh

sleep-ubm run --config configs/default.yaml --n-jobs "${SLURM_CPUS_PER_TASK:-32}" \
  --update-readme
echo "Full run finished: results/default/RESULTS.md (and the results block in README.md)"
