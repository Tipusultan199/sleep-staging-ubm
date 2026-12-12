# Source this file from the project folder:  source hpc/activate.sh
# Loads the Python module used by setup_env.sh (if any) and activates .venv.
if [ ! -f .venv/bin/activate ]; then
  echo "No .venv here: run 'bash hpc/setup_env.sh' from the project folder first." >&2
  return 1 2>/dev/null || exit 1
fi
if [ -s .venv/sleep_module ] && command -v module >/dev/null 2>&1; then
  module load "$(cat .venv/sleep_module)"
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# One BLAS thread per worker process: parallelism comes from joblib (and, for the Universal
# Brain Model on CPUs, from PyTorch threads the code sets explicitly).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export JOBLIB_TEMP_FOLDER="${TMPDIR:-/tmp}"
# Model weights are downloaded once (sleep-ubm prepare / check-ubm) into the project folder.
export HF_HOME="$PWD/.hf_cache"
