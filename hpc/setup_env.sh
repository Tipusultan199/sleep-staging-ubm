#!/usr/bin/env bash
# One-time setup on the cluster: creates a virtual environment in .venv/ with this package,
# the Universal Brain Model (pip package universal-brain, needs Python >= 3.12) and, if it fits,
# the YASA reference model.
#
#   cd ~/Brain                       # the project folder
#   bash hpc/setup_env.sh
#
# Options (environment variables):
#   PYTHON=/path/to/python3   use this interpreter (>= 3.12) instead of an environment module
#   TORCH=cpu                 install the CPU-only PyTorch build (about 0.2 GB instead of several
#                             GB of CUDA libraries); only worth it if you will never use a GPU
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "$(dirname "$0")/.."

# 1. A Python >= 3.12.
loaded_module=""
if [ -z "${PYTHON:-}" ] && command -v module >/dev/null 2>&1; then
  for candidate in python/3.13 python3/3.13 python/3.12 python3/3.12 python python3 \
                   miniforge3 miniconda3 anaconda3; do
    if module load "$candidate" >/dev/null 2>&1 \
        && python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' >/dev/null 2>&1; then
      loaded_module="$candidate"
      echo "Loaded environment module: $candidate"
      break
    fi
    module unload "$candidate" >/dev/null 2>&1 || true
  done
fi
PYTHON="${PYTHON:-python3}"
"$PYTHON" - <<'EOF'
import sys
if sys.version_info < (3, 12):
    sys.exit(f"Python >= 3.12 is required (universal-brain) but {sys.executable} is "
             f"{sys.version.split()[0]}.\nRun 'module avail python' and load a newer one, "
             "or see docs/HPC.md (Miniforge).")
print(f"Using Python {sys.version.split()[0]} at {sys.executable}")
EOF

# 2. Virtual environment and packages.
"$PYTHON" -m venv .venv
echo "$loaded_module" > .venv/sleep_module
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
if [ "${TORCH:-}" = "cpu" ]; then
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
if ! pip install -e ".[ubm,dev]"; then
  echo "ERROR: the package or the Universal Brain Model could not be installed." >&2
  echo "Copy the messages above (from the first ERROR line) and send them." >&2
  exit 1
fi

# 3. YASA (the published reference model) only if it fits the versions installed above, so it
#    can never change what the Universal Brain Model runs with. Without it the YASA row is
#    simply missing from the results.
pip freeze --exclude-editable > .venv/core-constraints.txt
if pip install "yasa>=0.6.5" -c .venv/core-constraints.txt; then
  echo "YASA installed."
else
  echo "WARNING: YASA does not fit this environment; the YASA reference will be skipped." >&2
fi

# 4. Folders used by the Slurm scripts (Slurm does not create the log folder itself).
mkdir -p logs data

sleep-ubm info
echo
echo "Environment ready. Next:  source hpc/activate.sh && sleep-ubm check-ubm --model tiny"
