#!/usr/bin/env bash
# Download the data once into data/ (needs internet: a login node, or ml01 in OnDemand):
#   HMC sleep staging database v1.1 (151 nights, about 17 GB)
#   Sleep-EDF Expanded, sleep-cassette part (153 nights, about 7.6 GB)
#   the Universal Brain Model weights ("base" for the full run, "tiny" for the quick run)
#
#   bash hpc/prepare.sh            # or, to survive a dropped connection:
#   nohup bash hpc/prepare.sh > logs/prepare.log 2>&1 &
#
# Every file is checked against PhysioNet's SHA-256 list. Run it again after an interruption:
# verified files are skipped and partial ones resume.
set -eo pipefail  # no -u: environment-module scripts use unset variables
cd "$(dirname "$0")/.."
mkdir -p logs data
# shellcheck disable=SC1091
source hpc/activate.sh

echo "Free space where data/ goes (about 25 GB needed):"
df -h data | tail -1
# default.yaml covers every night, so this one download also covers configs/quick.yaml.
sleep-ubm prepare --config configs/default.yaml --workers 4
sleep-ubm prepare --config configs/quick.yaml --only weights
du -sh data/* .hf_cache 2>/dev/null || true
echo "Data ready. Next: sbatch hpc/quick.sbatch  (or run it interactively, see docs/HPC.md)"
